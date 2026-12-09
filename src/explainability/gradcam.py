"""
Grad-CAM / Grad-CAM++ on the CNN branch (works inside CAFNet: gradients flow
through the cross-attention back to the CNN feature map), and attention
rollout for the ViT branch. We do NOT apply CNN Grad-CAM to transformer tokens.

Caveats (documented, not hidden):
- Grad-CAM++ here uses a widely used open-source approximation of the alpha
  weighting; verify against arXiv:1710.11063 before publication claims.
- If the CNN branch is fully frozen, activations carry no grad -> clear error.
- Rollout uses the CLS row of the rollout matrix; our head mean-pools tokens,
  so this is an approximation (flag: mean_row=True uses the token-average row).
"""
import numpy as np
import torch, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _logits(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


class _BaseCAM:
    def __init__(self, model, target_layer):
        self.model, self.target_layer = model, target_layer
        self._acts = self._grads = None
        self._fwd = target_layer.register_forward_hook(self._save_act)
        self._bwd = target_layer.register_full_backward_hook(self._save_grad)

    def _save_act(self, m, i, o): self._acts = o.detach()
    def _save_grad(self, m, gi, go): self._grads = go[0].detach()

    def _weights(self, grads, acts):  # override
        return grads.mean(dim=(2, 3), keepdim=True)

    def __call__(self, x, class_idx=None):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = _logits(self.model, x)
            idx = logits.argmax(1) if class_idx is None else torch.as_tensor(
                class_idx, device=logits.device).expand(x.shape[0])
            score = logits.gather(1, idx[:, None]).sum()
            score.backward()
        if self._grads is None:
            raise RuntimeError(
                "No gradient reached the target layer. If the CNN branch is fully "
                "frozen, Grad-CAM cannot run -- set model.cnn.freeze: false or "
                "unfreeze the last block, or use attention rollout for the ViT.")
        w = self._weights(self._grads, self._acts)              # (B,C,1,1)
        cam = F.relu((w * self._acts).sum(dim=1))               # (B,h,w)
        cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear",
                            align_corners=False)[:, 0]
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu()

    def remove(self):
        self._fwd.remove(), self._bwd.remove()


class GradCAM(_BaseCAM):
    pass  # base weighting: GAP of gradients (Selvaraju et al., arXiv:1610.02391)


class GradCAMPP(_BaseCAM):
    def _weights(self, grads, acts):
        g2 = grads.pow(2)
        denom = 2 * g2 + (acts * g2).sum(dim=(2, 3), keepdim=True) + 1e-8
        alpha = g2 / denom
        return (alpha * grads).sum(dim=(2, 3), keepdim=True)


def attention_rollout(vit_backbone, x, mean_row: bool = False):
    """ViT saliency via attention rollout (Abnar & Zuidema, arXiv:2005.00928).
    Requires a backbone that stores per-layer attention (our TinyViT)."""
    if not hasattr(vit_backbone, "attention_stack"):
        raise RuntimeError("Rollout needs per-layer attention; unavailable for the "
                           "timm wrapper. Use vit.source: scratch for this analysis.")
    with torch.no_grad():
        vit_backbone(x)
    stack = vit_backbone.attention_stack()
    result = None
    for A in stack:
        A = A.mean(dim=1)                       # head average -> (B,N,N)
        I = torch.eye(A.shape[-1], device=A.device).expand_as(A)
        A = 0.5 * A + 0.5 * I                   # standard residual blend
        A = A / A.sum(dim=-1, keepdim=True)
        result = A if result is None else A @ result
    row = result.mean(dim=1) if mean_row else result[:, 0]     # CLS row
    cam = row[:, 1:]                                          # drop CLS column
    n = int(cam.shape[-1] ** 0.5)
    cam = cam.reshape(-1, 1, n, n)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear",
                        align_corners=False)[:, 0]
    cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
    return cam.cpu()


def overlay(img_tensor, cam, out_path, title=""):
    """img_tensor: normalized CHW tensor; cam: HxW numpy in [0,1]."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    ax.imshow(img.squeeze() if img.shape[-1] == 1 else img,
              cmap="gray" if img.shape[-1] == 1 else None)
    ax.imshow(cam, cmap="jet", alpha=0.4)
    ax.axis("off"), ax.set_title(title, fontsize=8)
    fig.tight_layout(), fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)