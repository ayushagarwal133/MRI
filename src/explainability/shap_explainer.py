"""Compute-gated SHAP explanations via shap.GradientExplainer (expected
gradients). Returns maps shaped like Grad-CAM's: torch (B, H, W) in [0,1].

Honest notes:
- Expected gradients approximates SHAP for a differentiable model by sampling
  a background distribution. DeepExplainer often fails on LayerNorm/attention;
  KernelSHAP over pixels is computationally absurd (spec forbids it).
- The background defines the reference distribution: pass TRAIN images only
  (test images as background would leak test statistics into explanations).
- Handles both the old (list per class) and new (array with trailing output
  dim) shap return APIs defensively.
Citation: Lundberg & Lee (2017), arXiv:1705.07874."""
import numpy as np
import torch
import torch.nn as nn


class _LogitOnly(nn.Module):
    """shap needs a module returning a single tensor; our models return
    (logits, cache)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out


class SHAPExplainer:
    def __init__(self, model, background: torch.Tensor, nsamples: int = 200):
        try:
            import shap
        except ImportError as e:
            raise RuntimeError("SHAP requested but `shap` is not installed. "
                               "Run:  pip install shap") from e
        self.device = next(model.parameters()).device
        self.model = model
        self.wrapper = _LogitOnly(model).to(self.device).eval()
        self.background = background.to(self.device)
        self.nsamples = nsamples
        self.explainer = shap.GradientExplainer(self.wrapper, self.background)

    @torch.no_grad()
    def _logits(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out

    def _values(self, x):
        for attempt in (lambda: self.explainer.shap_values(x, nsamples=self.nsamples),
                        lambda: self.explainer.shap_values(x),
                        lambda: self.explainer(x)):
            try:
                out = attempt()
                break
            except Exception:
                continue
        else:
            raise RuntimeError("shap.GradientExplainer failed with this shap version "
                               "— paste the traceback so it can be fixed.")
        if hasattr(out, "values"):                     # shap.Explanation (new API)
            out = out.values
        if isinstance(out, torch.Tensor):
            out = out.detach().cpu().numpy()
        return out                                     # list per class OR (B,C,H,W,K)

    def __call__(self, x, class_idx=None):
        """class_idx: None -> each sample's predicted class; int or per-sample list."""
        logits = self._logits(x)
        if class_idx is None:
            k = logits.argmax(dim=1)
        else:
            k = torch.as_tensor(class_idx, device=logits.device).expand(x.shape[0])
        with torch.enable_grad():                      # GradientExplainer needs autograd
            sv = self._values(x)
        per_class = sv if isinstance(sv, list) else [sv[..., i]
                                                     for i in range(sv.shape[-1])]
        maps = torch.zeros(x.shape[0], x.shape[-2], x.shape[-1])
        for b in range(x.shape[0]):
            v = torch.as_tensor(np.asarray(per_class[int(k[b])][b]))
            m = v.abs().sum(0) if v.dim() == 3 else v.abs()   # sum |shap| over channels
            maps[b] = m / (m.max() + 1e-8)
        return maps