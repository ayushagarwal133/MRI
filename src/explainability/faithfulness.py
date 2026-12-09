"""Perturbation-based faithfulness evidence (NOT causal proof):
mask top-k% of the explanation vs random regions of the same area, measure the
softmax drop for the predicted class. A faithful method should lose much more
confidence when its own top regions are removed."""
import numpy as np
import torch
import torchvision.transforms.functional as TF

from ..models import model_logits


def _masked(x, mask, mode="blur"):
    if mode == "blur":
        base = TF.gaussian_blur(x, kernel_size=[15, 15])
    else:
        base = x.mean(dim=(2, 3), keepdim=True).expand_as(x)
    return x * (~mask) + base * mask


@torch.no_grad()
def deletion_test(model, x, cam, k_frac=0.2, n_random=8, mode="blur"):
    logits = model_logits(model, x)
    probs = torch.softmax(logits, dim=1)
    pred = logits.argmax(1)
    p0 = probs.gather(1, pred[:, None]).squeeze(1)
    B, C, H, W = x.shape
    k = max(1, int(k_frac * H * W))
    cam_t = torch.as_tensor(cam, device=x.device).float()
    flat = cam_t.reshape(B, -1)
    top = flat.topk(k, dim=1).indices
    mask = torch.zeros(B, H * W, dtype=torch.bool, device=x.device)
    mask.scatter_(1, top, True)
    mask = mask.reshape(B, 1, H, W)
    p1 = torch.softmax(model_logits(model, _masked(x, mask, mode)), 1) \
        .gather(1, pred[:, None]).squeeze(1)
    drops_rand = []
    g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(n_random):
        rmask = torch.zeros(B, H * W, dtype=torch.bool)
        for b in range(B):
            rmask[b, torch.randperm(H * W, generator=g)[:k]] = True
        p_r = torch.softmax(model_logits(
            model, _masked(x, rmask.reshape(B, 1, H, W).to(x.device), mode)), 1) \
            .gather(1, pred[:, None]).squeeze(1)
        drops_rand.append((p0 - p_r))
    dr = torch.stack(drops_rand).mean(0)
    drop_imp, drop_rand = (p0 - p1), dr
    ratio = (drop_imp / (drop_rand + 1e-8))
    return {"drop_important": float(drop_imp.mean()),
            "drop_random": float(drop_rand.mean()),
            "ratio_mean": float(ratio.mean())}