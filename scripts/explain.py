"""Generate explanations (Grad-CAM, Grad-CAM++, attention rollout, SHAP) +
faithfulness evidence; register everything in the DB.

Usage:
  python scripts/explain.py --checkpoint experiments/exp004_caf/best.pt \
      [--split test] [--n-per-class 10]
      [--methods gradcam,gradcam_pp,rollout,shap]
      [--shap-background 100] [--shap-evals 200] [--external brisc_cls]
SHAP compute guidance (spec 18): background 50 / 100 / 250 images depending
on your patience. SHAP is the slowest method here — start small to sanity
check, then scale.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.loader import LABELS, MRIDataset
from src.datasets.registry import connect, log_explanation
from src.explainability.faithfulness import deletion_test
from src.explainability.gradcam import GradCAM, GradCAMPP, attention_rollout, overlay
from src.explainability.shap_explainer import SHAPExplainer
from src.models import build_model, model_logits
from src.utils.config import load_config
from src.utils.system import get_device
from torch.utils.data import DataLoader


def _norm(cfg):
    return "imagenet" if (cfg["model"].get("cnn", {}).get("pretrained")
                          or cfg["model"].get("vit", {}).get("pretrained")) else "half"


def _dataset(cfg, split, external):
    kw = dict(db_path=cfg["data"]["db"], image_size=cfg["data"]["image_size"],
              channels=cfg["data"].get("channels", "rgb3"), normalize=_norm(cfg))
    if external:
        return MRIDataset(dataset=external, external=True, **kw), f"external_{external}"
    return (MRIDataset(dataset=cfg["data"]["dataset"],
                       split_version=cfg["data"]["split_version"], split=split, **kw),
            split)


def build_shap_background(cfg, n, seed):
    """Background/reference images for SHAP. TRAIN split only: the background
    defines the reference distribution, so val/test images here would leak
    test statistics into the explanation."""
    ds, _ = _dataset(cfg, "train", None)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]
    return torch.stack([ds[int(i)][0] for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-per-class", type=int, default=10)
    ap.add_argument("--methods", default="gradcam,gradcam_pp,rollout")
    ap.add_argument("--external", default=None)
    ap.add_argument("--shap-background", type=int, default=100,
                    help="train-split reference images (spec: 50/100/250)")
    ap.add_argument("--shap-evals", type=int, default=200,
                    help="reference samples per explanation; higher = closer to true SHAP")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    exp_id = cfg["experiment_name"]
    device = get_device(cfg.get("device", "auto"))
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    ds, tag = _dataset(cfg, args.split, args.external)
    out_root = Path(f"experiments/{exp_id}") / "explanations"
    conn = connect(cfg["data"]["db"])

    cams = {}
    if "gradcam" in methods:
        cams["gradcam"] = GradCAM(model, model.target_layer)
    if "gradcam_pp" in methods:
        cams["gradcam_pp"] = GradCAMPP(model, model.target_layer)
    shap_ex = None
    if "shap" in methods:
        background = build_shap_background(cfg, args.shap_background, cfg.get("seed", 42))
        shap_ex = SHAPExplainer(model, background, nsamples=args.shap_evals)

    def _save(name, cam, iid, x, pred, y, probs, faith=None):
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        cam_np = cam.cpu().numpy() if torch.is_tensor(cam) else np.asarray(cam)
        np.save(d / f"img{iid}_{name}.npy", cam_np)
        op = str(d / f"img{iid}_{name}.png")
        overlay(x[0].cpu(), cam_np, op,
                title=f"{name} · {LABELS[pred]} {probs[pred]:.2f} (true {LABELS[y]})")
        log_explanation(conn, exp_id, iid, name, str(d / f"img{iid}_{name}.npy"), op,
                        LABELS[pred], LABELS[y], float(probs[pred]),
                        faith["drop_important"] if faith else None,
                        faith["drop_random"] if faith else None)

    per_class = {i: 0 for i in range(len(LABELS))}
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    for x, y, iid in loader:
        y = y.item()
        if per_class[y] >= args.n_per_class:
            continue
        per_class[y] += 1
        x = x.to(device)
        with torch.no_grad():
            probs = torch.softmax(model_logits(model, x), 1)[0].cpu()
        pred = int(probs.argmax())
        iid = iid.item()

        for name, cam_fn in cams.items():
            cam = cam_fn(x, class_idx=pred)[0]
            faith = deletion_test(model, x, cam[None]) if name == "gradcam" else None
            _save(name, cam, iid, x, pred, y, probs, faith)

        if "rollout" in methods and hasattr(model, "vit") \
                and hasattr(model.vit, "attention_stack"):
            _save("rollout", attention_rollout(model.vit, x)[0], iid, x, pred, y, probs)

        if shap_ex is not None:
            cam = shap_ex(x, class_idx=pred)[0]
            faith = deletion_test(model, x, cam[None])   # same faithfulness test as
            _save("shap", cam, iid, x, pred, y, probs, faith)  # Grad-CAM -> comparable

    for c in cams.values():
        c.remove()
    print(f"[explain] outputs -> {out_root}/ (methods: {methods})")
    print(f"[explain] metadata logged to {cfg['data']['db']}")


if __name__ == "__main__":
    main()