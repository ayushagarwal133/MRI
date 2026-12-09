"""Source-test and frozen-model external evaluation. The model is NEVER
fine-tuned for external evaluation (spec 17).
v2: fixed --restrict (label remap + re-argmax over shared classes, no double
filtering) and binary loading via the loader's label_map."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import balanced_accuracy_score, f1_score
from src.datasets.loader import LABELS, LABEL_TO_IDX, MRIDataset
from src.datasets.registry import contaminated_image_ids,connect, log_eval
from src.evaluation.metrics import (compute_metrics, expected_calibration_error,
                                    run_inference, save_report)
from src.models import build_model
from src.utils.config import load_config
from src.utils.system import get_device
from torch.utils.data import DataLoader


def _norm(cfg):
    m = cfg["model"]
    return "imagenet" if (m.get("cnn", {}).get("pretrained")
                          or m.get("vit", {}).get("pretrained")) else "half"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--external", default=None)
    ap.add_argument("--restrict", default=None,
                    help="shared classes, e.g. glioma,meningioma,pituitary")
    ap.add_argument("--binary-collapse", default=None, help="negative class, e.g. notumor")
    ap.add_argument("--clean-vs", default=None, metavar="SOURCE",
                    help="clean-subset mode: exclude external images with measured "
                         "overlap against SOURCE's train split")
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck.get("cfg") or load_config(args.config)
    device = get_device(cfg.get("device", "auto"))
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    kw = dict(db_path=cfg["data"]["db"], image_size=cfg["data"]["image_size"],
              channels=cfg["data"].get("channels", "rgb3"), normalize=_norm(cfg))
    if args.external:
        if args.binary_collapse:
            kw["label_map"] = {"tumor": 1, "notumor": 0}
        exclude = None
        if args.clean_vs:
            exclude = contaminated_image_ids(connect(cfg["data"]["db"]),
                                             args.external, args.clean_vs,
                                             cfg["data"]["split_version"])
            print(f"[eval] clean-subset mode: excluding {len(exclude)} images with "
                  f"measured overlap vs the {args.clean_vs} train split")
        ds = MRIDataset(dataset=args.external, external=True, exclude_ids=exclude, **kw)
        eval_name = (f"external_clean_{args.external}" if args.clean_vs
                     else f"external_{args.external}")
        split = "all"
    else:
        ds = MRIDataset(dataset=cfg["data"]["dataset"],
                        split_version=cfg["data"]["split_version"],
                        split=args.split, **kw)
        eval_name, split = f"source_{args.split}", args.split
    out = Path(f"experiments/{cfg['experiment_name']}") / f"eval_{eval_name}"

    loader = DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=False,
                        num_workers=cfg["data"].get("num_workers", 4))
    y, yh, probs = run_inference(model, loader, device)

    if args.restrict:
        classes = [c.strip() for c in args.restrict.split(",")]
        for c in classes:
            if c not in LABEL_TO_IDX:
                raise SystemExit(f"Unknown class '{c}'. Valid: {LABELS}")
        idx = np.array([LABEL_TO_IDX[c] for c in classes])
        pos = {lab: k for k, lab in enumerate(classes)}
        keep = np.isin(y, idx)                       # images whose TRUE class is shared
        sub_probs = probs[keep][:, idx]              # probabilities over shared classes
        sub_probs = sub_probs / sub_probs.sum(axis=1, keepdims=True)
        sub_pred = sub_probs.argmax(axis=1)          # re-argmax over shared classes
        sub_true = np.array([pos[LABELS[t]] for t in y[keep]])
        metrics = compute_metrics(sub_true, sub_pred, sub_probs, classes)
        metrics["note"] = ("logits restricted to shared classes before argmax; kept "
                           f"{int(keep.sum())}/{len(y)} images with shared true labels")
        save_report(out, metrics, sub_probs, sub_true, sub_pred, classes)
    elif args.binary_collapse:
        neg = LABEL_TO_IDX[args.binary_collapse]
        predb = (yh != neg).astype(int)
        p_tumor = 1.0 - probs[:, neg]
        conf = np.where(predb == 1, p_tumor, 1 - p_tumor)
        correct = (predb == y).astype(float)
        metrics = {"accuracy": float((predb == y).mean()),
                   "balanced_accuracy": float(balanced_accuracy_score(y, predb)),
                   "f1_macro": float(f1_score(y, predb, average="macro", zero_division=0)),
                   "ece": expected_calibration_error(conf, correct),
                   "note": f"binary collapse: tumor = any non-{args.binary_collapse} prediction"}
        save_report(out, metrics, np.stack([1 - p_tumor, p_tumor], axis=1), y, predb,
                    ["tumor", "notumor"])
    else:
        metrics = compute_metrics(y, yh, probs, LABELS)
        save_report(out, metrics, probs, y, yh, LABELS)

    metrics["eval_name"] = eval_name
    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    conn = connect(cfg["data"]["db"])
    log_eval(conn, cfg["experiment_name"], eval_name,
             args.external or cfg["data"]["dataset"], split, metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_class"}, indent=2))
    print(f"[eval] report -> {out}/")


if __name__ == "__main__":
    main()