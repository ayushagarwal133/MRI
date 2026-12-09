"""Cluster/patient-aware split generation + CSV export + leakage gate.
Usage: python scripts/prepare_data.py --config configs/cafnet.yaml [--ratios 0.7 0.15 0.15]"""
import argparse, csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import registry as reg
from src.utils.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15])
    ap.add_argument("--respect-original", action="store_true",
                    help="use the dataset's own train/test folders; near-dupes that "
                         "span them are routed to test and excluded from training")
    args = ap.parse_args()
    cfg = load_config(args.config)["data"]
    conn = reg.connect(cfg["db"])
    counts = reg.make_splits(conn, cfg["dataset"], cfg["split_version"],
                             ratios=tuple(args.ratios), seed=cfg.get("split_seed", 42),
                             respect_original=args.respect_original)
    print(f"[splits] {cfg['dataset']} v={cfg['split_version']}: {counts}")
    out = Path("data/splits") / cfg["split_version"]
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        rows = conn.execute(
            """SELECT s.image_id, i.dataset, i.relative_path, i.class_label
               FROM splits s JOIN images i ON i.image_id = s.image_id
               WHERE s.split_version=? AND s.split=? AND i.dataset=?""",
            (cfg["split_version"], split, cfg["dataset"])).fetchall()
        with open(out / f"{split}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "dataset", "relative_path", "class_label"])
            w.writerows([list(r) for r in rows])
    print(f"[splits] CSV exports -> {out}")


if __name__ == "__main__":
    main()