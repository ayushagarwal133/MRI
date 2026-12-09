"""Usage: python scripts/train.py --config configs/cafnet.yaml
          [--override train.lr=1e-4 seed=43]"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import apply_overrides, load_config, save_config
from src.utils.system import print_hardware
from src.training.trainer import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", default=[])
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.override)
    print_hardware()
    save_config(cfg, f"experiments/{cfg['experiment_name']}/config.yaml")
    Trainer(cfg).train()


if __name__ == "__main__":
    main()