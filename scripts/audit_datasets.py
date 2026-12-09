"""Dataset audit: hashes, dims, classes, duplicates, provenance -> DB + report.
Usage: python scripts/audit_datasets.py --config configs/datasets.yaml [--dataset kaggle_mri]"""
import argparse, hashlib, json, os, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets import registry as reg
from src.utils.config import load_config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imagehash
from PIL import Image

OUT = Path("results/dataset_audit")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _file_hashes(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk), sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def audit_one(conn, name, spec):
    root = Path(spec["root"])
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset '{name}' root '{root}' does not exist. Download the dataset "
            f"first (see docs/provenance.md) and point the config at it.")
    reg.register_dataset(conn, name, spec.get("description", ""),
                         spec.get("provenance", ""), spec.get("license_note", ""))
    label_map = spec.get("label_map", {})
    lmap = spec.get("patient_from_dir_level")
    records, dims, corrupted = [], Counter(), []
    for rspec in spec.get("roots", [{"subdir": "", "original_split": None}]):
        base = root / rspec.get("subdir", "")
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in EXTS:
                continue
            rel = str(p.relative_to(root))
            parts = p.relative_to(base).parts
            original_label = parts[0] if parts[:-1] else None
            canon = label_map.get(original_label) or label_map.get(
                original_label.lower() if original_label else "", None)
            if parts[:-1] and canon is None:
                raise RuntimeError(
                    f"Folder '{parts[0]}' is not in the label_map for '{name}'. "
                    f"Add it to configs/datasets.yaml -> {name}.label_map.")
            try:
                img = Image.open(p)
                img.verify()                       # catches truncated/corrupt files
                img = Image.open(p)
                w, h = img.size
                ch = len(img.mode) if img.mode in ("L", "RGB") else 1
                ph, dh = imagehash.phash(img.convert("L")), imagehash.dhash(img.convert("L"))
            except Exception as e:
                corrupted.append((rel, str(e)))
                continue
            md5, sha = _file_hashes(p)
            records.append({
                "relative_path": rel, "absolute_path": str(p),
                "class_label": canon, "original_label": original_label,
                "original_split": rspec.get("original_split"),
                "width": w, "height": h, "channels": ch,
                "file_format": p.suffix.lower(), "file_size": p.stat().st_size,
                "patient_id": (parts[lmap - 1] if lmap and len(parts) >= lmap + 1 else None),
                "md5": md5, "sha256": sha,
                "phash": int.from_bytes(np_pack(ph), "big"),
                "dhash": int.from_bytes(np_pack(dh), "big")})
            dims[(w, h, ch)] += 1
            if len(records) % 500 == 0:
                print(f"  ... {len(records)} images")
    n = reg.register_images(conn, name, records)
    print(f"[audit] {name}: {n} images, {len(corrupted)} corrupted")
    return n, dims, corrupted


def np_pack(h):                      # imagehash 8x8 bool -> 8 bytes
    import numpy as np
    return np.packbits(h.hash).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/datasets.yaml")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--db", default="results/research.db")
    ap.add_argument("--phash-threshold", type=int, default=6)
    args = ap.parse_args()
    specs = load_config(args.config)
    conn = reg.init_db(args.db)
    targets = [args.dataset] if args.dataset else list(specs)
    all_dims, all_corrupt = defaultdict(Counter), []
    for name in targets:
        n, dims, corrupt = audit_one(conn, name, specs[name])
        all_dims[name], all_corrupt = dims, all_corrupt + [(name, *c) for c in corrupt]

    stats = reg.build_duplicate_clusters(conn, phash_threshold=args.phash_threshold)
    print(f"[audit] duplicate clusters: {stats}")

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {name: {"images": conn.execute(
        "SELECT COUNT(*) FROM images WHERE dataset=?", (name,)).fetchone()[0],
        "classes": dict(conn.execute(
            "SELECT class_label, COUNT(*) FROM images WHERE dataset=? GROUP BY 1", (name,)))}
        for name in targets}
    summary["clusters"] = stats
    with open(OUT / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    overlap = [dict(r) for r in reg.cross_dataset_overlap(conn)]
    print("\n=== CROSS-DATASET NEAR-DUPLICATE OVERLAP (the provenance verdict) ===")
    for o in overlap:
        print(f"  {o['a']:<12} <-> {o['b']:<12} : {o['pairs']} image pairs")
    if overlap:
        print("  !! Datasets listed above are NOT mutually independent. Any of them")
        print("  !! used as 'external validation' for a model trained on the other is LEAKAGE.")
    with open(OUT / "overlap.json", "w") as f:
        json.dump(overlap, f, indent=2)

    # duplicate_report.csv
    import csv
    with open(OUT / "duplicate_report.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster_id", "image_id", "dataset", "class_label", "relative_path"])
        for r in conn.execute("""SELECT m.cluster_id, i.image_id, i.dataset,
                i.class_label, i.relative_path FROM cluster_members m
                JOIN images i ON i.image_id = m.image_id ORDER BY m.cluster_id"""):
            w.writerow(list(r))

    # figures
    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels, counts = [], []
    for name in targets:
        for (lbl, c) in summary[name]["classes"].items():
            labels.append(f"{name[:6]}:{lbl}"), counts.append(c)
    ax.barh(labels, counts), ax.set_xlabel("images")
    ax.set_title("Class distribution")
    fig.tight_layout(), fig.savefig(OUT / "class_distribution.png", dpi=300), plt.close(fig)

    if all_corrupt:
        with open(OUT / "corrupted.csv", "w", newline="") as f:
            csv.writer(f).writerows([["dataset", "path", "error"]] + all_corrupt)
        raise RuntimeError(f"{len(all_corrupt)} corrupted images found - "
                           f"see results/dataset_audit/corrupted.csv. Fix or exclude before training.")
    print(f"\n[audit] report -> {OUT}/")


if __name__ == "__main__":
    main()