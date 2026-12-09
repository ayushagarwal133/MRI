"""Is a candidate dataset a VALID external test set? Counts its images that
have a near-duplicate inside the TRAIN split of the source dataset.
Usage: python scripts/check_external_validity.py --dataset brisc_cls"""
import argparse, sqlite3, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/research.db")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source", default="kaggle_mri")
    ap.add_argument("--split-version", default="v1")
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    total = conn.execute("SELECT COUNT(*) FROM images WHERE dataset=?",
                         (args.dataset,)).fetchone()[0]
    q = """
    SELECT COUNT(DISTINCT i.image_id) FROM images i
    JOIN cluster_members m1 ON m1.image_id = i.image_id
    JOIN cluster_members m2 ON m2.cluster_id = m1.cluster_id
    JOIN images j ON j.image_id = m2.image_id AND j.dataset = ?
    JOIN splits s ON s.image_id = j.image_id AND s.split_version = ? AND s.split = 'train'
    WHERE i.dataset = ?"""
    contaminated = conn.execute(q, (args.source, args.split_version,
                                    args.dataset)).fetchone()[0]
    pct = 100.0 * contaminated / max(total, 1)
    print(f"[validity] {args.dataset}: {total} images")
    print(f"[validity] near-duplicates inside the {args.source} TRAIN split: "
          f"{contaminated} ({pct:.1f}%)")
    if total == 0:
        print("[validity] not audited yet - run audit_datasets.py first")
    elif pct < 5:
        print("[validity] VERDICT: usable as external validation (report the % above)")
    elif pct < 20:
        print("[validity] VERDICT: borderline - report it, or exclude the "
              "contaminated subset before evaluating")
    else:
        print("[validity] VERDICT: NOT independent - do not call this external "
              "validation; report the overlap itself as your finding")


if __name__ == "__main__":
    main()