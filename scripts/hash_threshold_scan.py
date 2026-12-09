"""Calibrate the pHash threshold for THIS domain before trusting any overlap
verdict. Counts DIRECT pair matches (no transitive chaining, which inflated
the previous run) at thresholds 0..3, plus the 'background' distance of
random pairs (~certainly different images).
Usage: python scripts/hash_threshold_scan.py"""
import argparse, random, sqlite3, statistics, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PAIRS = [("kaggle_mri", "kaggle_mri"), ("figshare", "figshare"),
         ("brisc_cls", "brisc_cls"), ("kaggle_mri", "figshare"),
         ("kaggle_mri", "brisc_cls"), ("figshare", "brisc_cls")]
MASK = 0xFFFFFFFFFFFFFFFF


def hamming(a, b):
    return bin((a ^ b) & MASK).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/research.db")
    ap.add_argument("--background", type=int, default=20000)
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows = [(r["image_id"], r["phash"], r["dataset"]) for r in conn.execute(
        "SELECT h.image_id, h.phash, i.dataset FROM image_hashes h "
        "JOIN images i ON i.image_id = h.image_id")]
    print(f"[scan] {len(rows)} images; counting DIRECT matches at t=0..3 "
          f"(takes a few minutes)...")

    blocks = {iid: [(ph >> (16 * bi)) & 0xFFFF for bi in range(4)]
              for iid, ph, _ in rows}
    buckets = [dict() for _ in range(4)]
    for iid, ph, ds in rows:
        for bi in range(4):
            buckets[bi].setdefault((ph >> (16 * bi)) & 0xFFFF, []).append((iid, ds, ph))

    counts = {p: Counter() for p in PAIRS}
    n_pairs = 0
    for bi in range(4):
        for lst in buckets[bi].values():
            for i in range(len(lst)):
                a_id, a_ds, a_ph = lst[i]
                for j in range(i + 1, len(lst)):
                    b_id, b_ds, b_ph = lst[j]
                    ba, bb = blocks[a_id], blocks[b_id]   # count each pair once:
                    if any(ba[bj] == bb[bj] for bj in range(bi)):   # lowest shared block
                        continue
                    n_pairs += 1
                    d = hamming(a_ph, b_ph)
                    if d > 3:
                        continue
                    key = (a_ds, b_ds) if (a_ds, b_ds) in counts else (b_ds, a_ds)
                    counts[key][d] += 1
    print(f"[scan] {n_pairs} candidate pairs compared\n")
    print(f"{'pair':<30}" + "".join(f"{'t<=' + str(t):>8}" for t in range(4)))
    for p in PAIRS:
        c = counts[p]
        print(f"{p[0] + ' <-> ' + p[1]:<30}"
              + "".join(f"{sum(c[k] for k in range(t + 1)):>8}" for t in range(4)))

    rng, bg, n = random.Random(0), [], len(rows)
    for _ in range(args.background):
        a, b = rows[rng.randrange(n)], rows[rng.randrange(n)]
        if a[0] != b[0]:
            bg.append(hamming(a[1], b[1]))
    bg.sort()
    print(f"\n[scan] background (random pairs, ~different images):")
    print(f"       min={bg[0]}  1st pct={bg[int(0.01 * len(bg))]}  "
          f"5th pct={bg[int(0.05 * len(bg))]}  median={statistics.median(bg)}")
    print("\n[scan] re-encoded duplicates of the SAME image sit at t=0..3. If the")
    print("       background 1st percentile is well above 3, everything at t<=3")
    print("       is signal -- those counts are the real overlap.")


if __name__ == "__main__":
    main()