"""Explanation behaviour under domain shift: faithfulness aggregated by
method x dataset. Usage: python scripts/explain_drift_table.py"""
import argparse, csv, sqlite3, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/research.db")
    ap.add_argument("--experiment", default=None)
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    q = """SELECT i.dataset AS dataset, x.method AS method, COUNT(*) AS n,
                  AVG(x.faith_drop_important) AS imp, AVG(x.faith_drop_random) AS rnd,
                  AVG(x.confidence) AS conf,
                  SUM(CASE WHEN x.predicted = x.true_label THEN 1 ELSE 0 END) AS n_ok
           FROM explanations x JOIN images i ON i.image_id = x.image_id
           {where} GROUP BY 1, 2 ORDER BY 1, 2"""
    where, params = ("WHERE x.experiment_id = ?", (args.experiment,)) if args.experiment \
        else ("", ())
    rows = conn.execute(q.format(where=where), params).fetchall()
    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "explanation_drift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "n", "mean_faith_drop_important",
                    "mean_faith_drop_random", "faith_ratio", "mean_confidence", "n_correct"])
        for r in rows:
            ratio = (r["imp"] / r["rnd"]) if (r["imp"] is not None and r["rnd"]) else ""
            w.writerow([r["dataset"], r["method"], r["n"], r["imp"], r["rnd"],
                        ratio, r["conf"], r["n_ok"]])
    for r in rows:
        imp = f"{r['imp']:.3f}" if r["imp"] is not None else "n/a"
        rnd = f"{r['rnd']:.3f}" if r["rnd"] is not None else "n/a"
        print(f"  {r['dataset']:<14} {r['method']:<12} n={r['n']:<3} "
              f"drop_imp={imp} drop_rand={rnd} correct={r['n_ok']}/{r['n']}")
    print(f"[drift] -> {out}/explanation_drift.csv")


if __name__ == "__main__":
    main()