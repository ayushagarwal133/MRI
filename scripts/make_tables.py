"""Report tables from the registry DB. Anything not actually run is written
as NOT_RUN (never 0 - spec 30).
Usage: python scripts/make_tables.py --db results/research.db
Output: results/tables/model_results.csv, explanation_results.csv"""
import argparse, csv, json, sqlite3, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METRIC_KEYS = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
               "f1_macro", "f1_weighted", "auc_ovr", "ece"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="results/research.db")
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT e.experiment_id, e.model, e.dataset, e.seed, e.status,
               m.eval_name, m.metrics_json
        FROM experiments e
        LEFT JOIN experiment_metrics m ON m.experiment_id = e.experiment_id
        ORDER BY e.experiment_id, m.eval_name""").fetchall()
    out = Path("results/tables")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "model", "dataset", "seed", "eval", "status"]
                   + METRIC_KEYS)
        for r in rows:
            m = json.loads(r["metrics_json"]) if r["metrics_json"] else {}
            w.writerow([r["experiment_id"], r["model"], r["dataset"], r["seed"],
                        r["eval_name"] or "NOT_RUN", r["status"]]
                       + [m.get(k, "NOT_RUN") for k in METRIC_KEYS])
    ex = conn.execute("""
        SELECT x.experiment_id, x.method, COUNT(*) n,
               AVG(x.faith_drop_important) imp, AVG(x.faith_drop_random) rnd
        FROM explanations x GROUP BY 1, 2 ORDER BY 1, 2""").fetchall()
    with open(out / "explanation_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "method", "n_explanations",
                    "mean_faith_drop_important", "mean_faith_drop_random"])
        for r in ex:
            w.writerow(list(r))
    print(f"[tables] -> {out}/  ({len(rows)} result rows; absent metrics = NOT_RUN)")


if __name__ == "__main__":
    main()