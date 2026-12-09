"""Research dashboard over results/research.db.  Run: streamlit run dashboard/app.py
v2: Streamlit API updates (width='stretch' replaces removed use_column_width /
use_container_width), Arrow-safe dtypes, NA-safe path handling, cross-dataset-only
overlap query."""
import json, os, sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DB = os.environ.get("BRAINMRI_DB", "results/research.db")

st.set_page_config(page_title="Brain-MRI Research Registry", layout="wide")
st.title("Brain-MRI CNN–ViT Research Registry")
st.caption("Single source of truth: images, hashes, duplicate clusters, splits, "
           "experiments, explanations — and the leakage firewall.")


@st.cache_resource
def db():
    if not os.path.exists(DB):
        st.error(f"Database not found at {DB}. Run scripts/audit_datasets.py first.")
        st.stop()
    c = sqlite3.connect(DB, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


@st.cache_data
def q(sql, params=()):
    df = pd.DataFrame([dict(r) for r in db().execute(sql, params).fetchall()])
    return df.convert_dtypes() if not df.empty else df   # Arrow-safe dtypes


def _ok_path(p) -> bool:
    return p is not None and not pd.isna(p) and os.path.exists(str(p))


page = st.sidebar.radio("Navigate", ["Overview", "Dataset Audit", "Leakage Navigator",
                                     "Splits", "Experiments", "Explanations"])

if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Datasets", q("SELECT COUNT(*) n FROM datasets")["n"].iloc[0])
    c2.metric("Images", q("SELECT COUNT(*) n FROM images")["n"].iloc[0])
    c3.metric("Cross-dataset clusters",
              q("SELECT COUNT(*) n FROM duplicate_clusters WHERE spans_datasets > 1")["n"].iloc[0])
    c4.metric("Experiments (done)",
              q("SELECT COUNT(*) n FROM experiments WHERE status='done'")["n"].iloc[0])
    st.subheader("Provenance (stored at audit time)")
    st.dataframe(q("SELECT name, provenance, license_note, audited_at FROM datasets"),
                 width="stretch")
    st.subheader("Experiment status")
    st.dataframe(q("SELECT experiment_id, model, dataset, seed, status, started_at, "
                   "finished_at, notes FROM experiments ORDER BY started_at DESC"),
                 width="stretch")

elif page == "Dataset Audit":
    ds = st.selectbox("Dataset", q("SELECT name FROM datasets")["name"].tolist())
    st.subheader(f"Class distribution — {ds}")
    cd = q("SELECT class_label, COUNT(*) n FROM images WHERE dataset=? GROUP BY 1", (ds,))
    if not cd.empty:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.bar(cd["class_label"], cd["n"].astype(int))
        ax.set_ylabel("images")
        st.pyplot(fig)
    dims = q("SELECT width, height, channels, COUNT(*) n FROM images WHERE dataset=? "
             "GROUP BY 1,2,3 ORDER BY n DESC LIMIT 12", (ds,))
    st.subheader("Image dimensions (top 12)")
    st.dataframe(dims, width="stretch")

elif page == "Leakage Navigator":
    st.subheader("Cross-dataset near-duplicate overlap")
    ov = q("""SELECT i.dataset a, j.dataset b, COUNT(*) pairs
              FROM cluster_members m1
              JOIN cluster_members m2 ON m1.cluster_id = m2.cluster_id
                                       AND m1.image_id < m2.image_id
              JOIN images i ON i.image_id = m1.image_id
              JOIN images j ON j.image_id = m2.image_id
              WHERE i.dataset <> j.dataset
              GROUP BY 1, 2 ORDER BY 3 DESC""")
    if ov.empty:
        st.success("No cross-dataset duplicate clusters recorded.")
    else:
        st.warning("Datasets sharing near-identical images are NOT independent — "
                   "using one as 'external validation' for the other is leakage.")
        st.dataframe(ov, width="stretch")
        names = sorted(set(ov["a"]) | set(ov["b"]))
        m = pd.DataFrame(0, index=names, columns=names)
        for _, r in ov.iterrows():
            m.loc[r["a"], r["b"]] = int(r["pairs"])
            m.loc[r["b"], r["a"]] = int(r["pairs"])
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        ax.imshow(m.values, cmap="Reds")
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(len(names)):
                if m.values[i, j]:
                    ax.text(j, i, int(m.values[i, j]), ha="center", va="center")
        st.pyplot(fig)

    st.subheader("Inspect a duplicate cluster")
    cl = q("""SELECT cluster_id, n_members, spans_datasets, spans_classes
              FROM duplicate_clusters ORDER BY spans_datasets DESC, n_members DESC""")
    if cl.empty:
        st.info("No multi-image clusters.")
    else:
        cid = st.selectbox("Cluster", cl["cluster_id"].astype(int).tolist())
        members = q("""SELECT i.image_id, i.dataset, i.class_label, i.original_split,
                       i.absolute_path FROM cluster_members m
                       JOIN images i ON i.image_id = m.image_id WHERE m.cluster_id=?""",
                    (int(cid),))
        st.dataframe(members.drop(columns=["absolute_path"]), width="stretch")
        cols = st.columns(4)
        for k, (_, r) in enumerate(members.iterrows()):
            if _ok_path(r["absolute_path"]):
                cols[k % 4].image(str(r["absolute_path"]), width="stretch",
                                  caption=f"{r['dataset']} · {r['class_label']}")

    st.subheader("Split integrity check")
    vers = q("SELECT DISTINCT split_version v FROM splits")
    if vers.empty:
        st.info("No splits yet.")
    else:
        ver = st.selectbox("Split version", vers["v"].tolist())
        bad = q("""SELECT s1.split a, s2.split b, COUNT(*) n FROM cluster_members m1
                   JOIN cluster_members m2 ON m1.cluster_id = m2.cluster_id
                                            AND m1.image_id < m2.image_id
                   JOIN splits s1 ON s1.image_id = m1.image_id AND s1.split_version = ?
                   JOIN splits s2 ON s2.image_id = m2.image_id AND s2.split_version = ?
                   WHERE s1.split <> s2.split GROUP BY 1, 2""", (ver, ver))
        if bad.empty:
            st.success(f"PASS — no near-duplicate crosses train/val/test in '{ver}'")
        else:
            st.error(f"LEAKAGE DETECTED in '{ver}': {bad.to_dict('records')}")

elif page == "Splits":
    st.subheader("Splits (class × split counts)")
    st.dataframe(q("""SELECT s.split_version, i.dataset, s.split, i.class_label,
                      COUNT(*) n FROM splits s JOIN images i ON i.image_id = s.image_id
                      GROUP BY 1,2,3,4 ORDER BY 1,2,3"""), width="stretch")

elif page == "Experiments":
    exps = q("SELECT experiment_id, model, dataset, seed, status, notes FROM experiments")
    if exps.empty:
        st.info("No experiments registered yet. All result tables are NOT_RUN by design.")
    else:
        eid = st.selectbox("Experiment", exps["experiment_id"].tolist())
        st.write(exps[exps["experiment_id"] == eid].iloc[0])
        mets = q("SELECT eval_name, dataset, split, metrics_json, created_at "
                 "FROM experiment_metrics WHERE experiment_id=?", (eid,))
        if mets.empty:
            st.warning("No logged evaluations for this experiment (NOT_RUN).")
        else:
            rows = []
            for _, r in mets.iterrows():
                m = json.loads(r["metrics_json"])
                rows.append({"eval": r["eval_name"], "dataset": r["dataset"],
                             **{k: m.get(k) for k in ("accuracy", "balanced_accuracy",
                                                      "f1_macro", "precision_macro",
                                                      "recall_macro", "auc_ovr", "ece")}})
            st.dataframe(pd.DataFrame(rows).convert_dtypes(), width="stretch")
            with st.expander("Raw metrics JSON"):
                st.json(json.loads(mets.iloc[0]["metrics_json"]))
        csv = f"experiments/{eid}/metrics.csv"
        if os.path.exists(csv):
            st.line_chart(pd.read_csv(csv).set_index("epoch")[["loss"]])

elif page == "Explanations":
    ex = q("""SELECT e.explanation_id, e.experiment_id, e.method, e.overlay_path,
              e.predicted, e.true_label, e.confidence,
              e.faith_drop_important, e.faith_drop_random
              FROM explanations e ORDER BY e.explanation_id DESC""")
    if ex.empty:
        st.info("No explanations generated yet. Run scripts/explain.py.")
    else:
        method = st.multiselect("Method", ex["method"].unique().tolist(),
                                default=ex["method"].unique().tolist())
        ex = ex[ex["method"].isin(method)]
        st.dataframe(ex.drop(columns=["overlay_path"]), width="stretch")
        cols = st.columns(4)
        for k, (_, r) in enumerate(ex.head(12).iterrows()):
            if _ok_path(r["overlay_path"]):
                f = f"{r['predicted']} {r['confidence']:.2f} (true {r['true_label']})"
                fi, fr = r["faith_drop_important"], r["faith_drop_random"]
                if pd.notna(fi) and pd.notna(fr):
                    f += f" · faith Δ{fi:.3f} vs Δ{fr:.3f} rand"
                cols[k % 4].image(str(r["overlay_path"]), caption=f)