"""
SQLite research registry — single source of truth.

Everything that could cause silent leakage lives here and is enforced here:
images + hashes -> duplicate clusters -> cluster/patient-level splits ->
assert_no_leakage() hard failures. Train/eval code may only read `splits`.
"""
from __future__ import annotations

import json, random, sqlite3
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY, description TEXT, provenance TEXT,
    license_note TEXT, audited_at TEXT);

CREATE TABLE IF NOT EXISTS images (
    image_id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL,
    relative_path TEXT NOT NULL,
    absolute_path TEXT,
    class_label TEXT, original_label TEXT, original_split TEXT,
    width INTEGER, height INTEGER, channels INTEGER,
    file_format TEXT, file_size INTEGER,
    patient_id TEXT, plane TEXT, sequence TEXT,
    audited_at TEXT,
    UNIQUE (dataset, relative_path));
CREATE INDEX IF NOT EXISTS idx_images_label ON images(dataset, class_label);

CREATE TABLE IF NOT EXISTS image_hashes (
    image_id INTEGER PRIMARY KEY REFERENCES images(image_id) ON DELETE CASCADE,
    md5 TEXT NOT NULL, sha256 TEXT NOT NULL,
    phash INTEGER NOT NULL, dhash INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_hash_phash ON image_hashes(phash);

CREATE TABLE IF NOT EXISTS duplicate_clusters (
    cluster_id INTEGER PRIMARY KEY,
    match_type TEXT NOT NULL,           -- exact_or_perceptual
    n_members INTEGER, spans_datasets INTEGER, spans_classes INTEGER,
    created_at TEXT);

CREATE TABLE IF NOT EXISTS cluster_members (
    cluster_id INTEGER NOT NULL REFERENCES duplicate_clusters(cluster_id),
    image_id   INTEGER NOT NULL REFERENCES images(image_id),
    PRIMARY KEY (cluster_id, image_id)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS splits (
    split_version TEXT NOT NULL,
    image_id INTEGER NOT NULL REFERENCES images(image_id),
    split TEXT NOT NULL CHECK (split IN ('train','val','test')),
    PRIMARY KEY (split_version, image_id)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    model TEXT, dataset TEXT, seed INTEGER,
    git_commit TEXT, config_json TEXT, env_json TEXT,
    status TEXT,                 -- running | done | failed
    started_at TEXT, finished_at TEXT, notes TEXT, checkpoint_dir TEXT);

CREATE TABLE IF NOT EXISTS experiment_metrics (
    experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id),
    eval_name TEXT NOT NULL, dataset TEXT, split TEXT,
    metrics_json TEXT, created_at TEXT,
    PRIMARY KEY (experiment_id, eval_name));

CREATE TABLE IF NOT EXISTS explanations (
    explanation_id INTEGER PRIMARY KEY,
    experiment_id TEXT, image_id INTEGER, method TEXT,
    map_path TEXT, overlay_path TEXT,
    predicted TEXT, true_label TEXT, confidence REAL,
    faith_drop_important REAL, faith_drop_random REAL,
    created_at TEXT);
"""


class LeakageError(RuntimeError):
    """Any train/test or cross-dataset contamination. Fail loudly."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
def _i64(v: int) -> int:
    """SQLite INTEGER is SIGNED 64-bit (max 2^63-1); perceptual hashes are
    unsigned 64-bit, so ~50% of them overflow. Fold into the signed range;
    the bit pattern is preserved (Python bitwise ops act as two's complement)."""
    v = int(v) & 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def connect(db_path: str) -> sqlite3.Connection:
    import os
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str) -> sqlite3.Connection:
    conn = connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def register_dataset(conn, name, description="", provenance="", license_note="") -> None:
    conn.execute(
        "INSERT INTO datasets (name, description, provenance, license_note, audited_at)"
        " VALUES (?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET"
        " description=excluded.description, provenance=excluded.provenance,"
        " license_note=excluded.license_note, audited_at=excluded.audited_at",
        (name, description, provenance, license_note, _now()))
    conn.commit()


def register_images(conn, dataset_name: str, records: Iterable[dict]) -> int:
    """Idempotent upsert of image + hash rows. records need:
    relative_path, md5, sha256, phash (int), dhash (int); optional:
    absolute_path, class_label, original_label, original_split, width, height,
    channels, file_format, file_size, patient_id."""
    n = 0
    for r in records:
        conn.execute(
            """INSERT INTO images (dataset, relative_path, absolute_path, class_label,
               original_label, original_split, width, height, channels, file_format,
               file_size, patient_id, audited_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(dataset, relative_path) DO UPDATE SET
                 absolute_path=excluded.absolute_path, class_label=excluded.class_label,
                 original_label=excluded.original_label, original_split=excluded.original_split,
                 width=excluded.width, height=excluded.height, channels=excluded.channels,
                 file_format=excluded.file_format, file_size=excluded.file_size,
                 patient_id=excluded.patient_id, audited_at=excluded.audited_at""",
            (dataset_name, r["relative_path"], r.get("absolute_path"),
             r.get("class_label"), r.get("original_label"), r.get("original_split"),
             r.get("width"), r.get("height"), r.get("channels"), r.get("file_format"),
             r.get("file_size"), r.get("patient_id"), _now()))
        iid = conn.execute("SELECT image_id FROM images WHERE dataset=? AND relative_path=?",
                           (dataset_name, r["relative_path"])).fetchone()[0]
        conn.execute(
            """INSERT INTO image_hashes (image_id, md5, sha256, phash, dhash)
               VALUES (?,?,?,?,?) ON CONFLICT(image_id) DO UPDATE SET
               md5=excluded.md5, sha256=excluded.sha256,
               phash=excluded.phash, dhash=excluded.dhash""",
            (iid, r["md5"], r["sha256"], _i64(r["phash"]), _i64(r["dhash"])))
        n += 1
    conn.commit()
    return n


def build_duplicate_clusters(conn, phash_threshold: int = 6) -> dict:
    """Exact (SHA-256) + perceptual (pHash Hamming <= threshold) clustering.

    Multi-index hashing: the 64-bit pHash is split into 8 byte-blocks; two
    hashes at Hamming distance <= 7 MUST share an identical block (pigeonhole),
    so we only compare within block collisions -- near O(n) instead of O(n^2).
    """
    rows = conn.execute("SELECT image_id, phash, sha256 FROM image_hashes").fetchall()
    if not rows:
        return {"clusters": 0, "images_in_clusters": 0}
    ph = {r["image_id"]: r["phash"] for r in rows}
    parent = {r["image_id"]: r["image_id"] for r in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_sha: Dict[str, int] = {}
    for r in rows:                                   # exact duplicates
        first = by_sha.setdefault(r["sha256"], r["image_id"])
        union(first, r["image_id"])

    buckets = [dict() for _ in range(8)]             # perceptual candidates
    for r in rows:
        h = r["phash"]
        for bi in range(8):
            buckets[bi].setdefault((h >> (8 * bi)) & 0xFF, []).append(r["image_id"])
    checked = set()
    for bi in range(8):
        for ids in buckets[bi].values():
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    a, b = ids[i], ids[j]
                    key = (a, b) if a < b else (b, a)
                    if key in checked:
                        continue
                    checked.add(key)
                    if bin((ph[a] ^ ph[b]) & 0xFFFFFFFFFFFFFFFF).count("1") <= phash_threshold:
                        union(a, b)

    conn.execute("DELETE FROM cluster_members")
    conn.execute("DELETE FROM duplicate_clusters")
    groups: Dict[int, List[int]] = {}
    for iid in parent:
        groups.setdefault(find(iid), []).append(iid)
    n_clusters = 0
    for members in groups.values():
        if len(members) < 2:
            continue                                 # singletons are their own split key
        cur = conn.execute(
            "INSERT INTO duplicate_clusters (match_type, n_members, created_at)"
            " VALUES ('exact_or_perceptual', ?, ?)", (len(members), _now()))
        cid = cur.lastrowid
        conn.executemany("INSERT INTO cluster_members (cluster_id, image_id) VALUES (?,?)",
                         [(cid, m) for m in members])
        n_clusters += 1
    conn.execute("""
        UPDATE duplicate_clusters SET
          spans_datasets = (SELECT COUNT(DISTINCT i.dataset) FROM cluster_members m
                            JOIN images i ON i.image_id = m.image_id
                            WHERE m.cluster_id = duplicate_clusters.cluster_id),
          spans_classes  = (SELECT COUNT(DISTINCT i.class_label) FROM cluster_members m
                            JOIN images i ON i.image_id = m.image_id
                            WHERE m.cluster_id = duplicate_clusters.cluster_id)""")
    conn.commit()
    return {"clusters": n_clusters,
            "images_in_clusters": sum(len(m) for m in groups.values() if len(m) > 1)}


def image_cluster_map(conn) -> Dict[int, int]:
    """image_id -> cluster_id. Singletons get unique negative ids so EVERY
    image has a split key."""
    m = {r["image_id"]: r["cluster_id"]
         for r in conn.execute("SELECT cluster_id, image_id FROM cluster_members")}
    nxt = -1
    for (iid,) in conn.execute("SELECT image_id FROM images ORDER BY image_id"):
        if iid not in m:
            m[iid] = nxt
            nxt -= 1
    return m


def make_splits(conn, dataset: str, split_version: str,
                ratios=(0.70, 0.15, 0.15), seed: int = 42,
                respect_original: bool = False) -> dict:
    """THE LEAKAGE FIREWALL. Split key priority: patient_id -> duplicate
    cluster -> image. All images sharing a key land in the same split."""
    rng = random.Random(seed)
    rows = conn.execute(
        "SELECT image_id, class_label, patient_id, original_split FROM images"
        " WHERE dataset = ?", (dataset,)).fetchall()
    if not rows:
        raise LeakageError(f"No audited images for '{dataset}'. Run audit_datasets.py first.")
    cmap = image_cluster_map(conn)
    keys: Dict[str, list] = {}
    for r in rows:
        key = (f"patient:{r['patient_id']}" if r["patient_id"]
               else f"cluster:{cmap[r['image_id']]}")
        keys.setdefault(key, []).append((r["image_id"], r["class_label"], r["original_split"]))

    by_class: Dict[str, list] = {}
    for key, items in keys.items():
        cls = Counter(c for _, c, _ in items).most_common(1)[0][0]
        by_class.setdefault(cls, []).append(key)

    assignment: Dict[str, str] = {}
    contaminated = []
    for cls, keylist in sorted(by_class.items()):
        rng.shuffle(keylist)
        if respect_original:
            pool = []
            for k in keylist:
                origs = {o for _, _, o in keys[k]}
                if origs == {"test_orig"}:
                    assignment[k] = "test"
                elif "test_orig" in origs and len(origs) > 1:
                    contaminated.append(k)
                    assignment[k] = "test"        # keep possibly-leaky data out of training
                else:
                    pool.append(k)
            n_val = int(round(len(pool) * ratios[1] / (ratios[0] + ratios[1])))
            for i, k in enumerate(pool):
                assignment[k] = "val" if i < n_val else "train"
        else:
            n_tr = int(round(len(keylist) * ratios[0]))
            n_va = int(round(len(keylist) * ratios[1]))
            for i, k in enumerate(keylist):
                assignment[k] = ("train" if i < n_tr
                                 else "val" if i < n_tr + n_va else "test")

    conn.execute("DELETE FROM splits WHERE split_version = ?", (split_version,))
    for key, items in keys.items():
        conn.executemany(
            "INSERT INTO splits (split_version, image_id, split) VALUES (?,?,?)",
            [(split_version, iid, assignment[key]) for iid, _, _ in items])
    conn.commit()
    if contaminated:
        print(f"[WARN] {len(contaminated)} split keys span the ORIGINAL train/test "
              f"folders of '{dataset}' (built-in contamination). They were routed to "
              f"our test split and removed from training.")
    assert_no_leakage(conn, split_version)
    return split_counts(conn, split_version, dataset)


def assert_no_leakage(conn, split_version: str) -> None:
    """Hard gate: any near-duplicate or same-patient pair across different
    splits aborts the pipeline."""
    q_cluster = """
    SELECT s1.split AS a, s2.split AS b, COUNT(*) AS n
    FROM cluster_members m1
    JOIN cluster_members m2 ON m1.cluster_id = m2.cluster_id AND m1.image_id < m2.image_id
    JOIN splits s1 ON s1.image_id = m1.image_id AND s1.split_version = :v
    JOIN splits s2 ON s2.image_id = m2.image_id AND s2.split_version = :v
    WHERE s1.split <> s2.split GROUP BY 1, 2"""
    bad = conn.execute(q_cluster, {"v": split_version}).fetchall()
    if bad:
        raise LeakageError("Duplicate-cluster leakage in split "
                           f"'{split_version}': "
                           + "; ".join(f"{r['a']}<->{r['b']}: {r['n']}" for r in bad))
    q_patient = """
    SELECT s1.split AS a, s2.split AS b, COUNT(*) AS n
    FROM images i1
    JOIN images i2 ON i1.patient_id IS NOT NULL AND i1.patient_id = i2.patient_id
                   AND i1.image_id < i2.image_id
    JOIN splits s1 ON s1.image_id = i1.image_id AND s1.split_version = :v
    JOIN splits s2 ON s2.image_id = i2.image_id AND s2.split_version = :v
    WHERE s1.split <> s2.split GROUP BY 1, 2"""
    bad = conn.execute(q_patient, {"v": split_version}).fetchall()
    if bad:
        raise LeakageError("Patient-level leakage in split "
                           f"'{split_version}': "
                           + "; ".join(f"{r['a']}<->{r['b']}: {r['n']}" for r in bad))


def split_counts(conn, split_version: str, dataset: str) -> dict:
    out = {}
    for r in conn.execute(
            """SELECT s.split AS split, COUNT(*) AS n FROM splits s
               JOIN images i ON i.image_id = s.image_id
               WHERE s.split_version = ? AND i.dataset = ?
               GROUP BY 1""", (split_version, dataset)):
        out[r["split"]] = r["n"]
    return out


def cross_dataset_overlap(conn) -> list:
    return conn.execute("""
        SELECT i.dataset AS a, j.dataset AS b, COUNT(*) AS pairs
        FROM cluster_members m1
        JOIN cluster_members m2 ON m1.cluster_id = m2.cluster_id
                                 AND m1.image_id < m2.image_id
        JOIN images i ON i.image_id = m1.image_id
        JOIN images j ON j.image_id = m2.image_id
        WHERE i.dataset <> j.dataset
        GROUP BY 1, 2 ORDER BY 3 DESC""").fetchall()

def contaminated_image_ids(conn, dataset: str, source: str, split_version: str) -> set:
    """image_ids of `dataset` sharing a duplicate cluster with an image from the
    TRAIN split of `source`. The complement is the measured-clean external set."""
    rows = conn.execute("""
        SELECT DISTINCT i.image_id FROM images i
        JOIN cluster_members m1 ON m1.image_id = i.image_id
        JOIN cluster_members m2 ON m2.cluster_id = m1.cluster_id
        JOIN images j ON j.image_id = m2.image_id AND j.dataset = :src
        JOIN splits s ON s.image_id = j.image_id
              AND s.split_version = :v AND s.split = 'train'
        WHERE i.dataset = :ds""",
        {"src": source, "v": split_version, "ds": dataset}).fetchall()
    return {r[0] for r in rows}


# ---------------- experiment registry ----------------

def register_experiment(conn, experiment_id, cfg: dict, env: dict,
                        dataset, model, seed, checkpoint_dir) -> None:
    conn.execute(
        """INSERT INTO experiments (experiment_id, model, dataset, seed, git_commit,
           config_json, env_json, status, started_at, checkpoint_dir)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(experiment_id) DO UPDATE SET status='running',
           started_at=excluded.started_at""",
        (experiment_id, model, dataset, seed, env.get("git_commit", "NO_GIT"),
         json.dumps(cfg, sort_keys=True), json.dumps(env, sort_keys=True),
         "running", _now(), checkpoint_dir))
    conn.commit()


def finish_experiment(conn, experiment_id, status: str, notes: str = "") -> None:
    conn.execute("UPDATE experiments SET status=?, finished_at=?, notes=? WHERE experiment_id=?",
                 (status, _now(), notes, experiment_id))
    conn.commit()


def log_eval(conn, experiment_id, eval_name, dataset, split, metrics: dict) -> None:
    conn.execute(
        """INSERT INTO experiment_metrics (experiment_id, eval_name, dataset, split,
           metrics_json, created_at) VALUES (?,?,?,?,?,?)
           ON CONFLICT(experiment_id, eval_name) DO UPDATE SET
           metrics_json=excluded.metrics_json, created_at=excluded.created_at""",
        (experiment_id, eval_name, dataset, split, json.dumps(metrics, sort_keys=True), _now()))
    conn.commit()


def log_explanation(conn, experiment_id, image_id, method, map_path, overlay_path,
                    predicted, true_label, confidence, faith_imp=None, faith_rand=None) -> None:
    conn.execute(
        """INSERT INTO explanations (experiment_id, image_id, method, map_path,
           overlay_path, predicted, true_label, confidence,
           faith_drop_important, faith_drop_random, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (experiment_id, image_id, method, map_path, overlay_path, predicted,
         true_label, float(confidence), faith_imp, faith_rand, _now()))
    conn.commit()