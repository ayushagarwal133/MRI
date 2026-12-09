"""Unit + integration tests. Run BEFORE any real training: pytest tests/ -q
v2: fixed (a) test data overflowing SQLite INTEGER (0xFF<<56 -> 0x7F<<56),
(b) wrong expected CNN channel count (width*8, not width), (c) tamper check
now flips to the OPPOSITE split so the firewall trip is deterministic."""
import sqlite3, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.registry import (SCHEMA, LeakageError, assert_no_leakage,
                                   build_duplicate_clusters, make_splits)
from src.models.fusion import CrossAttentionFusion, ConcatFusion
from src.models import build_model, model_logits


def _cfg():
    return {"experiment_name": "t", "checkpoint_dir": "x",
            "model": {"name": "cafnet", "num_classes": 4,
                      "cnn": {"backbone": "simple", "width": 8, "pretrained": False},
                      "vit": {"source": "scratch", "patch": 8, "dim": 32,
                              "depth": 1, "heads": 2},
                      "fusion": {"d_model": 32, "n_heads": 2, "dropout": 0.0},
                      "head": {"hidden": 16, "dropout": 0.0}},
            "data": {"db": "t.db", "dataset": "d", "split_version": "v1",
                     "image_size": 32, "channels": "rgb3", "batch_size": 2,
                     "num_workers": 0, "max_per_class": None,
                     "augmentation": {"enabled": False}},
            "train": {"epochs": 1, "lr": 1e-3, "weight_decay": 0.0, "amp": False,
                      "grad_accum": 1, "clip_grad": 5.0, "warmup_epochs": 0,
                      "deterministic": True,
                      "early_stop": {"metric": "val_f1_macro", "patience": 99}},
            "seed": 0}


def test_cross_attention_shapes():
    m = CrossAttentionFusion(d_model=64, n_heads=4)
    q, kv = torch.randn(2, 12, 64), torch.randn(2, 49, 64)
    fused, attn = m(q, kv, return_attn=True)
    assert fused.shape == (2, 12, 64) and attn.shape == (2, 4, 12, 49)
    try:
        m(torch.randn(2, 12, 32), kv)     # wrong d_model -> must assert
        assert False, "should have asserted"
    except AssertionError:
        pass


def test_cafnet_forward_backward():
    model = build_model(_cfg())
    x = torch.randn(2, 3, 32, 32)
    logits, cache = model(x)
    assert logits.shape == (2, 4)
    # SimpleCNNBody(width=8) has out_channels = width*8 = 64; 32px / 16 = 2x2 map
    assert cache["cnn_featmap"].shape == (2, model.cnn.out_channels, 2, 2)
    assert cache["vit_tokens"].shape[0] == 2 and cache["vit_tokens"].shape[-1] == 32
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    assert model_logits(model, x).shape == (2, 4)


def test_split_firewall():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row   # registry reads columns BY NAME
    conn.executescript(SCHEMA)
    conn.executescript(SCHEMA)
    conn.execute("INSERT INTO images (dataset, relative_path) VALUES ('d','a')")
    conn.execute("INSERT INTO images (dataset, relative_path) VALUES ('d','b')")
    conn.execute("INSERT INTO images (dataset, relative_path) VALUES ('d','c')")
    # a,b identical (pHash 0); c far away (Hamming 7 > threshold 6).
    # 0x7F<<56 keeps the top bit CLEAR -> safe signed 64-bit for SQLite.
    # (The old value 0xFF<<56 recreated the exact overflow we fixed in registry.py.)
    for i, ph in [(1, 0), (2, 0), (3, 0x7F << 56)]:
        conn.execute("INSERT INTO image_hashes (image_id, md5, sha256, phash, dhash)"
                     " VALUES (?,?,?,?,'x')", (i, f"m{i}", f"s{i}", ph))
    conn.commit()
    build_duplicate_clusters(conn)
    counts = make_splits(conn, "d", "v1", ratios=(0.34, 0.33, 0.33), seed=0)
    assert sum(counts.values()) == 3
    assert_no_leakage(conn, "v1")                     # a,b must share a split
    # Tamper: move image 1 to the OPPOSITE split of its duplicate -> must trip
    cur = conn.execute("SELECT split FROM splits WHERE image_id=1 AND"
                       " split_version='v1'").fetchone()[0]
    flipped = "val" if cur == "train" else "train"
    conn.execute("UPDATE splits SET split=? WHERE image_id=1 AND split_version='v1'",
                 (flipped,))
    conn.commit()
    try:
        assert_no_leakage(conn, "v1")
        raise AssertionError("LeakageError expected but not raised")
    except LeakageError:
        pass


def test_checkpoint_roundtrip(tmp_path):
    m = build_model(_cfg())
    p = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "cfg": _cfg()}, p)
    m2 = build_model(_cfg())
    m2.load_state_dict(torch.load(p, weights_only=False)["model"])
    x = torch.randn(1, 3, 32, 32)
    m2.load_state_dict(torch.load(p, weights_only=False)["model"])
    m.eval()
    m2.eval()                     # disable dropout; BN uses stored stats -> deterministic
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(m(x)[0], m2(x)[0])