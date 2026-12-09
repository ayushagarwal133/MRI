"""PyTorch dataset that reads splits ONLY from the registry DB.
v3: label_map parameter (external/binary datasets) + module-level seed_worker
(Windows multiprocessing pickling fix). Default behavior unchanged."""
import sqlite3
from collections import Counter
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# Canonical class order (alphabetical) - the single label mapping of the project.
LABELS = ["glioma", "meningioma", "notumor", "pituitary"]
LABEL_TO_IDX = {l: i for i, l in enumerate(LABELS)}

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class MRIDataset(Dataset):
    def __init__(self, db_path: str, dataset: str, image_size: int,
                 channels: str = "rgb3", train: bool = False,
                 augmentation: Optional[dict] = None,
                 split_version: Optional[str] = None,
                 split: Optional[str] = None,
                 max_per_class: Optional[int] = None,
                 normalize: str = "imagenet",
                 external: bool = False,
                 label_map: Optional[dict] = None,
                 exclude_ids=None):
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        if external:
            rows = conn.execute(
                "SELECT image_id, absolute_path, class_label FROM images WHERE dataset=?",
                (dataset,)).fetchall()
        else:
            if split is None or split_version is None:
                raise ValueError("split and split_version are required unless external=True")
            rows = conn.execute(
                """SELECT s.image_id, i.absolute_path, i.class_label
                   FROM splits s JOIN images i ON i.image_id = s.image_id
                   WHERE s.split_version=? AND s.split=? AND i.dataset=?""",
                (split_version, split, dataset)).fetchall()
        conn.close()
        if exclude_ids:
            bad = set(int(i) for i in exclude_ids)
            rows = [r for r in rows if r["image_id"] not in bad]

        # Default: canonical 4-class map. External/binary datasets may pass their
        # own (e.g. {"tumor": 1, "notumor": 0} for BR35H binary evaluation).
        self.label_map = label_map or LABEL_TO_IDX
        items = []
        for r in rows:
            label = r["class_label"]
            if label not in self.label_map:
                raise RuntimeError(
                    f"Label '{label}' not mapped for dataset '{dataset}' "
                    f"({r['absolute_path']}). Fix configs/datasets.yaml or pass label_map.")
            items.append((r["absolute_path"], self.label_map[label], r["image_id"]))
        if not items:
            raise RuntimeError(f"Empty dataset selection: dataset={dataset} split={split}")

        if max_per_class:  # DEBUG mode: deterministic tiny subset
            per_class = {}
            keep = []
            for it in items:
                c = per_class.get(it[1], 0)
                if c < max_per_class:
                    keep.append(it)
                    per_class[it[1]] = c + 1
            items = keep

        self.items = items
        self.channels = channels
        self.transform = self._build_transforms(image_size, channels, train,
                                                augmentation, normalize)

    @staticmethod
    def _build_transforms(size, channels, train, aug, normalize):
        t = [T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR)]
        if train and aug and aug.get("enabled", True):
            rot = aug.get("rotation") or 0
            tr, sc = aug.get("translate"), aug.get("scale")
            if rot or tr or sc:
                t.append(T.RandomAffine(
                    rot, translate=(tr, tr) if tr else None,
                    scale=(1 - sc, 1 + sc) if sc else None))
            if aug.get("brightness"):
                t.append(T.ColorJitter(brightness=aug["brightness"]))
            if aug.get("hflip"):       # OFF by default: laterality is a real
                t.append(T.RandomHorizontalFlip(0.5))   # anatomical concern in brain MRI
        t.append(T.ToTensor())
        if normalize == "imagenet":
            t.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
        else:
            n = 3 if channels == "rgb3" else 1
            t.append(T.Normalize([0.5] * n, [0.5] * n))
        return T.Compose(t)

    def __len__(self):
        return len(self.items)

    def label_counts(self):
        return Counter(y for _, y, _ in self.items)

    def __getitem__(self, i):
        path, y, iid = self.items[i]
        try:
            img = Image.open(path)
            img = img.convert("RGB" if self.channels == "rgb3" else "L")
        except Exception as e:
            raise RuntimeError(f"Corrupted image {path}: {e}. "
                               f"Re-run audit_datasets.py to regenerate the report.")
        return self.transform(img), y, iid


def seed_worker(worker_id: int) -> None:
    """Seed numpy + python RNGs inside each DataLoader worker.

    MUST live at module level, NOT nested inside build_dataloaders: Windows
    *spawns* worker processes (no fork), and the worker function is pickled
    by reference -- nested/local functions cannot be pickled ("Can't pickle
    local object"). torch.initial_seed() inside a worker returns that
    worker's own base seed (derived from the fixed-seed generator we pass
    to the DataLoader), so every worker gets a unique AND reproducible seed.
    """
    import random
    import numpy as np
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloaders(cfg: dict):
    from torch.utils.data import DataLoader
    d = cfg["data"]
    norm = "imagenet" if cfg["model"].get("cnn", {}).get("pretrained") or \
        cfg["model"].get("vit", {}).get("pretrained") else "half"
    common = dict(db_path=d["db"], dataset=d["dataset"], image_size=d["image_size"],
                  channels=d.get("channels", "rgb3"), normalize=norm,
                  max_per_class=d.get("max_per_class"))
    ds_train = MRIDataset(split_version=d["split_version"], split="train", train=True,
                          augmentation=d.get("augmentation"), **common)
    ds_val = MRIDataset(split_version=d["split_version"], split="val", **common)
    ds_test = MRIDataset(split_version=d["split_version"], split="test", **common)

    g = torch.Generator().manual_seed(cfg.get("seed", 42))
    nw = d.get("num_workers", 4)

    def mk(ds, shuffle, drop_last):
        return DataLoader(ds, batch_size=d["batch_size"], shuffle=shuffle, num_workers=nw,
                          pin_memory=True, worker_init_fn=seed_worker, generator=g,
                          persistent_workers=nw > 0, drop_last=drop_last)

    return mk(ds_train, True, True), mk(ds_val, False, False), mk(ds_test, False, False)