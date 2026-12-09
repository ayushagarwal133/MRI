"""Convert Figshare .mat archive (Cheng et al.) to class/patient PNG folders.
v2: the figshare .mat files are MATLAB v7.3 = HDF5 containers, which
scipy.io.loadmat CANNOT read ("Please use HDF reader for matlab v7.3").
We try scipy (older v7.2) first and fall back to h5py (v7.3).

Install first:  pip install h5py
Usage:  python scripts/convert_figshare.py --in data/raw/figshare_mat --out data/raw/figshare
.mat labels: 1=meningioma, 2=glioma, 3=pituitary.
Output layout: <class>/<patientID>/<counter>.png  -> enables patient-level splits.

Scientific note: MATLAB v7.3 stores arrays column-major with HDF5 dims
reversed, so h5py returns the TRANSPOSE of the original image. We apply .T
-- many public converters skip this and ship diagonally-mirrored images.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def _pid_num(v):
    if v is None:
        return None
    a = np.asarray(v).ravel()
    if a.size == 0:
        return None
    try:
        return f"P{int(a[0]):03d}"
    except (ValueError, TypeError):
        return None


def _pid_h5(cj):
    if "PID" not in cj:
        return None
    v = np.asarray(cj["PID"][()])
    if v.size == 0:
        return None
    if v.dtype.kind in ("U", "S", "O"):
        s = str(v.ravel()[0]).strip()
        return s or None
    vals = v.ravel()
    if vals.dtype == np.uint16 and vals.size > 1:      # MATLAB char array codes
        s = "".join(chr(int(c)) for c in vals if int(c) > 0)
        return s or None
    return _pid_num(vals)


def _read_scipy(path: Path):
    import scipy.io as sio
    m = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    if "cjdata" not in m:
        return None
    cj = m["cjdata"]

    def get(k):
        if hasattr(cj, k):
            return getattr(cj, k)
        return cj[k] if hasattr(cj, "keys") and k in cj else None

    img = np.asarray(get("image"), dtype=float)        # scipy handles column-major
    label = int(np.asarray(get("label")).ravel()[0])
    pid_raw = get("PID")
    pid = pid_raw if isinstance(pid_raw, str) else _pid_num(pid_raw)
    return img, label, pid


def _read_h5(path: Path):
    import h5py
    with h5py.File(str(path), "r") as f:
        if "cjdata" not in f:
            return None
        cj = f["cjdata"]
        img = np.asarray(cj["image"][()], dtype=float).T   # undo MATLAB transpose
        label = int(np.asarray(cj["label"][()]).ravel()[0])
        return img, label, _pid_h5(cj)


def read_cj(path: Path):
    """Try scipy (v7.2) first, then h5py (v7.3/HDF5)."""
    try:
        out = _read_scipy(path)
        if out is not None:
            return out
    except NotImplementedError:
        pass                                            # v7.3 -> fall through to h5py
    return _read_h5(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, dst = Path(args.inp), Path(args.out)
    mats = sorted(src.glob("**/*.mat"))
    if not mats:
        raise SystemExit(f"No .mat files under {src}. Unzip the 4 Figshare zips there first.")
    print(f"[convert] {len(mats)} .mat files")

    counts, patients, skipped = defaultdict(int), set(), []
    counters = defaultdict(int)
    for n, p in enumerate(mats, 1):
        try:
            rec = read_cj(p)
        except Exception as e:
            skipped.append((p.name, f"{type(e).__name__}: {e}"))
            continue
        if rec is None:
            skipped.append((p.name, "no cjdata"))
            continue
        img, label, pid = rec
        cls = LABELS.get(label)
        if cls is None:
            raise RuntimeError(f"Unknown label {label} in {p}")
        pid = str(pid) if pid else "PID_unknown"
        outdir = dst / cls / pid
        outdir.mkdir(parents=True, exist_ok=True)
        counters[(cls, pid)] += 1
        arr = img - img.min()
        arr = (255.0 * arr / max(arr.max(), 1e-8)).astype(np.uint8)
        Image.fromarray(arr, mode="L").save(outdir / f"{counters[(cls, pid)]:04d}.png")
        counts[cls] += 1
        patients.add((cls, pid))
        if n % 500 == 0:
            print(f"  ... {n} / {len(mats)}")

    print("[convert] done:")
    for c in sorted(counts):
        npat = sum(1 for k in patients if k[0] == c)
        print(f"  {c:<12} {counts[c]:>5} images from {npat:>4} patients")
    if skipped:
        print(f"[convert] SKIPPED {len(skipped)} files -- investigate before continuing:")
        for name, err in skipped[:20]:
            print(f"    {name}: {err}")
        raise SystemExit("Unreadable .mat files present -- failing loudly, not silently.")
    print(f"[convert] output -> {dst}\\<class>\\<patient>\\<img>.png")


if __name__ == "__main__":
    main()