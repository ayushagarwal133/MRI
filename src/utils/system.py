"""Hardware detection, seeding, environment capture. Fails loudly, prints loudly."""
import os, platform, random, subprocess, sys

import numpy as np
import torch


def hardware_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        info["cuda_version"] = torch.version.cuda
    return info


def print_hardware() -> None:
    print("=" * 64)
    for k, v in hardware_info().items():
        print(f"{k:<16}: {v}")
    print("=" * 64)


def get_device(explicit: str = "auto") -> torch.device:
    if explicit and explicit != "auto":
        return torch.device(explicit)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python/numpy/torch/cuda. Remaining nondeterminism: CUDA atomic
    ops (e.g. some backward kernels) — documented limitation, not fixed by
    cudnn flags. Record seeds in the experiment registry (we do)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "NO_GIT"