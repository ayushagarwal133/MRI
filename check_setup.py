"""Preflight check: file placement + folders + environment.
Run from the project root:  python check_setup.py"""
import importlib.util, os, sys

PROJECT_FILES = {
    "requirements.txt": "message 3", ".gitignore": "message 3",
    "configs/datasets.yaml": "message 1 + figshare fix (message 2)",
    "configs/baseline_cnn.yaml": "this message", "configs/vit.yaml": "this message",
    "configs/concat.yaml": "this message", "configs/cafnet.yaml": "message 1",
    "configs/debug.yaml": "message 1",
    "src/utils/system.py": "message 1", "src/utils/config.py": "message 1",
    "src/datasets/registry.py": "message 1", "src/datasets/loader.py": "message 1",
    "src/models/cnn.py": "message 1", "src/models/vit.py": "message 1",
    "src/models/fusion.py": "message 1", "src/models/cafnet.py": "message 1",
    "src/training/trainer.py": "message 1", "src/evaluation/metrics.py": "message 1",
    "src/explainability/gradcam.py": "message 1",
    "src/explainability/faithfulness.py": "message 1",
    "src/explainability/shap_explainer.py": "message 3",
    "scripts/audit_datasets.py": "message 1 + patch (message 2)",
    "scripts/prepare_data.py": "message 1", "scripts/train.py": "message 1",
    "scripts/evaluate.py": "message 1", "scripts/explain.py": "message 3 (replaces msg 1!)",
    "scripts/make_tables.py": "message 3", "scripts/convert_figshare.py": "message 2",
    "dashboard/app.py": "message 1", "tests/test_core.py": "message 1",
    "docs/provenance.md": "message 1", "docs/references.md": "message 1",
}
FOLDERS = ["data/raw", "data/splits", "results", "experiments", "docs",
           "notebooks", "dashboard", "tests", "configs", "scripts",
           "src/utils", "src/datasets", "src/models", "src/training",
           "src/evaluation", "src/explainability"]
PACKAGES = ["torch", "torchvision", "timm", "numpy", "pandas", "sklearn",
            "matplotlib", "PIL", "imagehash", "yaml", "scipy", "shap", "pytest", "tqdm"]

def main():
    print("=" * 62, "\nPREFLIGHT CHECK\n" + "=" * 62)
    missing = []
    for path, src in PROJECT_FILES.items():
        ok = os.path.exists(path) and os.path.getsize(path) > 0
        print(f"  {'OK     ' if ok else 'MISSING'} {path:<42} ({src})")
        if not ok:
            missing.append(path)
    for f in FOLDERS:
        os.makedirs(f, exist_ok=True)
    for root, dirs, files in os.walk("src"):
        if "__init__.py" not in files:
            open(os.path.join(root, "__init__.py"), "w").close()
            print(f"  created  {os.path.join(root, '__init__.py')}")
    print("-" * 62, "\nENVIRONMENT")
    print(f"  python : {sys.version.split()[0]}   (need 3.10+)")
    for pkg in PACKAGES:
        print(f"  {pkg:<12}: {'OK' if importlib.util.find_spec(pkg) else 'NOT INSTALLED'}")
    if importlib.util.find_spec("torch"):
        import torch
        print(f"  torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            print(f"  GPU: {torch.cuda.get_device_name(0)} ({p.total_memory/1e9:.1f} GB)")
        else:
            print("  !! CUDA NOT available -> you have the CPU-only torch.")
            print("  !! Fix: pip uninstall torch torchvision -y")
            print("  !! then install from https://pytorch.org (pip + your OS + CUDA)")
    print("=" * 62)
    if missing:
        print(f"{len(missing)} file(s) MISSING. Copy them from the chat into the exact")
        print("paths above, then run this script again.")
        sys.exit(1)
    print("All files present. Next: venv + CUDA torch + requirements,")
    print("dataset into data/raw/, then run the pipeline in order.")

if __name__ == "__main__":
    main()