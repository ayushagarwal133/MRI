"""Metrics + report figures. Multiclass ROC-AUC uses one-vs-rest on softmax
probabilities (appropriate strategy); ECE for calibration. No fabricated rows:
reports exist only after a real run."""
import json, os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_curve)


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    ece, n = 0.0, len(conf)
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def compute_metrics(y_true, y_pred, probs, class_names):
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    present = [i for i in range(len(class_names)) if (np.array(y_true) == i).sum() > 0]
    try:
        auc = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(
            y_true, probs, multi_class="ovr",
            labels=range(len(class_names)))) if len(present) == len(class_names) else None
    except Exception:
        auc = None
    conf = probs.max(1)
    correct = (np.array(y_pred) == np.array(y_true)).astype(float)
    return {"accuracy": float((np.array(y_pred) == np.array(y_true)).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "precision_macro": float(p.mean()), "recall_macro": float(r.mean()),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "auc_ovr": auc, "ece": expected_calibration_error(conf, correct),
            "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                              "f1": float(f1[i]), "support": int(sup[i])}
                          for i, c in enumerate(class_names)},
            "confusion_matrix": confusion_matrix(y_true, y_pred,
                                                 labels=range(len(class_names))).tolist()}


def save_report(out_dir, metrics, probs, y_true, y_pred, class_names):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    import csv
    with open(os.path.join(out_dir, "per_class.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for c, m in metrics["per_class"].items():
            w.writerow([c, m["precision"], m["recall"], m["f1"], m["support"]])
    cm = np.array(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    ax.set_xlabel("predicted"), ax.set_ylabel("true"), ax.set_title("Confusion matrix")
    fig.tight_layout(), fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=300)
    plt.close(fig)
    present = [i for i in range(len(class_names)) if (np.array(y_true) == i).sum() > 0]
    fig, ax = plt.subplots(figsize=(5, 4))
    for i in present:
        fpr, tpr, _ = roc_curve((np.array(y_true) == i).astype(int), probs[:, i])
        ax.plot(fpr, tpr, label=class_names[i])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("FPR"), ax.set_ylabel("TPR"), ax.set_title("ROC (one-vs-rest)")
    ax.legend(fontsize=8)
    fig.tight_layout(), fig.savefig(os.path.join(out_dir, "roc.png"), dpi=300)
    plt.close(fig)


def run_inference(model, loader, device):
    """Returns y_true, y_pred, probs (softmax). Uses the (logits, cache) contract."""
    from ..models import model_logits
    model.eval()
    ys, yh, ps = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            logits = model_logits(model, x)
            probs = torch.softmax(logits, dim=1)
            ys.extend(y.tolist()), yh.extend(logits.argmax(1).tolist())
            ps.extend(probs.cpu().numpy())
    return np.array(ys), np.array(yh), np.array(ps)