"""Training engine: AMP, grad accumulation, clipping, cosine+warmup, early
stopping on VALIDATION only (test is touched exactly once, at the end)."""
import csv, json, math, os, time

import numpy as np
import torch, torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score

from ..datasets.registry import (finish_experiment, register_experiment)
from ..models import build_model
from ..datasets.loader import build_dataloaders, LABELS
from ..utils.system import get_device, git_commit, hardware_info, set_seed


class _EarlyStop:
    def __init__(self, metric: str, patience: int):
        self.metric, self.patience, self.best, self.count = metric, patience, -1e9, 0

    def step(self, value: float) -> bool:
        if value > self.best:
            self.best, self.count = value, 0
            return True                      # improved
        self.count += 1
        return self.count >= self.patience   # stop


class Trainer:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        set_seed(cfg.get("seed", 42), cfg["train"].get("deterministic", True))
        self.device = get_device(cfg.get("device", "auto"))
        self.exp_id = cfg["experiment_name"]
        self.run_dir = os.path.join(cfg.get("checkpoint_dir", "experiments"), self.exp_id)
        os.makedirs(self.run_dir, exist_ok=True)

        self.model = build_model(cfg).to(self.device)
        self.train_loader, self.val_loader, self.test_loader = build_dataloaders(cfg)

        tr = cfg["train"]
        weights = None
        if cfg["data"].get("class_weights") == "auto":
            counts = np.zeros(len(LABELS))
            for y, n in self.train_loader.dataset.label_counts().items():
                counts[y] = n
            w = counts.sum() / (len(LABELS) * np.maximum(counts, 1))
            weights = torch.tensor(w, dtype=torch.float32, device=self.device)
        self.loss_fn = nn.CrossEntropyLoss(weight=weights,
                                           label_smoothing=tr.get("label_smoothing", 0.0))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=tr["lr"],
                                     weight_decay=tr.get("weight_decay", 0.05))
        steps_per_epoch = max(1, len(self.train_loader) // tr.get("grad_accum", 1))
        total = steps_per_epoch * tr["epochs"]
        warm = steps_per_epoch * tr.get("warmup_epochs", 0)

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            p = (step - warm) / max(1, total - warm)
            return max(0.01, 0.5 * (1 + math.cos(math.pi * p)))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lr_lambda)
        self.amp = tr.get("amp", True) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp) \
            if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=self.amp)
        self.es = _EarlyStop(**tr.get("early_stop", {"metric": "val_f1_macro", "patience": 12}))

        self.metrics_csv = os.path.join(self.run_dir, "metrics.csv")
        with open(self.metrics_csv, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "phase", "loss", "acc", "bal_acc",
                                    "f1_macro", "lr", "seconds"])
        env = {**hardware_info(), "git_commit": git_commit()}
        register_experiment(_conn(cfg), self.exp_id, cfg, env, cfg["data"]["dataset"],
                            cfg["model"]["name"], cfg.get("seed", 42), self.run_dir)

    def _autocast(self):
        if hasattr(torch.amp, "autocast"):
            return torch.amp.autocast("cuda", enabled=self.amp)
        return torch.cuda.amp.autocast(enabled=self.amp)

    def _phase(self, loader, train: bool):
        from ..models import model_logits
        self.model.train(train)
        total_loss, ys, yh = 0.0, [], []
        accum = self.cfg["train"].get("grad_accum", 1)
        t0 = time.time()
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for i, (x, y, _) in enumerate(loader):
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                with self._autocast():
                    logits = model_logits(self.model, x)
                    loss = self.loss_fn(logits, y)
                if train:
                    step_loss = loss / accum
                    self.scaler.scale(step_loss).backward()
                    if (i + 1) % accum == 0 or i == len(loader) - 1:
                        self.scaler.unscale_(self.opt)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                       self.cfg["train"].get("clip_grad", 5.0))
                        self.scaler.step(self.opt)
                        self.scaler.update()
                        self.opt.zero_grad(set_to_none=True)
                        self.sched.step()
                total_loss += loss.item() * y.size(0)
                ys.extend(y.tolist())
                yh.extend(logits.argmax(1).tolist())
        n = len(ys)
        return {"loss": total_loss / max(n, 1), "acc": float(np.mean(np.array(ys) == yh)),
                "bal_acc": float(balanced_accuracy_score(ys, yh)),
                "f1_macro": float(f1_score(ys, yh, average="macro", zero_division=0)),
                "seconds": round(time.time() - t0, 1)}

    def _save(self, path, full: bool):
        state = {"model": self.model.state_dict(), "cfg": self.cfg, "epoch": self.epoch}
        if full:
            state.update({"optimizer": self.opt.state_dict(),
                          "scheduler": self.sched.state_dict(),
                          "scaler": self.scaler.state_dict(),
                          "best": self.es.best})
        torch.save(state, path)

    def train(self):
        tr = self.cfg["train"]
        last = os.path.join(self.run_dir, "last.pt")
        start_epoch, self.epoch = 0, 0
        if tr.get("resume", True) and os.path.exists(last):
            ck = torch.load(last, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.opt.load_state_dict(ck["optimizer"])
            self.sched.load_state_dict(ck["scheduler"])
            self.scaler.load_state_dict(ck["scaler"])
            self.es.best, start_epoch = ck["best"], ck["epoch"] + 1
            print(f"[resume] from epoch {start_epoch}")
        try:
            for self.epoch in range(start_epoch, tr["epochs"]):
                trm = self._phase(self.train_loader, True)
                self._log(self.epoch, "train", trm, self.opt.param_groups[0]["lr"])
                vm = self._phase(self.val_loader, False)
                self._log(self.epoch, "val", vm, self.opt.param_groups[0]["lr"])
                improved = self.es.step(vm["f1_macro"])
                self._save(last, full=True)
                if improved:
                    self._save(os.path.join(self.run_dir, "best.pt"), full=False)
                print(f"epoch {self.epoch:03d} | train {trm['loss']:.3f}/{trm['acc']:.3f}"
                      f" | val loss {vm['loss']:.3f} acc {vm['acc']:.3f}"
                      f" f1 {vm['f1_macro']:.3f}" + ("  *" if improved else ""))
                if self.es.count >= self.es.patience:
                    print(f"[early-stop] no val improvement for {self.es.patience} epochs")
                    break
            # ---- test touched exactly ONCE, with the selected best model ----
            best = os.path.join(self.run_dir, "best.pt")
            self.model.load_state_dict(torch.load(best, map_location=self.device,
                                                  weights_only=False)["model"])
            tm = self._phase(self.test_loader, False)
            self._log(self.epoch, "test", tm, self.opt.param_groups[0]["lr"])
            finish_experiment(_conn(self.cfg), self.exp_id, "done",
                              f"best val f1 {self.es.best:.4f}")
            print(f"[test] {tm}")
            return tm
        except Exception as e:
            finish_experiment(_conn(self.cfg), self.exp_id, "failed", str(e)[:500])
            raise

    def _log(self, epoch, phase, m, lr):
        with open(self.metrics_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoch, phase, m["loss"], m["acc"], m["bal_acc"],
                                    m["f1_macro"], lr, m["seconds"]])


def _conn(cfg):
    from ..datasets.registry import connect
    return connect(cfg["data"]["db"])