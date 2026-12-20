"""Two-phase transfer learning trainer with early stopping and checkpointing."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from pcos_xai import CLASS_NAMES
from pcos_xai.config import ProjectConfig
from pcos_xai.evaluation.metrics import compute_binary_metrics
from pcos_xai.models.mobilenetv2 import build_model
from pcos_xai.training.losses import build_criterion


@dataclass
class EpochRecord:
    epoch: int
    phase: str
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    val_f1: float
    val_roc_auc: float
    lr: float
    duration_sec: float


@dataclass
class TrainHistory:
    epochs: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    best_val_auc: float = 0.0
    best_val_acc: float = 0.0
    checkpoint_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "best_epoch": self.best_epoch,
            "best_val_auc": self.best_val_auc,
            "best_val_acc": self.best_val_acc,
            "checkpoint_path": self.checkpoint_path,
            "epochs": [asdict(e) for e in self.epochs],
        }

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


class TwoPhaseTrainer:
    """Train MobileNetV2 with Phase 1 head warmup and Phase 2 top-block fine-tuning."""

    def __init__(
        self,
        model: nn.Module,
        cfg: ProjectConfig,
        device: torch.device,
        class_weights: torch.Tensor | None = None,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        weights = class_weights if cfg.training.use_class_weights else None
        self.criterion = build_criterion(
            loss_type=cfg.training.loss_type,
            class_weights=weights,
            label_smoothing=cfg.training.label_smoothing,
            focal_gamma=cfg.training.focal_gamma,
            device=device,
        )
        self.amp_enabled = bool(cfg.training.use_amp and device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

    def _run_epoch(
        self,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> tuple[float, np.ndarray, np.ndarray]:
        is_train = optimizer is not None
        self.model.train(mode=is_train)

        total_loss = 0.0
        total_samples = 0
        all_probs: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            for images, targets in loader:
                images = images.to(self.device, non_blocking=True)
                targets = targets.to(self.device, non_blocking=True)

                if is_train:
                    optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                    logits = self.model(images)
                    loss = self.criterion(logits, targets)

                if is_train and optimizer is not None:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(optimizer)
                    self.scaler.update()

                bs = images.size(0)
                total_loss += float(loss.item()) * bs
                total_samples += bs
                probs = torch.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy()
                all_probs.append(probs)
                all_targets.append(targets.detach().cpu().numpy())

        mean_loss = total_loss / max(total_samples, 1)
        y_prob = np.concatenate(all_probs) if all_probs else np.empty(0, dtype=np.float32)
        y_true = np.concatenate(all_targets) if all_targets else np.empty(0, dtype=np.int64)
        return mean_loss, y_true, y_prob

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        output_dir: str | Path,
        extra_metadata: dict[str, Any] | None = None,
    ) -> TrainHistory:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "best_model.pt"

        total_epochs = self.cfg.training.epochs
        freeze_epochs = min(self.cfg.model.freeze_backbone_epochs, total_epochs)

        # Phase 1 optimizer (head warmup)
        if hasattr(self.model, "freeze_backbone"):
            self.model.freeze_backbone()
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=self.cfg.training.head_lr,
            weight_decay=self.cfg.training.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(freeze_epochs, 1),
            eta_min=self.cfg.training.head_lr * 0.1,
        )
        phase_name = "head_warmup"

        best_score = -1.0
        best_val_acc = 0.0
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        patience_counter = 0
        history = TrainHistory(checkpoint_path=str(ckpt_path))

        for epoch in range(1, total_epochs + 1):
            # Transition into Phase 2 fine-tuning
            if epoch == freeze_epochs + 1:
                phase_name = "fine_tune"
                if hasattr(self.model, "unfreeze_from_block"):
                    self.model.unfreeze_from_block(self.cfg.model.unfreeze_from_block)
                if hasattr(self.model, "parameter_groups"):
                    param_groups = self.model.parameter_groups(
                        head_lr=self.cfg.training.head_lr * 0.5,
                        backbone_lr=self.cfg.training.backbone_lr,
                    )
                else:
                    param_groups = [
                        {"params": [p for p in self.model.parameters() if p.requires_grad], "lr": self.cfg.training.backbone_lr}
                    ]
                optimizer = torch.optim.AdamW(param_groups, weight_decay=self.cfg.training.weight_decay)
                remaining_epochs = max(total_epochs - freeze_epochs, 1)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=remaining_epochs,
                    eta_min=self.cfg.training.backbone_lr * 0.05,
                )

            t0 = time.perf_counter()
            train_loss, train_y, train_prob = self._run_epoch(train_loader, optimizer=optimizer)
            train_acc = float(((train_prob >= 0.5).astype(int) == train_y).mean()) if len(train_y) else 0.0

            eval_loader = val_loader if len(val_loader.dataset) > 0 else train_loader
            val_loss, val_y, val_prob = self._run_epoch(eval_loader, optimizer=None)
            val_metrics = compute_binary_metrics(val_y, val_prob, threshold=0.5)
            scheduler.step()
            duration = time.perf_counter() - t0

            current_lr = float(optimizer.param_groups[-1]["lr"])
            rec = EpochRecord(
                epoch=epoch,
                phase=phase_name,
                train_loss=round(train_loss, 5),
                train_acc=round(train_acc, 5),
                val_loss=round(val_loss, 5),
                val_acc=round(val_metrics["accuracy"], 5),
                val_f1=round(val_metrics["f1_score"], 5),
                val_roc_auc=round(val_metrics["roc_auc"], 5),
                lr=round(current_lr, 8),
                duration_sec=round(duration, 2),
            )
            history.epochs.append(rec)

            print(
                f"[Epoch {epoch:02d}/{total_epochs:02d} | {phase_name:11s}] "
                f"train_loss={rec.train_loss:.4f} train_acc={rec.train_acc:.4f} | "
                f"val_loss={rec.val_loss:.4f} val_acc={rec.val_acc:.4f} "
                f"val_f1={rec.val_f1:.4f} val_auc={rec.val_roc_auc:.4f} ({rec.duration_sec:.1f}s)",
                flush=True,
            )

            # Composite selection score prioritizes ROC-AUC, then accuracy, then Brier calibration
            composite_score = (
                val_metrics["roc_auc"]
                + 0.01 * val_metrics["accuracy"]
                - 0.001 * val_metrics["brier_score"]
            )
            if composite_score > best_score:
                best_score = composite_score
                best_val_acc = val_metrics["accuracy"]
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
                self._save_checkpoint(
                    ckpt_path=ckpt_path,
                    epoch=epoch,
                    val_metrics=val_metrics,
                    extra_metadata=extra_metadata,
                )
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.training.early_stopping_patience and epoch > freeze_epochs:
                    print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).", flush=True)
                    break

        self.model.load_state_dict(best_state)
        history.best_epoch = best_epoch
        history.best_val_auc = round(float(max(e.val_roc_auc for e in history.epochs)), 5) if history.epochs else 0.0
        history.best_val_acc = round(float(best_val_acc), 5)
        history.save(out_dir / "history.json")
        return history

    def _save_checkpoint(
        self,
        ckpt_path: Path,
        epoch: int,
        val_metrics: dict[str, Any],
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "class_names": list(CLASS_NAMES),
            "config": self.cfg.to_dict(),
            "val_metrics": val_metrics,
            "metadata": extra_metadata or {},
        }
        torch.save(payload, ckpt_path)


def load_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore a trained MobileNetV2 (or comparison backbone) checkpoint for inference/eval."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config", {})
    model_cfg = cfg_dict.get("model", {})
    model = build_model(
        backbone=model_cfg.get("backbone", "mobilenet_v2"),
        num_classes=int(model_cfg.get("num_classes", 2)),
        pretrained=False,
        width_mult=float(model_cfg.get("width_mult", 1.0)),
        dropout=float(model_cfg.get("dropout", 0.3)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
