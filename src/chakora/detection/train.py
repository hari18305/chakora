"""Training and validation loop for the corner detector (scripts/train_corners.py is the entry point).

Kept free of argument parsing so the pieces can be tested on their own.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from chakora.detection.metrics import corner_errors, summarize
from chakora.detection.model import CornerNet, corner_loss


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 8
    accum_steps: int = 4
    lr: float = 1e-3
    backbone_lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: float = 1.0
    min_lr_frac: float = 0.01
    grad_clip: float = 5.0
    amp: bool = True
    heatmap_weight: float = 1.0
    sigma_cells: float = 1.0
    patience: int = 8
    workers: int = 4
    seed: int = 0


def build_optimizer(model: CornerNet, cfg: TrainConfig) -> torch.optim.Optimizer:
    """AdamW with a lower learning rate for the pretrained backbone than for the new decoder."""
    return torch.optim.AdamW([
        {"params": list(model.backbone_parameters()), "lr": cfg.backbone_lr},
        {"params": list(model.head_parameters()), "lr": cfg.lr},
    ], weight_decay=cfg.weight_decay)


def lr_factor(step: int, warmup_steps: int, total_steps: int, min_frac: float) -> float:
    """Linear warmup from 0 to 1, then cosine from 1 down to min_frac at total_steps."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def train_one_epoch(model: CornerNet, loader: DataLoader, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LambdaLR, scaler: torch.amp.GradScaler,
                    cfg: TrainConfig, device: torch.device, max_steps: int | None = None,
                    on_step=None) -> dict[str, float]:
    """One pass over the loader with gradient accumulation and (on CUDA) mixed precision.

    Each optimizer step averages the gradients of cfg.accum_steps batches, so the effective
    batch is batch_size * accum_steps without the memory of a batch that large.
    """
    model.train()
    use_amp = cfg.amp and device.type == "cuda"
    totals: dict[str, float] = defaultdict(float)
    n = 0
    optimizer.zero_grad(set_to_none=True)
    for i, (images, corners, _) in enumerate(loader):
        if max_steps is not None and i >= max_steps * cfg.accum_steps:
            break
        images, corners = images.to(device, non_blocking=True), corners.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(images)
        losses = corner_loss(out, corners, cfg.heatmap_weight, cfg.sigma_cells)  # float32
        scaler.scale(losses["loss"] / cfg.accum_steps).backward()

        if (i + 1) % cfg.accum_steps == 0:
            scaler.unscale_(optimizer)  # clip the true gradients, not the scaled ones
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            if on_step is not None:
                on_step(losses, scheduler.get_last_lr())

        for k, v in losses.items():
            totals[k] += float(v.detach())
        n += 1
    return {k: v / max(n, 1) for k, v in totals.items()}


@torch.no_grad()
def predict(model: CornerNet, loader: DataLoader, device: torch.device, amp: bool = True,
            max_batches: int | None = None) -> dict:
    """Predicted and true corners for every frame, with each frame's meta and peak confidence."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    preds, truths, peaks, metas = [], [], [], defaultdict(list)
    for i, (images, corners, meta) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(images.to(device, non_blocking=True))
        preds.append(out["coords"].float().cpu().numpy())
        peaks.append(out["prob"].flatten(2).amax(-1).float().cpu().numpy())
        truths.append(corners.numpy())
        for k, v in meta.items():
            metas[k] += [x.item() if torch.is_tensor(x) else x for x in v]
    return {
        "pred": np.concatenate(preds) if preds else np.zeros((0, 4, 2)),
        "truth": np.concatenate(truths) if truths else np.zeros((0, 4, 2)),
        "peak": np.concatenate(peaks) if peaks else np.zeros((0, 4)),
        "meta": dict(metas),
    }


def evaluate(model: CornerNet, loader: DataLoader, device: torch.device, scale: float, amp: bool = True,
             max_batches: int | None = None) -> dict:
    """Corner error summary over the loader, overall and by condition, in full-resolution pixels."""
    p = predict(model, loader, device, amp, max_batches)
    errors = corner_errors(p["pred"], p["truth"], scale)
    result = {"all": summarize(errors)}
    conditions = np.array(p["meta"].get("condition", []))
    for c in sorted(set(conditions.tolist())):
        result[c] = summarize(errors[conditions == c])
    return result
