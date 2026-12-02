"""Phase 2: train the runway corner detector.

    python scripts/train_corners.py --data data/v1_train --out runs/corners_r18

On Colab (GPU runtime), after uploading and unzipping the exported training set:

    !git clone <this repo> && cd chakora && pip install -e ".[train]"
    !python scripts/train_corners.py --data /content/v1_train --out /content/drive/MyDrive/runs/corners_r18

Writes to --out:
    config.json      the settings used
    tb/              TensorBoard logs (tensorboard --logdir <out>/tb)
    last.pt          the latest epoch, for --resume after a disconnect
    best.pt          the epoch with the lowest validation median corner error
    history.json     per-epoch training loss and validation metrics

Validation error is in full-resolution (1920x1080) pixels, on frames where the runway is
visible. The test split is not touched here; scripts/eval_corners.py scores it once at the end.

Quick checks on a CPU: --epochs 1 --max-steps 5 --max-val-batches 2 --no-pretrained
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from chakora.detection.augment import AugmentConfig
from chakora.detection.dataset import CornerDataset
from chakora.detection.model import CornerNet
from chakora.detection.train import TrainConfig, build_optimizer, evaluate, lr_factor, train_one_epoch

REPO_ROOT = Path(__file__).resolve().parents[1]


def worker_init(_: int) -> None:
    import cv2

    cv2.setNumThreads(0)  # one OpenCV thread per loader worker, or the workers fight over cores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="exported training set (labels.json + images/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "train_corners.yaml")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--accum-steps", type=int)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--no-pretrained", action="store_true", help="random backbone weights (the ablation)")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--max-steps", type=int, help="optimizer steps per epoch, for quick checks")
    ap.add_argument("--max-val-batches", type=int)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    args = ap.parse_args()

    raw = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    known = {f.name for f in fields(TrainConfig)}
    cfg = TrainConfig(**{k: v for k, v in raw["train"].items() if k in known})
    for name in ("epochs", "batch_size", "accum_steps", "workers", "seed"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    pretrained = raw["model"]["pretrained"] and not args.no_pretrained
    data_cfg = raw.get("data", {})

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = CornerDataset(args.data, "train", None if args.no_augment else AugmentConfig(),
                             conditions=data_cfg.get("conditions"), max_dist_m=data_cfg.get("max_dist_m"),
                             seed=cfg.seed)
    val_ds = CornerDataset(args.data, "val", conditions=data_cfg.get("conditions"))
    loader_kw = {"num_workers": cfg.workers, "pin_memory": device.type == "cuda", "worker_init_fn": worker_init,
                 "persistent_workers": cfg.workers > 0}
    generator = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True,
                              generator=generator, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **loader_kw)

    model = CornerNet(pretrained=pretrained, width=raw["model"]["width"]).to(device)
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = len(train_loader) // cfg.accum_steps
    if args.max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, args.max_steps)
    total = steps_per_epoch * cfg.epochs
    warmup = int(cfg.warmup_epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup, total, cfg.min_lr_frac))
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.amp and device.type == "cuda")

    run_config = {"train": asdict(cfg), "model": {**raw["model"], "pretrained": pretrained}, "data": data_cfg,
                  "augment": None if args.no_augment else asdict(AugmentConfig()), "device": str(device),
                  "n_train": len(train_ds), "n_val": len(val_ds), "scale": train_ds.scale}
    (args.out / "config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    start_epoch, best, stale, history = 0, float("inf"), 0, []
    if args.resume and (args.out / "last.pt").exists():
        ckpt = torch.load(args.out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, best, stale, history = ckpt["epoch"] + 1, ckpt["best"], ckpt["stale"], ckpt["history"]
        print(f"resumed after epoch {ckpt['epoch']}, best val median {best:.3f} px")

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(args.out / "tb"))
    step = {"n": start_epoch * steps_per_epoch}

    def on_step(losses, lrs):
        step["n"] += 1
        if step["n"] % 10 == 0:
            for k, v in losses.items():
                writer.add_scalar(f"train/{k}", float(v.detach()), step["n"])
            writer.add_scalar("lr/head", lrs[1], step["n"])
            writer.add_scalar("lr/backbone", lrs[0], step["n"])

    print(f"{len(train_ds)} train / {len(val_ds)} val frames, {steps_per_epoch} steps per epoch, "
          f"device {device}, pretrained {pretrained}, amp {scaler.is_enabled()}")
    for epoch in range(start_epoch, cfg.epochs):
        train_ds.set_epoch(epoch)
        t0 = time.time()
        train = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, cfg, device,
                                args.max_steps, on_step)
        val = evaluate(model, val_loader, device, train_ds.scale, cfg.amp, args.max_val_batches)
        median = val["all"]["median_px"]
        for k, v in val["all"].items():
            writer.add_scalar(f"val/{k}", v, epoch)
        for cond, summary in val.items():
            if cond != "all":
                writer.add_scalar(f"val_median_by_condition/{cond}", summary["median_px"], epoch)
        history.append({"epoch": epoch, "train": train, "val": val, "seconds": time.time() - t0})
        (args.out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

        improved = median < best
        best, stale = (median, 0) if improved else (best, stale + 1)
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "stale": stale, "history": history,
                "config": run_config}
        torch.save(ckpt, args.out / "last.pt")
        if improved:
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val, "config": run_config},
                       args.out / "best.pt")
        print(f"epoch {epoch:3d}  loss {train['loss']:.4f}  val median {median:.3f} px  "
              f"rms {val['all']['rms_px']:.2f}  pck@2 {val['all']['pck@2px']:.3f}  "
              f"{'*' if improved else ' '}  {time.time() - t0:.0f} s", flush=True)
        if stale >= cfg.patience:
            print(f"stopping: no improvement for {cfg.patience} epochs")
            break
    writer.close()
    print(f"best val median corner error {best:.3f} px (full resolution); checkpoint {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
