"""
True Multi-GPU DistributedDataParallel (DDP) + Single-GPU Trainer for YOLOv3 Scratch
====================================================================================
Eliminates ALL 3 bottlenecks that caused 330s/epoch on Kaggle GPU T4 x2:
  1. True `DistributedDataParallel` (NCCL ring all-reduce via `torchrun --nproc_per_node=2`)
     instead of slow `nn.DataParallel` (no 246 MB PCIe weight copy every batch!).
  2. `cudnn.deterministic = False` + `cudnn.benchmark = True` (unlocks T4 FP16 TensorCore
     & Winograd conv kernels -> ~2x faster!).
  3. Sparse `last.pt` writes (`save_last_every = 5` instead of writing 740 MB every single epoch)
     + slim inference-only `best.pt` (~246 MB) + RAM-cached images (0 disk I/O during epochs!).

Usage:
  - Kaggle 2xT4 (launched automatically by Notebook 05):
      torchrun --standalone --nproc_per_node=2 -m src.train_ddp \\
        --config configs/yolov3_control_setup.yaml \\
        --data-dir /kaggle/input/.../archive_clean \\
        --output-dir /kaggle/working/yolov3_outputs
  - Single GPU / CPU:
      python -m src.train_ddp --config ... --data-dir ... --output-dir ...
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

try:
    from tqdm import tqdm  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
except ImportError:
    tqdm = None

from .dataset import IMAGE_EXTS, LicensePlateYOLODataset, get_available_ram_gb, yolo_collate_fn
from .loss import YOLOv3Loss
from .metrics import evaluate_model, profile_model
from .model import YOLOv3
from .utils import (
    ModelEMA,
    build_sgd_optimizer,
    compute_split_sha256,
    find_best_resumable_checkpoint,
    save_yolov3_checkpoint,
    seed_everything,
    update_lr_and_momentum,
)


CSV_FIELDS = [
    "epoch", "lr",
    "train/box_loss", "train/obj_loss", "train/cls_loss", "train/total_loss",
    "val/box_loss", "val/obj_loss", "val/cls_loss", "val/total_loss",
    "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)", "fitness",
]


def setup_distributed():
    """Initialize NCCL process group if launched under torchrun; otherwise single-process."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        device = torch.device(f"cuda:{local_rank}")
        return True, rank, local_rank, world_size, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def cleanup_distributed(is_ddp: bool):
    if is_ddp and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def run_training(
    config_path: Path,
    data_dir: Path,
    output_dir: Path,
    epochs_override: Optional[int] = None,
    resume_mode: str = "auto",
    cache_ram_override: Optional[str] = None,
    drive_backup_dir: Optional[Path] = None,
    drive_sync_every: int = 10,
    use_pbar: bool = False,
) -> Path:
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    tr_cfg = cfg["training"]
    aug_cfg = cfg["augmentation"]
    eval_cfg = cfg["evaluation"]
    out_cfg = cfg["outputs"]
    loss_cfg = cfg["loss"]

    seed = int(cfg["experiment"]["seed"])
    # Keep fixed seed for RNG reproducibility, while UNLOCKING fast cuDNN TensorCore/Winograd kernels!
    seed_everything(seed + rank, deterministic=False)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    exp_name = cfg["experiment"]["name"]
    imgsz = int(tr_cfg["imgsz"])
    batch_per_gpu = int(tr_cfg.get("batch_per_gpu", 16))
    total_batch = batch_per_gpu * world_size
    epochs = int(epochs_override) if epochs_override is not None else int(tr_cfg["epochs"])
    val_every = int(tr_cfg.get("val_every_n_epochs", 5))
    close_mosaic = int(tr_cfg["close_mosaic"])
    grad_clip = float(tr_cfg.get("grad_clip_norm", 10.0))
    use_amp = bool(tr_cfg["amp"]) and device.type == "cuda"
    use_ema = bool(tr_cfg.get("ema", True))
    save_last_every = int(out_cfg.get("save_last_every", 5))
    save_period = int(out_cfg.get("save_period", 50))
    class_names = {int(k): v for k, v in cfg["data"]["class_names"].items()}

    checkpoints_dir = Path(output_dir) / "checkpoints" / exp_name
    if is_main:
        checkpoints_dir.mkdir(parents=True, exist_ok=True)
        if drive_backup_dir is not None:
            Path(drive_backup_dir).mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    # Verify split SHA-256
    split_lists = {
        s: sorted(p.name for p in (data_dir / "images" / s).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for s in ("train", "val")
    }
    split_sha256 = compute_split_sha256(split_lists, splits=("train", "val"))

    # Decide RAM caching safely across DDP ranks (~3.1 GB per rank for train + 0.9 GB rank-0 val)
    cache_setting = cache_ram_override if cache_ram_override is not None else str(tr_cfg.get("cache_ram", "auto"))
    if cache_setting.lower() == "auto":
        avail_gb = get_available_ram_gb()
        use_cache_ram = avail_gb >= (4.2 * world_size + 2.5)
    else:
        use_cache_ram = cache_setting.lower() in ("true", "1", "yes")

    # Safe per-rank DataLoader workers (Kaggle 4 vCPU -> 2 workers/rank x 2 ranks = 4 total)
    total_cpus = os.cpu_count() or 2
    if device.type == "cuda":
        workers_per_rank = max(1, min(int(tr_cfg["workers"]), total_cpus) // max(1, world_size))
    else:
        workers_per_rank = 0

    if is_main:
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        print("=== YOLOv3 PURE PYTORCH TRAINER (FAST DDP + CUDNN BENCHMARK + RAM CACHE) ===", flush=True)
        print(f"  Mode         : {'DDP Multi-GPU (' + str(world_size) + 'x ' + gpu_name + ')' if is_ddp else 'Single (' + gpu_name + ')'}", flush=True)
        print(f"  Batch        : {total_batch} ({batch_per_gpu}/GPU) | Workers/rank: {workers_per_rank} | AMP={use_amp} | RAM cache={use_cache_ram}", flush=True)
        print(f"  cuDNN        : benchmark={torch.backends.cudnn.benchmark}, deterministic={torch.backends.cudnn.deterministic}", flush=True)
        print(f"  Schedule     : epochs={epochs} | close_mosaic={close_mosaic} | val_every={val_every} | save_last_every={save_last_every}", flush=True)
        print(f"  Dataset      : {data_dir} | Train={len(split_lists['train'])} | Val={len(split_lists['val'])} | SHA={split_sha256[:12]}", flush=True)

    # 1. Build datasets & loaders (only Rank 0 needs val_dataset & val_loader!)
    t_ds0 = time.perf_counter()
    train_dataset = LicensePlateYOLODataset(
        images_dir=data_dir / "images" / "train",
        labels_dir=data_dir / "labels" / "train",
        imgsz=imgsz,
        augment=True,
        aug_cfg=aug_cfg,
        cache_ram=use_cache_ram,
        verbose=is_main,
    )
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed) if is_ddp else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_per_gpu,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=workers_per_rank,
        pin_memory=(device.type == "cuda"),
        collate_fn=yolo_collate_fn,
        drop_last=is_ddp,
        persistent_workers=(workers_per_rank > 0),
        prefetch_factor=(2 if workers_per_rank > 0 else None),
    )

    val_loader = None
    if is_main:
        val_dataset = LicensePlateYOLODataset(
            images_dir=data_dir / "images" / "val",
            labels_dir=data_dir / "labels" / "val",
            imgsz=imgsz,
            augment=False,
            cache_ram=use_cache_ram,
            verbose=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_per_gpu * 2 if device.type == "cuda" else batch_per_gpu,
            shuffle=False,
            num_workers=min(2, total_cpus) if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
            collate_fn=yolo_collate_fn,
            persistent_workers=(device.type == "cuda"),
        )
        print(f"[OK] Dataset init done in {time.perf_counter() - t_ds0:.1f}s | Train batches/rank={len(train_loader)} | Val batches={len(val_loader)}", flush=True)

    if is_ddp:
        dist.barrier()

    # 2. Build YOLOv3 model, loss, optimizer, EMA
    base_model = YOLOv3(
        nc=int(cfg["model"]["nc"]),
        anchors=cfg["model"]["anchors"],
        strides=cfg["model"]["strides"],
        ref_imgsz=imgsz,
    ).to(device)

    if is_main:
        prof = profile_model(base_model, imgsz=imgsz)
        print(f"[MODEL] YOLOv3 Darknet-53 | Params: {prof['Params']:,} ({prof['Params_M']:.3f}M) | GFLOPs (@{imgsz}): {prof['GFLOPs']:.2f}", flush=True)

    criterion = YOLOv3Loss(
        anchors=base_model.anchors,
        strides=base_model.strides,
        nc=int(cfg["model"]["nc"]),
        ignore_iou_thresh=float(loss_cfg["ignore_iou_thresh"]),
        lambda_coord=float(loss_cfg["lambda_coord"]),
        lambda_obj=float(loss_cfg["lambda_obj"]),
        lambda_noobj=float(loss_cfg["lambda_noobj"]),
        lambda_cls=float(loss_cfg["lambda_cls"]),
        scale_balance=loss_cfg["scale_balance"],
    ).to(device)

    optimizer = build_sgd_optimizer(
        base_model,
        lr0=float(tr_cfg["lr0"]),
        momentum=float(tr_cfg["momentum"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(base_model) if (use_ema and is_main) else None

    # 3. Auto-Resume scan (Rank 0 locates checkpoint, broadcasts path to all ranks)
    resume_path_str = ""
    start_epoch = 0
    best_fitness = -1.0
    history_rows = []
    results_csv_path = checkpoints_dir / "results.csv"

    if is_main:
        print("[CHECKPOINT SCAN] Scanning for resumable last.pt...", flush=True)
        cands = [checkpoints_dir / "last.pt"]
        if drive_backup_dir is not None:
            cands.append(Path(drive_backup_dir) / "last.pt")
        if Path("/kaggle/input").exists():
            for p in Path("/kaggle/input").rglob("last.pt"):
                if "yolov3" in str(p).lower():
                    cands.append(p)
        r_src, r_ep = find_best_resumable_checkpoint(cands)
        if (resume_mode.lower() in ("auto", "true")) and r_src is not None:
            resume_path_str = str(r_src)

    if is_ddp:
        obj_list = [resume_path_str]
        dist.broadcast_object_list(obj_list, src=0)
        resume_path_str = obj_list[0]

    if resume_path_str:
        ckpt = torch.load(resume_path_str, map_location="cpu", weights_only=False)
        base_model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if use_amp and ckpt.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_fitness = float(ckpt.get("best_fitness", -1.0))

        if is_main:
            if ema is not None and ckpt.get("ema_state") is not None:
                ema.ema.load_state_dict(ckpt["ema_state"])
                ema.updates = int(ckpt.get("ema_updates", 0))
            src_dir = Path(resume_path_str).parent
            if (src_dir / "results.csv").exists():
                if (src_dir / "results.csv").resolve() != results_csv_path.resolve():
                    shutil.copy2(src_dir / "results.csv", results_csv_path)
                history_rows = pd.read_csv(results_csv_path).to_dict(orient="records")
                history_rows = [r for r in history_rows if int(r["epoch"]) <= start_epoch]
            if (src_dir / "best.pt").exists() and (src_dir / "best.pt").resolve() != (checkpoints_dir / "best.pt").resolve():
                shutil.copy2(src_dir / "best.pt", checkpoints_dir / "best.pt")
            print(f"[RESUME] Restored from {resume_path_str} -> continuing Epoch {start_epoch + 1}/{epochs} (best_fitness={best_fitness:.4f})", flush=True)
        del ckpt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif is_main:
        print(f"[SCRATCH] Starting fresh training from Epoch 1/{epochs} (pretrained=False).", flush=True)

    # Wrap with true DDP AFTER loading weights
    train_model = DDP(base_model, device_ids=[local_rank], output_device=local_rank, broadcast_buffers=False) if is_ddp else base_model

    def _sync_drive(ep_num: int, force: bool = False):
        if not is_main or drive_backup_dir is None:
            return
        sync_now = force or (ep_num % drive_sync_every == 0) or (ep_num == epochs)
        for fn in ("last.pt", "best.pt", "results.csv"):
            sf = checkpoints_dir / fn
            if sf.exists() and (sync_now or fn == "results.csv"):
                shutil.copy2(sf, Path(drive_backup_dir) / fn)
        if sync_now:
            print(f"  [DRIVE SYNC] Backed up epoch {ep_num}/{epochs} -> {drive_backup_dir}", flush=True)

    # 4. Main Training Loop
    t_train_start = time.perf_counter()
    if is_main:
        print(f"\n=== TRAINING START (Epoch {start_epoch + 1} -> {epochs}) ===", flush=True)

    for epoch in range(start_epoch, epochs):
        ep_num = epoch + 1
        ep_t0 = time.perf_counter()

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        use_mosaic_now = (epochs - epoch) > close_mosaic
        train_dataset.set_mosaic(use_mosaic_now)
        if is_main and ep_num == epochs - close_mosaic + 1:
            print(f"\n[MOSAIC OFF] Disabling Mosaic for final {close_mosaic} epochs (ep {ep_num}..{epochs})!", flush=True)

        train_model.train()
        tr_sums = torch.zeros(4, dtype=torch.float64, device=device)  # [box, obj, cls, total]
        cur_lr = float(tr_cfg["lr0"])
        steps_per_epoch = len(train_loader)

        iterator = tqdm(train_loader, desc=f"Ep {ep_num:03d}/{epochs}", leave=False) if (use_pbar and is_main and tqdm is not None) else train_loader
        for step_idx, (imgs, targets, _) in enumerate(iterator):
            cur_lr = update_lr_and_momentum(
                optimizer=optimizer,
                epoch=epoch,
                step_in_epoch=step_idx,
                steps_per_epoch=steps_per_epoch,
                total_epochs=epochs,
                lr0=float(tr_cfg["lr0"]),
                lrf=float(tr_cfg["lrf"]),
                momentum=float(tr_cfg["momentum"]),
                warmup_epochs=float(tr_cfg["warmup_epochs"]),
                warmup_momentum=float(tr_cfg["warmup_momentum"]),
                warmup_bias_lr=float(tr_cfg["warmup_bias_lr"]),
                cos_lr=bool(tr_cfg["cos_lr"]),
            )

            imgs = imgs.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                raw_preds = train_model(imgs)
                loss, l_items = criterion(raw_preds, targets, imgsz=imgsz)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if is_main and ema is not None:
                ema.update(base_model)

            tr_sums[0] += l_items["box_loss"]
            tr_sums[1] += l_items["obj_loss"]
            tr_sums[2] += l_items["cls_loss"]
            tr_sums[3] += l_items["total_loss"]

        # Average training losses across all DDP ranks
        tr_sums /= float(max(steps_per_epoch, 1))
        if is_ddp:
            dist.all_reduce(tr_sums, op=dist.ReduceOp.AVG)

        # Validation & checkpointing on Rank 0 ONLY
        if is_main:
            tr_box, tr_obj, tr_cls, tr_tot = [float(x) for x in tr_sums.tolist()]
            do_val = (ep_num == 1) or (ep_num % val_every == 0) or (ep_num > epochs - close_mosaic) or (ep_num == epochs)
            eval_net = ema.ema if ema is not None else base_model

            if do_val:
                val_res = evaluate_model(
                    model=eval_net,
                    dataloader=val_loader,
                    device=device,
                    imgsz=imgsz,
                    conf_thres=0.01,
                    iou_thres=float(eval_cfg["iou"]),
                    max_det=int(eval_cfg.get("max_det", 300)),
                    class_names=class_names,
                    criterion=criterion,
                    amp=use_amp,
                    channels_last=False,
                )
                v_p, v_r = val_res["precision"], val_res["recall"]
                v_m50, v_m5095 = val_res["mAP50"], val_res["mAP50_95"]
                v_box = val_res.get("val_box_loss", 0.0)
                v_obj = val_res.get("val_obj_loss", 0.0)
                v_cls = val_res.get("val_cls_loss", 0.0)
                v_tot = val_res.get("val_total_loss", 0.0)
                fitness = 0.1 * v_m50 + 0.9 * v_m5095
            else:
                v_p = v_r = v_m50 = v_m5095 = v_box = v_obj = v_cls = v_tot = fitness = np.nan

            row = {
                "epoch": ep_num,
                "lr": round(cur_lr, 6),
                "train/box_loss": round(tr_box, 5),
                "train/obj_loss": round(tr_obj, 5),
                "train/cls_loss": round(tr_cls, 5),
                "train/total_loss": round(tr_tot, 5),
                "val/box_loss": round(float(v_box), 5) if not np.isnan(v_box) else np.nan,
                "val/obj_loss": round(float(v_obj), 5) if not np.isnan(v_obj) else np.nan,
                "val/cls_loss": round(float(v_cls), 5) if not np.isnan(v_cls) else np.nan,
                "val/total_loss": round(float(v_tot), 5) if not np.isnan(v_tot) else np.nan,
                "metrics/precision(B)": round(float(v_p), 5) if not np.isnan(v_p) else np.nan,
                "metrics/recall(B)": round(float(v_r), 5) if not np.isnan(v_r) else np.nan,
                "metrics/mAP50(B)": round(float(v_m50), 5) if not np.isnan(v_m50) else np.nan,
                "metrics/mAP50-95(B)": round(float(v_m5095), 5) if not np.isnan(v_m5095) else np.nan,
                "fitness": round(float(fitness), 5) if not np.isnan(fitness) else np.nan,
            }
            history_rows.append(row)
            pd.DataFrame(history_rows, columns=CSV_FIELDS).to_csv(results_csv_path, index=False)

            is_best = do_val and (fitness > best_fitness)
            if is_best:
                best_fitness = float(fitness)
                save_yolov3_checkpoint(
                    checkpoints_dir / "best.pt",
                    base_model, ema, None, None, epoch, epochs, best_fitness, cfg, split_sha256,
                    completed=True, weights_only_ckpt=True,
                )

            # Sparse last.pt saves -> eliminates ~740MB/epoch Kaggle disk thrashing!
            if (ep_num % save_last_every == 0) or (ep_num == epochs):
                save_yolov3_checkpoint(
                    checkpoints_dir / "last.pt",
                    base_model, ema, optimizer, scaler, epoch, epochs, best_fitness, cfg, split_sha256,
                    completed=(ep_num == epochs),
                )

            if save_period > 0 and ep_num % save_period == 0:
                save_yolov3_checkpoint(
                    checkpoints_dir / f"epoch{ep_num:03d}.pt",
                    base_model, ema, None, None, epoch, epochs, best_fitness, cfg, split_sha256,
                    completed=False, weights_only_ckpt=True,
                )

            _sync_drive(ep_num)
            if ep_num % 10 == 0:
                gc.collect()

            ep_sec = time.perf_counter() - ep_t0
            if do_val:
                star = " ★ BEST" if is_best else ""
                val_msg = f"Val P={v_p:.4f} R={v_r:.4f} mAP50={v_m50:.4f} mAP50-95={v_m5095:.4f}{star}"
            else:
                val_msg = "Val (skip)"
            print(
                f"Ep {ep_num:03d}/{epochs} ({ep_sec:4.1f}s) | lr={cur_lr:.5f} | "
                f"tr_loss={tr_tot:.3f} (box={tr_box:.3f}, obj={tr_obj:.3f}, cls={tr_cls:.3f}) | {val_msg}",
                flush=True,
            )

        if is_ddp:
            dist.barrier()

    if is_main:
        total_min = (time.perf_counter() - t_train_start) / 60.0
        _sync_drive(epochs, force=True)
        ckpt_info = {
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "experiment_name": exp_name,
            "dataset": "archive_clean (train 3389 / val 1142)",
            "arch": "YOLOv3 (Darknet-53 + FPN 3 scale, Pure PyTorch from scratch)",
            "pretrained": False,
            "epochs": epochs,
            "batch_size": total_batch,
            "world_size": world_size,
            "seed": seed,
            "train_time_minutes": round(total_min, 2),
            "best_fitness": round(best_fitness, 6),
            "split_sha256": split_sha256,
            "best_checkpoint": str(checkpoints_dir / "best.pt"),
        }
        with open(checkpoints_dir / "checkpoint_info.json", "w", encoding="utf-8") as f:
            json.dump(ckpt_info, f, indent=2, ensure_ascii=False)
        print(f"\n[DONE] Finished YOLOv3 training in {total_min:.2f} min! Best fitness = {best_fitness:.4f}", flush=True)

    cleanup_distributed(is_ddp)
    return checkpoints_dir


def main():
    parser = argparse.ArgumentParser(description="YOLOv3 Pure PyTorch Fast DDP Trainer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", type=str, default="auto")
    parser.add_argument("--cache-ram", type=str, default=None)
    parser.add_argument("--drive-backup", type=Path, default=None)
    parser.add_argument("--drive-sync-every", type=int, default=10)
    parser.add_argument("--pbar", action="store_true")
    args = parser.parse_args()

    run_training(
        config_path=args.config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs_override=args.epochs,
        resume_mode=args.resume,
        cache_ram_override=args.cache_ram,
        drive_backup_dir=args.drive_backup,
        drive_sync_every=args.drive_sync_every,
        use_pbar=args.pbar,
    )


if __name__ == "__main__":
    main()
