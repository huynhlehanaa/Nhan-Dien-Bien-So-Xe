"""Engine huấn luyện, dò siêu tham số, lưu checkpoint và xuất model deploy."""
import argparse
import dataclasses
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import (
    BLANK_IDX,
    CHARSET,
    HP_SEARCH_SPACE,
    TrainConfig,
)
from .dataset import (
    CTCLabelConverter,
    OCRPlateDataset,
    build_rare_char_sampler,
    ocr_collate_fn,
    preprocess_plate,
)
from .metrics import (
    compute_sample_metrics,
    save_evaluation_outputs,
    summarize_evaluation,
)
from .model import CustomCRNN, benchmark_latency, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _make_scheduler(optimizer: torch.optim.Optimizer, epochs: int, warmup_epochs: int) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(1, min(warmup_epochs, epochs // 4))

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup:
            return float(epoch + 1) / float(warmup)
        progress = float(epoch - warmup) / float(max(1, epochs - warmup))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _build_loader(
    cfg: TrainConfig,
    split: str,
    is_train: bool,
    use_sampler: bool = False,
) -> Tuple[OCRPlateDataset, DataLoader]:
    ds = OCRPlateDataset(
        data_dir=cfg.data_dir,
        split=split,
        img_h=cfg.img_h,
        img_w=cfg.img_w,
        aspect_th=cfg.two_line_aspect_th,
        overlap=cfg.two_line_overlap,
        is_train=is_train,
        seed=cfg.seed,
    )
    sampler = build_rare_char_sampler(ds.df, max_weight=cfg.rare_sampler_max_weight, seed=cfg.seed) if (is_train and use_sampler) else None
    pin = torch.cuda.is_available()
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=(is_train and sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        collate_fn=ocr_collate_fn,
        drop_last=False,
    )
    return ds, loader


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    converter: CTCLabelConverter,
    criterion: nn.CTCLoss,
    device: torch.device,
) -> Tuple[float, List[str]]:
    """Chạy inference trên DataLoader, trả về (avg_ctc_loss, list_preds_sorted_by_dataset_idx)."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    preds_by_idx: Dict[int, str] = {}

    for imgs, labels, indices in loader:
        imgs = imgs.to(device, non_blocking=True)
        targets, target_lengths = converter.encode(labels)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        logits = model(imgs)
        log_probs = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)  # (T, B, C)
        input_lengths = torch.full((imgs.size(0),), logits.size(1), dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)

        bs = imgs.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs

        pred_indices = logits.argmax(dim=-1)  # (B, T)
        decoded = converter.decode_greedy(pred_indices)
        for idx, text in zip(indices, decoded):
            preds_by_idx[idx] = text

    ordered_preds = [preds_by_idx[i] for i in range(len(preds_by_idx))]
    return total_loss / max(1, n_samples), ordered_preds


def train_one_run(
    cfg: TrainConfig,
    run_name: str = "full",
    save_checkpoints: bool = True,
    max_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """Huấn luyện 1 cấu hình trên train_sub và đánh giá trên val_sub."""
    cfg = dataclasses.replace(cfg).resolve_paths()
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(cfg.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    deploy_dir = out_dir / "deploy"
    if save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        deploy_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    converter = CTCLabelConverter(CHARSET, BLANK_IDX)
    train_ds, train_loader = _build_loader(cfg, "train_sub", is_train=True, use_sampler=cfg.use_rare_sampler)
    _, train_eval_loader = _build_loader(cfg, "train_sub", is_train=False, use_sampler=False)
    val_ds, val_loader = _build_loader(cfg, "val_sub", is_train=False, use_sampler=False)

    model = CustomCRNN(
        num_classes=converter.num_classes,
        in_channels=cfg.in_channels,
        rnn_hidden=cfg.rnn_hidden,
        rnn_layers=cfg.rnn_layers,
        dropout=cfg.dropout,
    ).to(device)
    _, params_m = count_parameters(model)

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = _make_scheduler(optimizer, cfg.epochs, cfg.warmup_epochs)
    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: List[Dict[str, Any]] = []
    best_em = -1.0
    best_cer = 1e9
    best_epoch = 0

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_n = 0

        for step, (imgs, labels, _) in enumerate(train_loader):
            if max_batches is not None and step >= max_batches:
                break
            imgs = imgs.to(device, non_blocking=True)
            targets, target_lengths = converter.encode(labels)
            targets = targets.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                log_probs = F.log_softmax(logits.float(), dim=-1).permute(1, 0, 2)
                input_lengths = torch.full((imgs.size(0),), logits.size(1), dtype=torch.long, device=device)
                loss = criterion(log_probs, targets, input_lengths, target_lengths)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            bs = imgs.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_n += bs

        scheduler.step()
        train_loss = train_loss_sum / max(1, train_n)

        # Đánh giá trên val_sub (và train_sub mỗi 10 epoch hoặc epoch cuối để theo dõi overfitting)
        if max_batches is not None:
            val_loss, val_preds = train_loss, [""] * len(val_ds)
            val_em, val_nospace, val_cer, val_ned = 0.0, 0.0, 100.0, 0.0
        else:
            val_loss, val_preds = predict_loader(model, val_loader, converter, criterion, device)
            val_pred_df, val_conf = compute_sample_metrics(val_ds.df, val_preds)
            val_sum = summarize_evaluation(val_pred_df, val_conf, cfg.model_name, params_m)
            g1 = val_sum["group1_primary"]
            val_em, val_nospace, val_cer, val_ned = g1["strict_em"], g1["nospace_em"], g1["cer"], g1["one_minus_ned"]

        train_em_val, train_cer_val = np.nan, np.nan
        if max_batches is None and (epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs):
            _, tr_preds = predict_loader(model, train_eval_loader, converter, criterion, device)
            tr_pred_df, tr_conf = compute_sample_metrics(train_ds.df, tr_preds)
            tr_g1 = summarize_evaluation(tr_pred_df, tr_conf, cfg.model_name, params_m)["group1_primary"]
            train_em_val, train_cer_val = tr_g1["strict_em"], tr_g1["cer"]

        epoch_sec = round(time.perf_counter() - t0, 2)
        lr_now = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch,
            "lr": lr_now,
            "train_loss": round(train_loss, 4),
            "train_em": train_em_val,
            "train_cer": train_cer_val,
            "val_loss": round(val_loss, 4),
            "val_em": val_em,
            "val_nospace_em": val_nospace,
            "val_cer": val_cer,
            "val_ned": val_ned,
            "epoch_sec": epoch_sec,
        })

        if save_checkpoints:
            state_payload = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": cfg.to_dict(),
                "val_em": val_em,
                "val_cer": val_cer,
            }
            torch.save(state_payload, ckpt_dir / "last.pt")
            if (val_em > best_em) or (val_em == best_em and val_cer < best_cer):
                best_em = val_em
                best_epoch = epoch
                torch.save(state_payload, ckpt_dir / "best_em.pt")
            if val_cer < best_cer:
                best_cer = val_cer
                torch.save(state_payload, ckpt_dir / "best_cer.pt")
            if cfg.save_every > 0 and epoch % cfg.save_every == 0:
                torch.save(state_payload, ckpt_dir / f"epoch_{epoch:03d}.pt")
        else:
            if (val_em > best_em) or (val_em == best_em and val_cer < best_cer):
                best_em = val_em
                best_cer = min(best_cer, val_cer)
                best_epoch = epoch

        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            print(
                f"[{run_name}] Epoch {epoch:03d}/{cfg.epochs} | "
                f"tr_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
                f"val_EM={val_em:.2f}% val_CER={val_cer:.2f}% | {epoch_sec:.1f}s"
            )

    hist_df = pd.DataFrame(history)
    if save_checkpoints:
        hist_df.to_csv(out_dir / "history.csv", index=False, encoding="utf-8-sig")
        if (ckpt_dir / "best_em.pt").exists() and max_batches is None:
            best_ckpt = torch.load(ckpt_dir / "best_em.pt", map_location=device, weights_only=False)
            model.load_state_dict(best_ckpt["model_state_dict"])
            val_eval = evaluate_model_on_split(model, cfg, "val_sub", device, out_dir=out_dir, prefix="val_sub")
            export_deploy_package(model, cfg, deploy_dir, val_eval["summary"])
        elif max_batches is not None:
            export_deploy_package(model, cfg, deploy_dir, {"note": "smoke_test"})

    return {
        "run_name": run_name,
        "best_epoch": int(best_epoch),
        "best_val_em": float(best_em),
        "best_val_cer": float(best_cer),
        "final_val_em": float(hist_df["val_em"].iloc[-1]),
        "final_val_cer": float(hist_df["val_cer"].iloc[-1]),
        "params_m": params_m,
        "config": cfg.to_dict(),
    }


def export_deploy_package(
    model: CustomCRNN,
    cfg: TrainConfig,
    deploy_dir: Path,
    val_summary: Dict[str, Any],
) -> Path:
    """Đóng gói trọng số nhẹ (không chứa optimizer) + metadata để deploy trực tiếp."""
    deploy_dir.mkdir(parents=True, exist_ok=True)
    deploy_path = deploy_dir / f"{cfg.model_name}_deploy.pt"
    payload = {
        "model_name": cfg.model_name,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_kwargs": {
            "num_classes": len(CHARSET) + 1,
            "in_channels": cfg.in_channels,
            "rnn_hidden": cfg.rnn_hidden,
            "rnn_layers": cfg.rnn_layers,
            "dropout": cfg.dropout,
        },
        "preprocess": {
            "img_h": cfg.img_h,
            "img_w": cfg.img_w,
            "two_line_aspect_th": cfg.two_line_aspect_th,
            "two_line_overlap": cfg.two_line_overlap,
        },
        "charset": CHARSET,
        "blank_idx": BLANK_IDX,
        "val_sub_summary": val_summary,
    }
    torch.save(payload, deploy_path)
    info = {k: v for k, v in payload.items() if k != "model_state_dict"}
    info["deploy_file_mb"] = round(deploy_path.stat().st_size / (1024 * 1024), 2)
    (deploy_dir / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return deploy_path


def load_deploy_model(deploy_path: str | Path, device: torch.device) -> Tuple[CustomCRNN, Dict[str, Any], CTCLabelConverter]:
    """Nạp model deploy để inference hoặc đánh giá trên tập test."""
    payload = torch.load(deploy_path, map_location=device, weights_only=False)
    model = CustomCRNN(**payload["model_kwargs"]).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    converter = CTCLabelConverter(payload["charset"], payload["blank_idx"])
    return model, payload, converter


def evaluate_model_on_split(
    model: CustomCRNN,
    cfg: TrainConfig,
    split: str,
    device: torch.device,
    out_dir: str | Path,
    prefix: str,
) -> Dict[str, Any]:
    """Đánh giá đầy đủ 4 nhóm metrics và lưu kết quả CSV/JSON cho split chỉ định."""
    converter = CTCLabelConverter(CHARSET, BLANK_IDX)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    ds, loader = _build_loader(cfg, split, is_train=False, use_sampler=False)
    loss, preds = predict_loader(model, loader, converter, criterion, device)
    pred_df, conf_counter = compute_sample_metrics(ds.df, preds)
    _, params_m = count_parameters(model)
    latency_ms = benchmark_latency(model, device, img_size=(cfg.in_channels, cfg.img_h, cfg.img_w))
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    summary = summarize_evaluation(pred_df, conf_counter, cfg.model_name, params_m, latency_ms, dev_name)
    summary["ctc_loss"] = round(loss, 4)
    summary["split"] = split
    save_evaluation_outputs(out_dir, prefix, pred_df, conf_counter, summary)
    return {"summary": summary, "pred_df": pred_df}


def run_hp_search(base_cfg: TrainConfig, search_space: Optional[List[Dict[str, Any]]] = None) -> pd.DataFrame:
    """Chạy dò siêu tham số trên train_sub/val_sub và lưu hp_results.csv."""
    base_cfg = dataclasses.replace(base_cfg).resolve_paths()
    space = search_space or HP_SEARCH_SPACE
    results = []
    for item in space:
        run_cfg = dataclasses.replace(
            base_cfg,
            epochs=base_cfg.hp_epochs,
            lr=item["lr"],
            rnn_hidden=item["rnn_hidden"],
            dropout=item["dropout"],
        )
        res = train_one_run(run_cfg, run_name=item["name"], save_checkpoints=False)
        results.append({
            "name": item["name"],
            "lr": item["lr"],
            "rnn_hidden": item["rnn_hidden"],
            "dropout": item["dropout"],
            "hp_epochs": base_cfg.hp_epochs,
            "best_epoch": res["best_epoch"],
            "best_val_em": res["best_val_em"],
            "best_val_cer": res["best_val_cer"],
            "final_val_em": res["final_val_em"],
            "params_m": res["params_m"],
        })
    hp_df = pd.DataFrame(results).sort_values(["best_val_em", "best_val_cer"], ascending=[False, True]).reset_index(drop=True)
    out_dir = Path(base_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hp_df.to_csv(out_dir / "hp_results.csv", index=False, encoding="utf-8-sig")
    best_cfg_dict = hp_df.iloc[0].to_dict()
    (out_dir / "best_hp.json").write_text(json.dumps(best_cfg_dict, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return hp_df


def evaluate_deploy_on_split(deploy_path: str | Path, data_dir: str | Path, split: str, out_dir: str | Path) -> Dict[str, Any]:
    """Nạp file deploy và chấm điểm trên split chỉ định (vd: test)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload, _ = load_deploy_model(deploy_path, device)
    prep = payload["preprocess"]
    mk = payload["model_kwargs"]
    cfg = TrainConfig(
        model_name=payload["model_name"],
        img_h=prep["img_h"],
        img_w=prep["img_w"],
        two_line_aspect_th=prep["two_line_aspect_th"],
        two_line_overlap=prep["two_line_overlap"],
        in_channels=mk["in_channels"],
        rnn_hidden=mk["rnn_hidden"],
        rnn_layers=mk["rnn_layers"],
        dropout=mk["dropout"],
        num_workers=0 if device.type == "cpu" else 4,
        data_dir=str(data_dir),
        output_dir=str(out_dir),
    )
    return evaluate_model_on_split(model, cfg, split, device, out_dir=out_dir, prefix=split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train/Eval Custom CRNN Baseline")
    parser.add_argument("--mode", choices=["smoke", "hp", "train", "eval"], default="smoke")
    parser.add_argument("--split", default="test")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hp-epochs", type=int, default=45)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--rnn-hidden", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.20)
    args = parser.parse_args()

    cfg = TrainConfig(
        epochs=args.epochs,
        hp_epochs=args.hp_epochs,
        lr=args.lr,
        rnn_hidden=args.rnn_hidden,
        dropout=args.dropout,
        num_workers=0 if not torch.cuda.is_available() else 4,
    ).resolve_paths()

    if args.mode == "smoke":
        smoke_cfg = dataclasses.replace(cfg, epochs=1, num_workers=0, output_dir=str(Path(cfg.output_dir) / "_smoke"))
        res = train_one_run(smoke_cfg, run_name="smoke", save_checkpoints=True, max_batches=3)
        print("Smoke test OK:", json.dumps(res, ensure_ascii=False))
    elif args.mode == "hp":
        hp_df = run_hp_search(cfg)
        print(hp_df.to_string(index=False))
    elif args.mode == "train":
        best_hp_path = Path(cfg.output_dir) / "best_hp.json"
        if best_hp_path.exists():
            best = json.loads(best_hp_path.read_text(encoding="utf-8"))
            cfg = dataclasses.replace(
                cfg,
                lr=float(best["lr"]),
                rnn_hidden=int(best["rnn_hidden"]),
                dropout=float(best["dropout"]),
            )
            print("Dùng siêu tham số tối ưu từ best_hp.json:", best["name"])
        res = train_one_run(cfg, run_name="full_120ep", save_checkpoints=True)
        print("Train full xong:", json.dumps(res, ensure_ascii=False, indent=2))
    elif args.mode == "eval":
        deploy_path = Path(cfg.output_dir) / "deploy" / f"{cfg.model_name}_deploy.pt"
        res = evaluate_deploy_on_split(deploy_path, cfg.data_dir, args.split, cfg.output_dir)
        print(json.dumps(res["summary"]["core_6_cols"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
