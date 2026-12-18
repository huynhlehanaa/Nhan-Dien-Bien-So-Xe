"""Vòng huấn luyện Mô hình 2 (CTC): AdamW + warmup/cosine, AMP, EMA (tuỳ chọn, mặc định tắt), chọn best.pt theo val_sub.

train_sub: huấn luyện · val_sub: chọn best.pt · test (= val gốc, đóng băng): chỉ chấm bằng evaluate_checkpoint() 1 lần cuối."""
import copy
import csv
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .charset import Charset
from .dataset import PlateOCRDataset, ctc_collate, worker_init_fn
from .preprocess import rare_char_sampler
from .metrics import benchmark_latency, count_params, evaluate
from .models import build_model
from .utils import save_json, seed_everything, split_sha256, verify_split


class ModelEMA:
    """Trung bình động trọng số (dùng để đánh giá & lưu best.pt)."""

    def __init__(self, model, decay=0.999, tau=2000):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.tau = tau          # số bước khởi động: decay thực = decay × (1 − e^(−bước/tau))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = self.decay * (1 - math.exp(-step / self.tau))  # khởi động: decay nhỏ lúc đầu
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def _loader_kw(nw):
    return dict(num_workers=nw, collate_fn=ctc_collate, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)


def build_loaders(cfg, ds_dir, charset, workers=None, seed=42):
    tr = cfg["training"]
    nw = tr["workers"] if workers is None else workers
    train_ds = PlateOCRDataset(ds_dir, "train_sub", cfg, charset, train=True)
    val_ds = PlateOCRDataset(ds_dir, "val_sub", cfg, charset, train=False)
    kw = _loader_kw(nw)
    if tr.get("rare_sampler", False):   # bộ lấy mẫu ký tự hiếm của Mô hình 1 (có hoàn lại, số mẫu/epoch = |train_sub|)
        order = dict(sampler=rare_char_sampler(train_ds.labels, tr["rare_sampler_max_weight"], seed))
    else:
        order = dict(shuffle=True)
    train_dl = DataLoader(train_ds, batch_size=tr["batch_size"], drop_last=True,
                          worker_init_fn=worker_init_fn, **order, **kw)
    val_dl = DataLoader(val_ds, batch_size=256, shuffle=False, **kw)
    return train_dl, val_dl


def _lr_at(step, total, warmup, base, min_ratio):
    if step < warmup:
        return base * (step + 1) / warmup
    p = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p)))


def _better(a, b, key):
    """a tốt hơn b? theo key (cao hơn), hoà → CER thấp hơn."""
    if b is None:
        return True
    return (a[key], -a["cer"]) > (b[key], -b["cer"])


def train_one(cfg, seed, ds_dir, out_dir, device=None, epochs=None, workers=None, log=print,
              epoch_callback=None, save_checkpoints=True, log_every=5):
    """Huấn luyện 1 mô hình với 1 seed. Ghi vào out_dir: results.csv, summary.json (+ best.pt nếu save_checkpoints;
    chỉ lưu best.pt - checkpoint duy nhất được dùng, giữ output Kaggle nhỏ để tải về được).
    epoch_callback(epoch, kpi_val_sub, best) được gọi sau mỗi epoch - HPO dùng để báo điểm & cắt sớm (raise để dừng)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    verify_split(ds_dir)
    sha = split_sha256(ds_dir)
    seed_everything(seed)
    tr, inp = cfg["training"], cfg["input"]
    epochs = epochs or tr["epochs"]
    charset = Charset(cfg["data"]["charset"])
    train_dl, val_dl = build_loaders(cfg, ds_dir, charset, workers, seed)

    model = build_model(cfg["model"], charset.num_classes, inp).to(device)
    steps_per_epoch, total = len(train_dl), epochs * len(train_dl)
    # Khởi động EMA tỉ lệ theo tổng số bước (5%): decay đạt giá trị cấu hình sau ~15% quá trình huấn luyện.
    ema = (ModelEMA(model, tr["ema_decay"], tau=max(50.0, tr.get("ema_warmup_ratio", 0.05) * total))
           if tr.get("ema", True) else None)
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    use_amp = tr.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ctc = nn.CTCLoss(blank=charset.blank, zero_infinity=True)
    warmup = int(tr["warmup_epochs"] * steps_per_epoch)
    params_m = count_params(model)
    log(f"[{cfg['experiment']['name']} | seed {seed}] {params_m:.3f}M tham số | {len(train_dl.dataset)} train_sub / "
        f"{len(val_dl.dataset)} val_sub | {epochs} epoch × {steps_per_epoch} bước | {device}")

    csv_path = out_dir / "results.csv"
    fields = ["epoch", "lr", "train_loss", "strict_em", "nospace_em", "cer", "one_minus_ned", "two_line_em",
              "one_line_em", "epoch_time_s"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(fields)

    best, step = None, 0
    for ep in range(1, epochs + 1):
        model.train()
        t0, run_loss, nb = time.time(), 0.0, 0
        for x, tgt, tlen, _ in train_dl:
            lr = _lr_at(step, total, warmup, tr["lr"], tr["lr_min_ratio"])
            for g in opt.param_groups:
                g["lr"] = lr
            x, tgt, tlen = x.to(device, non_blocking=True), tgt.to(device), tlen.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
            logp = logits.float().log_softmax(-1)                 # CTC tính ở FP32 cho ổn định
            ilen = torch.full((x.shape[0],), logp.shape[0], dtype=torch.long, device=device)
            loss = ctc(logp, tgt, ilen, tlen)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip_norm"])
            scaler.step(opt)
            scaler.update()
            step += 1
            if ema:
                ema.update(model, step)
            run_loss += loss.item()
            nb += 1
        eval_model = ema.ema if ema else model
        kpi, _ = evaluate(eval_model, val_dl, charset, device, use_amp)
        row = dict(epoch=ep, lr=lr, train_loss=run_loss / max(1, nb), epoch_time_s=time.time() - t0,
                   **{k: kpi[k] for k in fields if k in kpi})
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([f"{row[k]:.6g}" if isinstance(row[k], float) else row[k] for k in fields])
        if _better(kpi, best, tr["select_metric"]):
            best = dict(kpi, epoch=ep)
            if save_checkpoints:
                state = dict(model=eval_model.state_dict(), cfg=cfg, seed=seed, epoch=ep, kpi=kpi, charset=charset.chars)
                torch.save(state, out_dir / "best.pt")
        if epoch_callback is not None:
            epoch_callback(ep, kpi, best)
        if log_every and (ep == 1 or ep % log_every == 0 or ep == epochs):
            log(f"  ep {ep:3d}/{epochs} loss {row['train_loss']:.4f} | Strict EM {kpi['strict_em']:.2f}% "
                f"CER {kpi['cer']:.2f}% | best {best['strict_em']:.2f}% @ep{best['epoch']} | {row['epoch_time_s']:.1f}s")

    summary = dict(experiment=cfg["experiment"]["name"], seed=seed, params_m=params_m, epochs=epochs,
                   best_epoch=best["epoch"], best=best, split_sha256=sha, device=str(device))
    save_json(summary, out_dir / "summary.json")
    return summary


def load_checkpoint(path, device=None):
    """best.pt → (model ở chế độ eval, cfg, charset, state)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device, weights_only=False)
    cfg, charset = state["cfg"], Charset(state["charset"])
    model = build_model(cfg["model"], charset.num_classes, cfg["input"]).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), cfg, charset, state


def evaluate_checkpoint(path, ds_dir, split="test", device=None, workers=2, with_latency=True):
    """Chấm 1 checkpoint trên 1 split → (kpi gồm params_m & latency_ms, bảng dự đoán từng ảnh).
    split='test' là tập đóng băng: chỉ chạy 1 lần cuối, KHÔNG dùng để chọn mô hình hay siêu tham số."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, charset, state = load_checkpoint(path, device)
    ds = PlateOCRDataset(ds_dir, split, cfg, charset, train=False)
    dl = DataLoader(ds, batch_size=256, shuffle=False, **_loader_kw(workers))
    kpi, rows = evaluate(model, dl, charset, device, amp=cfg["training"].get("amp", True))
    kpi["params_m"] = count_params(model)
    if with_latency:
        lat = cfg["evaluation"]["latency"]
        inp = cfg["input"]
        kpi["latency_ms"] = benchmark_latency(model, charset, (inp["channels"], inp["height"], inp["width"]), device,
                                              lat["warmup"], lat["iters"])
    rows["path"] = [ds.paths[i] for i in rows["idx"]]
    return kpi, rows
