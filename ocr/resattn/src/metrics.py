"""Bảng KPI chính (thống nhất toàn nhóm) + đo tham số & độ trễ.

| KPI            | Định nghĩa                                                                         |
|----------------|------------------------------------------------------------------------------------|
| Strict EM (%)  | dự đoán == nhãn, tính cả khoảng trắng                                              |
| No-Space EM (%)| khớp sau khi bỏ mọi khoảng trắng                                                   |
| CER (%)        | Σ edit(dự đoán, nhãn) / Σ len(nhãn) — trên chuỗi đầy đủ (có khoảng trắng)          |
| 1-NED (%)      | 1 − trung bình[ edit / max(len(dự đoán), len(nhãn)) ] (ICDAR 2019)                 |
| 2-Line EM (%)  | Strict EM chỉ trên biển 2 dòng (theo tỉ lệ khung w/h < 2.2, giống hệt Mô hình 1)   |
| Params (M)     | số tham số mô hình                                                                 |
| Latency (ms)   | forward + giải mã greedy CTC, batch = 1, sau warmup                                |
"""
import time

import numpy as np
import torch


def edit_distance(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_ops(gt, pred):
    """Căn chỉnh Levenshtein nhãn ↔ dự đoán → list (loại, vị trí trong nhãn, ký tự nhãn, ký tự dự đoán).
    loại: 'sub' (đọc nhầm), 'del' (bỏ sót ký tự của nhãn), 'ins' (thêm ký tự thừa). Dùng cho phân tích lỗi."""
    n, m = len(gt), len(pred)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]))
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]):
            if gt[i - 1] != pred[j - 1]:
                ops.append(("sub", i - 1, gt[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, gt[i - 1], ""))
            i -= 1
        else:
            ops.append(("ins", i, "", pred[j - 1]))
            j -= 1
    return ops[::-1]


def compute_kpis(preds, gts, lines=None):
    """preds, gts: list[str]; lines: list[int] (1/2). Trả về dict, đơn vị %."""
    n = len(gts)
    assert n == len(preds) and n > 0
    strict = np.array([p == g for p, g in zip(preds, gts)])
    nospace = np.array([p.replace(" ", "") == g.replace(" ", "") for p, g in zip(preds, gts)])
    eds = np.array([edit_distance(p, g) for p, g in zip(preds, gts)])
    ned = np.array([e / max(len(p), len(g), 1) for e, p, g in zip(eds, preds, gts)])
    out = dict(n=n,
               strict_em=100 * strict.mean(),
               nospace_em=100 * nospace.mean(),
               cer=100 * eds.sum() / max(1, sum(len(g) for g in gts)),
               one_minus_ned=100 * (1 - ned.mean()))
    if lines is not None:
        lines = np.asarray(lines)
        for k in (1, 2):
            m = lines == k
            out[f"n_{k}line"] = int(m.sum())
            out[f"{'one' if k == 1 else 'two'}_line_em"] = 100 * strict[m].mean() if m.any() else float("nan")
    return out


@torch.no_grad()
def predict(model, loader, charset, device, amp=True):
    """Trả về (preds, idx) theo thứ tự của loader."""
    model.eval()
    preds, idxs = [], []
    for x, _, _, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        preds += charset.decode_logits(logits)
        idxs += idx.tolist()
    return preds, idxs


def evaluate(model, loader, charset, device, amp=True):
    ds = loader.dataset
    preds, idxs = predict(model, loader, charset, device, amp)
    gts = [ds.labels[i] for i in idxs]
    lines = [ds.lines[i] for i in idxs]                  # theo tỉ lệ khung, giống Mô hình 1 → 2-Line EM
    lines_hand = [ds.lines_hand[i] for i in idxs]        # gán tay → chỉ cho phân tích lỗi
    return compute_kpis(preds, gts, lines), dict(idx=idxs, pred=preds, gt=gts, lines=lines, lines_hand=lines_hand)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def benchmark_latency(model, charset, input_shape, device, warmup=50, iters=300):
    """ms/ảnh cho batch = 1: forward + giải mã greedy CTC (đồng bộ GPU mỗi lần)."""
    model.eval()
    x = torch.randn(1, *input_shape, device=device)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    for _ in range(warmup):
        charset.decode_logits(model(x))
    sync()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        charset.decode_logits(model(x))
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))
