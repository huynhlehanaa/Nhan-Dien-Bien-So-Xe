"""
COCO/YOLO-Compatible Evaluation, NMS, Profiling (Params/GFLOPs) & FPS Benchmark
===============================================================================
Supports:
  - `channels_last` (NHWC) inference acceleration on Tesla T4
  - Vectorized 10-threshold IoU matching & exact 101-point COCO AP
  - Simultaneous Full Val (1,142) & E2E-Clean Val (1,063, excluding OCR overlap) evaluation
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from .dataset import letterbox, load_rgb_image

try:
    from torchvision.ops import nms as tv_nms  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
    HAS_TV_NMS = True
except ImportError:
    tv_nms = None
    HAS_TV_NMS = False


def xywh_to_xyxy_torch(boxes: torch.Tensor) -> torch.Tensor:
    out = boxes.clone()
    out[..., 0] = boxes[..., 0] - boxes[..., 2] * 0.5
    out[..., 1] = boxes[..., 1] - boxes[..., 3] * 0.5
    out[..., 2] = boxes[..., 0] + boxes[..., 2] * 0.5
    out[..., 3] = boxes[..., 1] + boxes[..., 3] * 0.5
    return out


def _pure_pytorch_nms(boxes: torch.Tensor, scores: torch.Tensor, iou_thres: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[rest] - inter).clamp(min=1e-9)
        order = rest[iou <= iou_thres]
    return torch.stack(keep)


def non_max_suppression(
    decoded_preds: torch.Tensor,
    conf_thres: float = 0.001,
    iou_thres: float = 0.60,
    max_det: int = 300,
    max_nms: int = 30000,
) -> List[torch.Tensor]:
    bs = decoded_preds.shape[0]
    outputs = [torch.zeros((0, 6), device=decoded_preds.device, dtype=torch.float32) for _ in range(bs)]
    max_wh = 7680.0

    for b_idx in range(bs):
        x = decoded_preds[b_idx].float()
        x = x[x[:, 4] > conf_thres]
        if x.shape[0] == 0:
            continue

        cls_scores = x[:, 5:] * x[:, 4:5]
        boxes_xyxy = xywh_to_xyxy_torch(x[:, :4])

        i_idx, cls_idx = (cls_scores > conf_thres).nonzero(as_tuple=False).T
        if i_idx.numel() == 0:
            continue

        scores = cls_scores[i_idx, cls_idx]
        dets = torch.cat((boxes_xyxy[i_idx], scores[:, None], cls_idx[:, None].float()), dim=1)
        if dets.shape[0] > max_nms:
            dets = dets[dets[:, 4].argsort(descending=True)[:max_nms]]

        boxes_for_nms = dets[:, :4] + dets[:, 5:6] * max_wh
        keep = tv_nms(boxes_for_nms, dets[:, 4], iou_thres) if HAS_TV_NMS else _pure_pytorch_nms(boxes_for_nms, dets[:, 4], iou_thres)
        outputs[b_idx] = dets[keep[:max_det]]

    return outputs


def scale_boxes_to_orig(
    boxes_xyxy: np.ndarray,
    orig_shape: Tuple[int, int],
    ratio: float,
    pad: Tuple[float, float],
) -> np.ndarray:
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    h0, w0 = orig_shape
    dw, dh = pad
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] = (out[:, [0, 2]] - dw) / max(ratio, 1e-9)
    out[:, [1, 3]] = (out[:, [1, 3]] - dh) / max(ratio, 1e-9)
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0.0, float(w0))
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0.0, float(h0))
    return out


def box_iou_np(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_predictions_to_gt(
    pred_boxes: np.ndarray,
    pred_cls: np.ndarray,
    gt_boxes: np.ndarray,
    gt_cls: np.ndarray,
    iou_thresholds: np.ndarray,
) -> np.ndarray:
    n_pred = len(pred_boxes)
    n_thr = len(iou_thresholds)
    correct = np.zeros((n_pred, n_thr), dtype=bool)
    if n_pred == 0 or len(gt_boxes) == 0:
        return correct

    iou_mat = box_iou_np(pred_boxes, gt_boxes)
    iou_cls = np.where(pred_cls[:, None] == gt_cls[None, :], iou_mat, 0.0)

    min_thr = float(iou_thresholds[0])
    cand_p, cand_g = np.where(iou_cls >= min_thr)
    if len(cand_p) == 0:
        return correct

    cand_iou = iou_cls[cand_p, cand_g]
    for t_idx, thr in enumerate(iou_thresholds):
        m = cand_iou >= thr
        if not np.any(m):
            break
        ps, gs, vals = cand_p[m], cand_g[m], cand_iou[m]
        order = np.argsort(-vals)
        matched_p, matched_g = set(), set()
        for idx in order:
            pi, gi = int(ps[idx]), int(gs[idx])
            if pi not in matched_p and gi not in matched_g:
                matched_p.add(pi)
                matched_g.add(gi)
                correct[pi, t_idx] = True
    return correct


def compute_ap_coco101(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0 + 1e-6]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0.0, 1.0, 101)
    ap = float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") else float(np.trapz(np.interp(x, mrec, mpre), x))
    return ap


def ap_per_class(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    class_names: Dict[int, str],
) -> Dict[str, Any]:
    eps = 1e-16
    unique_classes = sorted(set(int(c) for c in target_cls))
    if len(unique_classes) == 0:
        return {
            "precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0,
            "per_class": {}, "ap_per_iou": np.zeros(10),
        }

    if len(conf) > 0:
        order = np.argsort(-conf)
        tp = tp[order]
        conf = conf[order]
        pred_cls = pred_cls[order]

    px = np.linspace(0.0, 1.0, 1000)
    n_cls = len(unique_classes)
    n_iou = tp.shape[1] if tp.ndim == 2 else 10
    ap = np.zeros((n_cls, n_iou), dtype=np.float64)
    p_curve = np.zeros((n_cls, 1000), dtype=np.float64)
    r_curve = np.zeros((n_cls, 1000), dtype=np.float64)

    for ci, c in enumerate(unique_classes):
        n_gt = int((target_cls == c).sum())
        mask = pred_cls == c
        n_p = int(mask.sum())
        if n_p == 0 or n_gt == 0:
            continue

        fpc = (1.0 - tp[mask]).cumsum(axis=0)
        tpc = tp[mask].cumsum(axis=0)
        recall = tpc / (n_gt + eps)
        precision = tpc / (tpc + fpc + eps)

        c_conf = conf[mask]
        r_curve[ci] = np.interp(-px, -c_conf, recall[:, 0], left=0.0)
        p_curve[ci] = np.interp(-px, -c_conf, precision[:, 0], left=1.0)

        for j in range(n_iou):
            ap[ci, j] = compute_ap_coco101(recall[:, j], precision[:, j])

    f1_curve = 2.0 * p_curve * r_curve / (p_curve + r_curve + eps)
    best_i = int(np.argmax(f1_curve.mean(axis=0)))
    p_best = p_curve[:, best_i]
    r_best = r_curve[:, best_i]

    per_class = {}
    for ci, c in enumerate(unique_classes):
        cname = class_names.get(int(c), str(c))
        per_class[cname] = {
            "precision": round(float(p_best[ci]), 6),
            "recall": round(float(r_best[ci]), 6),
            "mAP50": round(float(ap[ci, 0]), 6),
            "mAP50_95": round(float(ap[ci].mean()), 6),
        }

    return {
        "precision": float(p_best.mean()),
        "recall": float(r_best.mean()),
        "mAP50": float(ap[:, 0].mean()),
        "mAP50_95": float(ap.mean()),
        "per_class": per_class,
        "ap_per_iou": ap.mean(axis=0),
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
    imgsz: int = 640,
    conf_thres: float = 0.001,
    iou_thres: float = 0.60,
    max_det: int = 300,
    class_names: Dict[int, str] = None,
    criterion=None,
    amp: bool = False,
    channels_last: bool = False,
    exclude_filenames: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    class_names = class_names or {0: "BSD", 1: "BSV"}
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    was_training = model.training
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    base_model.eval()

    all_tp, all_conf, all_pcls, all_tcls = [], [], [], []
    e2e_tp, e2e_conf, e2e_pcls, e2e_tcls = [], [], [], []
    excl = set(exclude_filenames) if exclude_filenames else set()

    loss_totals = {"box_loss": 0.0, "obj_loss": 0.0, "cls_loss": 0.0, "total_loss": 0.0}
    n_batches = 0
    use_amp = bool(amp) and device.type == "cuda"
    use_cl = bool(channels_last) and device.type == "cuda"

    for imgs, targets, metas in dataloader:
        if use_cl:
            imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            imgs = imgs.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            raw_preds = base_model(imgs)
            if criterion is not None:
                _, l_items = criterion(raw_preds, targets, imgsz=imgsz)
                for k in loss_totals:
                    loss_totals[k] += l_items[k]
                n_batches += 1

        decoded = base_model.decode(raw_preds)
        batch_dets = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres, max_det=max_det)

        for dets_t, meta in zip(batch_dets, metas):
            gt_arr = meta["gt_xyxy_orig"]
            gt_cls = gt_arr[:, 0].astype(np.int64) if len(gt_arr) else np.zeros((0,), dtype=np.int64)
            gt_boxes = gt_arr[:, 1:5].astype(np.float32) if len(gt_arr) else np.zeros((0, 4), dtype=np.float32)
            all_tcls.append(gt_cls)

            dets = dets_t.cpu().numpy()
            if len(dets) == 0:
                correct = np.zeros((0, len(iou_thresholds)), dtype=bool)
                pred_conf = np.zeros((0,), dtype=np.float32)
                pred_cls = np.zeros((0,), dtype=np.int64)
            else:
                pred_boxes = scale_boxes_to_orig(dets[:, :4], meta["orig_shape"], meta["ratio"], meta["pad"])
                pred_conf = dets[:, 4].astype(np.float32)
                pred_cls = dets[:, 5].astype(np.int64)
                correct = match_predictions_to_gt(pred_boxes, pred_cls, gt_boxes, gt_cls, iou_thresholds)

            all_tp.append(correct)
            all_conf.append(pred_conf)
            all_pcls.append(pred_cls)

            if excl and meta["filename"] not in excl:
                e2e_tcls.append(gt_cls)
                e2e_tp.append(correct)
                e2e_conf.append(pred_conf)
                e2e_pcls.append(pred_cls)

    if was_training:
        base_model.train()

    tp_cat = np.concatenate(all_tp, axis=0) if all_tp else np.zeros((0, 10), dtype=bool)
    conf_cat = np.concatenate(all_conf, axis=0) if all_conf else np.zeros((0,), dtype=np.float32)
    pcls_cat = np.concatenate(all_pcls, axis=0) if all_pcls else np.zeros((0,), dtype=np.int64)
    tcls_cat = np.concatenate(all_tcls, axis=0) if all_tcls else np.zeros((0,), dtype=np.int64)

    metrics = ap_per_class(tp_cat, conf_cat, pcls_cat, tcls_cat, class_names=class_names)
    if criterion is not None and n_batches > 0:
        for k in loss_totals:
            metrics[f"val_{k}"] = loss_totals[k] / n_batches
    metrics["num_gt"] = int(len(tcls_cat))
    metrics["num_preds"] = int(len(pcls_cat))

    # Optional E2E-Clean subset metrics (excluding OCR-overlap images from e2e_eval_exclude.csv)
    if excl and e2e_tcls:
        e2e_m = ap_per_class(
            np.concatenate(e2e_tp, axis=0),
            np.concatenate(e2e_conf, axis=0),
            np.concatenate(e2e_pcls, axis=0),
            np.concatenate(e2e_tcls, axis=0),
            class_names=class_names,
        )
        metrics["e2e_clean_metrics"] = {
            "num_images": len(e2e_tcls),
            "num_gt": int(sum(len(x) for x in e2e_tcls)),
            "Precision": round(e2e_m["precision"], 6),
            "Recall": round(e2e_m["recall"], 6),
            "mAP@50": round(e2e_m["mAP50"], 6),
            "mAP@50-95": round(e2e_m["mAP50_95"], 6),
            "per_class": e2e_m["per_class"],
        }

    return metrics


def profile_model(model: nn.Module, imgsz: int = 640) -> Dict[str, Any]:
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    params_total = int(sum(p.numel() for p in base_model.parameters()))
    params_m = params_total / 1e6
    model_cpu = copy.deepcopy(base_model).cpu().float().eval()
    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    gflops = 0.0

    try:
        from thop import profile as thop_profile  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
        macs, _ = thop_profile(model_cpu, inputs=(dummy,), verbose=False)
        gflops = float(macs * 2.0 / 1e9)
    except Exception:
        total_macs = [0.0]

        def _conv_hook(mod: nn.Conv2d, inp, out):
            out_h, out_w = out.shape[2], out.shape[3]
            k_h, k_w = mod.kernel_size
            c_in = mod.in_channels // mod.groups
            total_macs[0] += float(out_h * out_w * mod.out_channels * c_in * k_h * k_w)

        hooks = [m.register_forward_hook(_conv_hook) for m in model_cpu.modules() if isinstance(m, nn.Conv2d)]
        with torch.no_grad():
            _ = model_cpu(dummy)
        for h in hooks:
            h.remove()
        gflops = float(total_macs[0] * 2.0 / 1e9)

    del model_cpu
    return {"Params": params_total, "Params_M": round(params_m, 4), "GFLOPs": round(gflops, 4)}


@torch.no_grad()
def benchmark_fps(
    model: nn.Module,
    image_paths: Sequence[str | Path],
    device: torch.device,
    imgsz: int = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.60,
    warmup_iters: int = 30,
    amp: bool = True,
    channels_last: bool = True,
) -> Dict[str, float]:
    base_model = model.module if isinstance(model, nn.DataParallel) else model
    base_model.eval()
    use_cuda = device.type == "cuda"
    use_amp = bool(amp) and use_cuda
    use_cl = bool(channels_last) and use_cuda
    if use_cl:
        base_model = base_model.to(memory_format=torch.channels_last)

    paths = [Path(p) for p in image_paths]
    assert len(paths) > 0, "Empty image list for FPS benchmark."

    def _run_one(p: Path) -> Tuple[float, float, float]:
        t0 = time.perf_counter()
        img_rgb = load_rgb_image(p)
        h0, w0 = img_rgb.shape[:2]
        padded, ratio, pad = letterbox(img_rgb, new_shape=imgsz)
        tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
        if use_cl:
            tensor = tensor.to(device, non_blocking=True, memory_format=torch.channels_last)
        else:
            tensor = tensor.to(device, non_blocking=True)
        if use_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=use_amp):
            raw_preds = base_model(tensor)
            decoded = base_model.decode(raw_preds)
        if use_cuda:
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        dets = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres, max_det=300)[0]
        if len(dets) > 0:
            _ = scale_boxes_to_orig(dets[:, :4].cpu().numpy(), (h0, w0), ratio, pad)
        if use_cuda:
            torch.cuda.synchronize()
        t3 = time.perf_counter()
        return (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, (t3 - t2) * 1000.0

    for i in range(min(warmup_iters, len(paths))):
        _run_one(paths[i % len(paths)])
    if use_cuda:
        torch.cuda.synchronize()

    pre_list, inf_list, post_list = [], [], []
    t_wall0 = time.perf_counter()
    for p in paths:
        pre_ms, inf_ms, post_ms = _run_one(p)
        pre_list.append(pre_ms)
        inf_list.append(inf_ms)
        post_list.append(post_ms)
    if use_cuda:
        torch.cuda.synchronize()
    total_wall_sec = time.perf_counter() - t_wall0

    avg_pre = float(np.mean(pre_list))
    avg_inf = float(np.mean(inf_list))
    avg_post = float(np.mean(post_list))
    avg_total = avg_pre + avg_inf + avg_post

    return {
        "FPS_inference": round(1000.0 / avg_inf if avg_inf > 0 else 0.0, 2),
        "FPS_end_to_end": round(1000.0 / avg_total if avg_total > 0 else 0.0, 2),
        "FPS_wall_clock": round(len(paths) / total_wall_sec if total_wall_sec > 0 else 0.0, 2),
        "Latency_preprocess_ms": round(avg_pre, 3),
        "Latency_inference_ms": round(avg_inf, 3),
        "Latency_postprocess_ms": round(avg_post, 3),
        "Latency_total_ms": round(avg_total, 3),
    }
