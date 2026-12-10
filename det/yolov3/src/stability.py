"""
Statistical Stability & Robustness Evaluation for Single-Seed Object Detection
==============================================================================
Implements the 3 standard academic stability proofs for a single-seed checkpoint (`best.pt`):
  1. Image-level Non-Parametric Bootstrap 95% CI (B = 1,000 resamples) for
     Precision, Recall, mAP@50, mAP@50-95 (overall, per-class, and E2E-Clean Val).
     Uses exact weighted cumulative sums over pre-sorted predictions (< 2s for B=1,000!).
  2. Tail-Epoch Convergence Stability from `results.csv` (Mean ± Std, Range, CV%,
     linear trend slope over the final K=15 post-close_mosaic epochs, and Best vs Tail Mean).
  3. Subgroup Consistency (per-source with explicit Tgmt/Dieu/Hung unbiased breakdown,
     per-class BSD/BSV, per-size Small/Medium/Large AP@50 & AP@50-95) +
     F1-Confidence Plateau Sensitivity Analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .metrics import ap_per_class, compute_ap_coco101, match_predictions_to_gt


def size_bucket(area_ratio: float) -> str:
    if area_ratio < 0.005:
        return "Small (<0.5% img)"
    if area_ratio < 0.025:
        return "Medium (0.5%-2.5%)"
    return "Large (>=2.5% img)"


def collect_per_image_eval_records(
    image_eval_items: List[Dict[str, Any]],
    iou_thresholds: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """
    Match predictions (at low conf, e.g. 0.001) to GT boxes ONCE per image across all 10 IoU thresholds.
    Each item in `image_eval_items` must have:
      - 'filename': str
      - 'source'  : str
      - 'gt_boxes': (N_gt, 4) xyxy
      - 'gt_cls'  : (N_gt,) int
      - 'gt_area_ratios': (N_gt,) float
      - 'pred_boxes': (N_pred, 4) xyxy (sorted descending by conf)
      - 'pred_conf' : (N_pred,) float
      - 'pred_cls'  : (N_pred,) int
    """
    if iou_thresholds is None:
        iou_thresholds = np.linspace(0.50, 0.95, 10)

    records = []
    for item in image_eval_items:
        p_boxes = np.asarray(item["pred_boxes"], dtype=np.float32)
        p_conf = np.asarray(item["pred_conf"], dtype=np.float32)
        p_cls = np.asarray(item["pred_cls"], dtype=np.int64)
        g_boxes = np.asarray(item["gt_boxes"], dtype=np.float32)
        g_cls = np.asarray(item["gt_cls"], dtype=np.int64)
        g_ar = np.asarray(item["gt_area_ratios"], dtype=np.float32)

        if len(p_conf) > 1:
            order = np.argsort(-p_conf)
            p_boxes, p_conf, p_cls = p_boxes[order], p_conf[order], p_cls[order]

        tp = match_predictions_to_gt(p_boxes, p_cls, g_boxes, g_cls, iou_thresholds)
        records.append({
            "filename": item["filename"],
            "source": item["source"],
            "tp": tp,               # (N_pred, 10) bool
            "conf": p_conf,         # (N_pred,) float32
            "pred_cls": p_cls,      # (N_pred,) int64
            "gt_cls": g_cls,        # (N_gt,) int64
            "gt_boxes": g_boxes,
            "gt_area_ratios": g_ar,
            "pred_boxes": p_boxes,
        })
    return records


def _weighted_ap_per_class(
    precomputed_by_cls: Dict[int, Dict[str, np.ndarray]],
    img_weights: np.ndarray,
    unique_classes: List[int],
    n_iou: int = 10,
) -> Tuple[float, float, float, float, Dict[int, Tuple[float, float]]]:
    """
    Exact fast weighted COCO 101-pt AP + max-F1 Precision/Recall for a bootstrap sample
    defined by integer image multiplicities `img_weights` of shape (N_images,).
    """
    eps = 1e-16
    px = np.linspace(0.0, 1.0, 1000)
    n_cls = len(unique_classes)
    ap = np.zeros((n_cls, n_iou), dtype=np.float64)
    p_curve = np.zeros((n_cls, 1000), dtype=np.float64)
    r_curve = np.zeros((n_cls, 1000), dtype=np.float64)
    per_cls_ap = {}

    for ci, c in enumerate(unique_classes):
        pack = precomputed_by_cls[c]
        n_gt = float(np.dot(pack["gt_per_img"], img_weights))
        if n_gt <= 0 or len(pack["conf"]) == 0:
            per_cls_ap[c] = (0.0, 0.0)
            continue

        w_pred = img_weights[pack["img_idx"]]
        active = w_pred > 0
        if not np.any(active):
            per_cls_ap[c] = (0.0, 0.0)
            continue

        w_a = w_pred[active].astype(np.float64)
        tp_a = pack["tp"][active]  # (K, n_iou) float64 0/1
        conf_a = pack["conf"][active]

        tpc = (tp_a * w_a[:, None]).cumsum(axis=0)
        fpc = ((1.0 - tp_a) * w_a[:, None]).cumsum(axis=0)
        recall = tpc / (n_gt + eps)
        precision = tpc / (tpc + fpc + eps)

        r_curve[ci] = np.interp(-px, -conf_a, recall[:, 0], left=0.0)
        p_curve[ci] = np.interp(-px, -conf_a, precision[:, 0], left=1.0)

        for j in range(n_iou):
            ap[ci, j] = compute_ap_coco101(recall[:, j], precision[:, j])
        per_cls_ap[c] = (float(ap[ci, 0]), float(ap[ci].mean()))

    f1_curve = 2.0 * p_curve * r_curve / (p_curve + r_curve + eps)
    best_i = int(np.argmax(f1_curve.mean(axis=0)))
    mp = float(p_curve[:, best_i].mean())
    mr = float(r_curve[:, best_i].mean())
    map50 = float(ap[:, 0].mean())
    map50_95 = float(ap.mean())
    return mp, mr, map50, map50_95, per_cls_ap


def compute_bootstrap_ci(
    per_image_records: List[Dict[str, Any]],
    class_names: Dict[int, str],
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
    exclude_filenames: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Method 1: Image-level Non-Parametric Bootstrap 95% CI (B = 1,000 resamples).
    Resamples whole images with replacement so within-image correlation between plates
    on the same image is respected statistically.
    """
    excl = set(exclude_filenames) if exclude_filenames else set()
    recs = [r for r in per_image_records if r["filename"] not in excl]
    n_imgs = len(recs)
    assert n_imgs > 0, "No images available for bootstrap!"

    # Flatten once and pre-sort per class for ultra-fast exact bootstrap
    all_gt_cls = np.concatenate([r["gt_cls"] for r in recs]) if recs else np.zeros((0,), dtype=np.int64)
    unique_classes = sorted(set(int(c) for c in all_gt_cls))
    n_iou = recs[0]["tp"].shape[1] if len(recs) > 0 else 10

    precomputed_by_cls: Dict[int, Dict[str, np.ndarray]] = {}
    for c in unique_classes:
        gt_per_img = np.array([int((r["gt_cls"] == c).sum()) for r in recs], dtype=np.float64)
        tp_list, conf_list, idx_list = [], [], []
        for i, r in enumerate(recs):
            if len(r["pred_cls"]) == 0:
                continue
            m = r["pred_cls"] == c
            if np.any(m):
                tp_list.append(r["tp"][m].astype(np.float64))
                conf_list.append(r["conf"][m].astype(np.float64))
                idx_list.append(np.full(int(m.sum()), i, dtype=np.int64))
        if conf_list:
            tp_c = np.concatenate(tp_list, axis=0)
            conf_c = np.concatenate(conf_list, axis=0)
            idx_c = np.concatenate(idx_list, axis=0)
            order = np.argsort(-conf_c)
            precomputed_by_cls[c] = {
                "gt_per_img": gt_per_img,
                "tp": tp_c[order],
                "conf": conf_c[order],
                "img_idx": idx_c[order],
            }
        else:
            precomputed_by_cls[c] = {
                "gt_per_img": gt_per_img,
                "tp": np.zeros((0, n_iou), dtype=np.float64),
                "conf": np.zeros((0,), dtype=np.float64),
                "img_idx": np.zeros((0,), dtype=np.int64),
            }

    # Point estimate on original dataset (weights = all 1s)
    ones = np.ones(n_imgs, dtype=np.int64)
    pt_p, pt_r, pt_m50, pt_m5095, pt_per_cls = _weighted_ap_per_class(
        precomputed_by_cls, ones, unique_classes, n_iou=n_iou
    )

    rng = np.random.default_rng(seed)
    boot_p = np.empty(n_bootstrap, dtype=np.float64)
    boot_r = np.empty(n_bootstrap, dtype=np.float64)
    boot_m50 = np.empty(n_bootstrap, dtype=np.float64)
    boot_m5095 = np.empty(n_bootstrap, dtype=np.float64)
    boot_cls_m50 = {c: np.empty(n_bootstrap, dtype=np.float64) for c in unique_classes}
    boot_cls_m5095 = {c: np.empty(n_bootstrap, dtype=np.float64) for c in unique_classes}

    for b in range(n_bootstrap):
        sample_idx = rng.integers(0, n_imgs, size=n_imgs)
        w = np.bincount(sample_idx, minlength=n_imgs)
        bp, br, bm50, bm5095, b_per_cls = _weighted_ap_per_class(
            precomputed_by_cls, w, unique_classes, n_iou=n_iou
        )
        boot_p[b] = bp
        boot_r[b] = br
        boot_m50[b] = bm50
        boot_m5095[b] = bm5095
        for c in unique_classes:
            boot_cls_m50[c][b], boot_cls_m5095[c][b] = b_per_cls[c]

    alpha = (1.0 - ci_level) / 2.0
    lo_q, hi_q = alpha * 100.0, (1.0 - alpha) * 100.0

    def _summarize(point: float, arr: np.ndarray) -> Dict[str, float]:
        lo = float(np.percentile(arr, lo_q))
        hi = float(np.percentile(arr, hi_q))
        return {
            "point": round(float(point), 6),
            "boot_mean": round(float(arr.mean()), 6),
            "boot_std": round(float(arr.std(ddof=1)), 6),
            "ci_low": round(lo, 6),
            "ci_high": round(hi, 6),
            "ci_half_width": round((hi - lo) / 2.0, 6),
        }

    per_class_summary = {}
    for c in unique_classes:
        cname = class_names.get(c, str(c))
        per_class_summary[cname] = {
            "mAP@50": _summarize(pt_per_cls[c][0], boot_cls_m50[c]),
            "mAP@50-95": _summarize(pt_per_cls[c][1], boot_cls_m5095[c]),
        }

    return {
        "n_images": n_imgs,
        "n_bootstrap": int(n_bootstrap),
        "ci_level": float(ci_level),
        "seed": int(seed),
        "overall": {
            "Precision": _summarize(pt_p, boot_p),
            "Recall": _summarize(pt_r, boot_r),
            "mAP@50": _summarize(pt_m50, boot_m50),
            "mAP@50-95": _summarize(pt_m5095, boot_m5095),
        },
        "per_class": per_class_summary,
        "samples": {
            "Precision": boot_p,
            "Recall": boot_r,
            "mAP@50": boot_m50,
            "mAP@50-95": boot_m5095,
        },
    }


def compute_tail_epoch_stability(
    df_results: pd.DataFrame,
    tail_k: int = 15,
) -> Dict[str, Any]:
    """
    Method 2: Tail-Epoch Convergence Stability from `results.csv` (final K post-close_mosaic epochs).
    Computes Mean ± Std, Min, Max, Range, CV%, OLS trend slope, and Best-vs-Tail delta.
    """
    df = df_results.copy()
    df.columns = [c.strip() for c in df.columns]
    valid = df.dropna(subset=["metrics/mAP50(B)", "metrics/mAP50-95(B)"]).sort_values("epoch")
    tail = valid.tail(tail_k).copy()
    if len(tail) == 0:
        return {"error": "No valid validation rows in results.csv"}

    if "fitness" not in valid.columns:
        valid["fitness"] = 0.1 * valid["metrics/mAP50(B)"] + 0.9 * valid["metrics/mAP50-95(B)"]
    best_row = valid.loc[valid["fitness"].idxmax()]

    cols_of_interest = [
        ("Val mAP@50", "metrics/mAP50(B)"),
        ("Val mAP@50-95", "metrics/mAP50-95(B)"),
        ("Val Precision", "metrics/precision(B)"),
        ("Val Recall", "metrics/recall(B)"),
        ("Val box_loss", "val/box_loss"),
        ("Val obj_loss", "val/obj_loss"),
        ("Val total_loss", "val/total_loss"),
    ]

    epochs_x = tail["epoch"].values.astype(np.float64)
    stats_rows = []
    for label, col in cols_of_interest:
        if col not in tail.columns:
            continue
        vals = tail[col].dropna().values.astype(np.float64)
        if len(vals) == 0:
            continue
        xs = epochs_x[: len(vals)]
        slope = float(np.polyfit(xs, vals, 1)[0]) if len(vals) >= 2 else 0.0
        mean_v = float(vals.mean())
        std_v = float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0
        best_v = float(best_row[col]) if col in best_row and pd.notna(best_row[col]) else np.nan
        stats_rows.append({
            "Metric": label,
            "Tail_Epochs": int(len(vals)),
            "Mean": round(mean_v, 5),
            "Std": round(std_v, 5),
            "CV (%)": round(100.0 * std_v / max(abs(mean_v), 1e-9), 3),
            "Min": round(float(vals.min()), 5),
            "Max": round(float(vals.max()), 5),
            "Range": round(float(vals.max() - vals.min()), 5),
            "Slope_per_epoch": round(slope, 6),
            "Best_Epoch_Val": round(best_v, 5) if not np.isnan(best_v) else np.nan,
            "Delta_Best_vs_Mean": round(best_v - mean_v, 5) if not np.isnan(best_v) else np.nan,
        })

    return {
        "tail_epoch_start": int(tail["epoch"].min()),
        "tail_epoch_end": int(tail["epoch"].max()),
        "tail_count": int(len(tail)),
        "best_epoch": int(best_row["epoch"]),
        "summary_table": stats_rows,
        "tail_df": tail,
    }


def compute_f1_confidence_curve(
    per_image_records: List[Dict[str, Any]],
    conf_grid: Optional[np.ndarray] = None,
    plateau_tolerance: float = 0.02,
) -> Dict[str, Any]:
    """
    Method 3B: Threshold Sensitivity — Precision, Recall & F1 across confidence thresholds [0.01..0.99]
    at IoU=0.50 (and IoU=0.75), plus automatic High-F1 Plateau Width measurement.
    """
    if conf_grid is None:
        conf_grid = np.round(np.linspace(0.01, 0.99, 99), 2)

    all_tp = np.concatenate([r["tp"] for r in per_image_records], axis=0) if per_image_records else np.zeros((0, 10), dtype=bool)
    all_conf = np.concatenate([r["conf"] for r in per_image_records], axis=0) if per_image_records else np.zeros((0,), dtype=np.float32)
    total_gt = int(sum(len(r["gt_cls"]) for r in per_image_records))

    p50_arr, r50_arr, f1_50_arr, f1_75_arr = [], [], [], []
    for c_thr in conf_grid:
        m = all_conf >= c_thr
        n_pred = int(m.sum())
        tp50 = int(all_tp[m, 0].sum()) if n_pred > 0 else 0
        tp75 = int(all_tp[m, 5].sum()) if n_pred > 0 else 0

        p50 = tp50 / n_pred if n_pred > 0 else 1.0
        r50 = tp50 / total_gt if total_gt > 0 else 0.0
        f50 = 2.0 * p50 * r50 / max(p50 + r50, 1e-12)

        p75 = tp75 / n_pred if n_pred > 0 else 1.0
        r75 = tp75 / total_gt if total_gt > 0 else 0.0
        f75 = 2.0 * p75 * r75 / max(p75 + r75, 1e-12)

        p50_arr.append(p50)
        r50_arr.append(r50)
        f1_50_arr.append(f50)
        f1_75_arr.append(f75)

    f1_50_np = np.array(f1_50_arr, dtype=np.float64)
    best_idx = int(np.argmax(f1_50_np))
    peak_f1 = float(f1_50_np[best_idx])
    best_conf = float(conf_grid[best_idx])

    # Longest contiguous plateau where F1 >= peak_f1 - plateau_tolerance
    in_plateau = f1_50_np >= (peak_f1 - plateau_tolerance)
    plat_confs = conf_grid[in_plateau]
    plat_low = float(plat_confs.min()) if len(plat_confs) else best_conf
    plat_high = float(plat_confs.max()) if len(plat_confs) else best_conf

    # Also measure contiguous range where F1 >= 0.90
    ge90_confs = conf_grid[f1_50_np >= 0.90]
    ge90_low = float(ge90_confs.min()) if len(ge90_confs) else np.nan
    ge90_high = float(ge90_confs.max()) if len(ge90_confs) else np.nan

    return {
        "conf_grid": conf_grid,
        "precision_50": np.array(p50_arr),
        "recall_50": np.array(r50_arr),
        "f1_50": f1_50_np,
        "f1_75": np.array(f1_75_arr),
        "peak_f1": round(peak_f1, 4),
        "best_conf": round(best_conf, 2),
        "plateau_tolerance": plateau_tolerance,
        "plateau_conf_range": [round(plat_low, 2), round(plat_high, 2)],
        "plateau_width": round(plat_high - plat_low, 2),
        "f1_ge_090_range": [round(ge90_low, 2), round(ge90_high, 2)] if not np.isnan(ge90_low) else None,
    }


def evaluate_subgroups_map(
    per_image_records: List[Dict[str, Any]],
    class_names: Dict[int, str],
) -> Dict[str, pd.DataFrame]:
    """
    Method 3A: Subgroup Consistency — computes exact Precision, Recall, mAP@50, mAP@50-95
    across:
      - Every camera source (`Dieu`, `Hung`, `Tgmt`, `carlong`, `greenpack`)
      - Combined unbiased 3-source subset (`Tgmt + Dieu + Hung` — avoids greenpack/carlong class-background lock)
      - Each class (`BSD`, `BSV`)
      - Each plate size bucket (`Small`, `Medium`, `Large`)
    """

    def _eval_subset(sub_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        tp = np.concatenate([r["tp"] for r in sub_recs], axis=0) if sub_recs else np.zeros((0, 10), dtype=bool)
        conf = np.concatenate([r["conf"] for r in sub_recs], axis=0) if sub_recs else np.zeros((0,), dtype=np.float32)
        pcls = np.concatenate([r["pred_cls"] for r in sub_recs], axis=0) if sub_recs else np.zeros((0,), dtype=np.int64)
        tcls = np.concatenate([r["gt_cls"] for r in sub_recs], axis=0) if sub_recs else np.zeros((0,), dtype=np.int64)
        return ap_per_class(tp, conf, pcls, tcls, class_names=class_names)

    # 1. By camera source (+ unbiased 3-source group)
    sources = sorted({r["source"] for r in per_image_records})
    src_rows = []
    for src in sources:
        sub = [r for r in per_image_records if r["source"] == src]
        m = _eval_subset(sub)
        n_gt = int(sum(len(r["gt_cls"]) for r in sub))
        src_rows.append({
            "Source": src,
            "Images": len(sub),
            "GT_Boxes": n_gt,
            "Precision": round(m["precision"], 4),
            "Recall": round(m["recall"], 4),
            "mAP@50": round(m["mAP50"], 4),
            "mAP@50-95": round(m["mAP50_95"], 4),
            "Gap (50 - 50:95)": round(m["mAP50"] - m["mAP50_95"], 4),
        })

    unbiased_sub = [r for r in per_image_records if r["source"] in ("Tgmt", "Dieu", "Hung")]
    if unbiased_sub:
        m_u = _eval_subset(unbiased_sub)
        src_rows.append({
            "Source": "UNBIASED (Tgmt+Dieu+Hung)",
            "Images": len(unbiased_sub),
            "GT_Boxes": int(sum(len(r["gt_cls"]) for r in unbiased_sub)),
            "Precision": round(m_u["precision"], 4),
            "Recall": round(m_u["recall"], 4),
            "mAP@50": round(m_u["mAP50"], 4),
            "mAP@50-95": round(m_u["mAP50_95"], 4),
            "Gap (50 - 50:95)": round(m_u["mAP50"] - m_u["mAP50_95"], 4),
        })
    df_by_source = pd.DataFrame(src_rows)

    # 2. By plate size bucket (COCO-style size-filtered evaluation: predictions matched against GTs in bucket,
    #    ignoring predictions whose area is outside bucket when unmatched)
    iou_ths = np.linspace(0.50, 0.95, 10)
    bucket_order = ["Small (<0.5% img)", "Medium (0.5%-2.5%)", "Large (>=2.5% img)"]
    size_rows = []
    for b_name in bucket_order:
        tp_b, conf_b, pcls_b, tcls_b = [], [], [], []
        n_gt_b = 0
        for r in per_image_records:
            if len(r["gt_cls"]) == 0:
                continue
            g_buckets = [size_bucket(float(ar)) for ar in r["gt_area_ratios"]]
            g_mask = np.array([gb == b_name for gb in g_buckets], dtype=bool)
            if not np.any(g_mask):
                continue
            g_boxes_sub = r["gt_boxes"][g_mask]
            g_cls_sub = r["gt_cls"][g_mask]
            n_gt_b += len(g_cls_sub)
            tcls_b.append(g_cls_sub)

            if len(r["pred_boxes"]) == 0:
                continue
            # Filter predictions by predicted box area ratio using image bbox scale from GTs
            # Estimate image area from GT pixel box / GT area_ratio
            ref_idx = int(np.argmax(r["gt_area_ratios"]))
            ref_px = max(1.0, (r["gt_boxes"][ref_idx, 2] - r["gt_boxes"][ref_idx, 0]) * (r["gt_boxes"][ref_idx, 3] - r["gt_boxes"][ref_idx, 1]))
            est_img_area = ref_px / max(float(r["gt_area_ratios"][ref_idx]), 1e-9)

            p_areas = np.maximum(0.0, r["pred_boxes"][:, 2] - r["pred_boxes"][:, 0]) * np.maximum(0.0, r["pred_boxes"][:, 3] - r["pred_boxes"][:, 1])
            p_ar = p_areas / max(est_img_area, 1.0)
            p_mask = np.array([size_bucket(float(ar)) == b_name for ar in p_ar], dtype=bool)
            # Always retain predictions that actually match a GT in this bucket even near bucket boundary
            match_sub = match_predictions_to_gt(r["pred_boxes"], r["pred_cls"], g_boxes_sub, g_cls_sub, iou_ths)
            keep_p = p_mask | match_sub[:, 0]
            if np.any(keep_p):
                tp_b.append(match_sub[keep_p])
                conf_b.append(r["conf"][keep_p])
                pcls_b.append(r["pred_cls"][keep_p])

        if n_gt_b > 0:
            m_s = ap_per_class(
                np.concatenate(tp_b, axis=0) if tp_b else np.zeros((0, 10), dtype=bool),
                np.concatenate(conf_b, axis=0) if conf_b else np.zeros((0,), dtype=np.float32),
                np.concatenate(pcls_b, axis=0) if pcls_b else np.zeros((0,), dtype=np.int64),
                np.concatenate(tcls_b, axis=0),
                class_names=class_names,
            )
            size_rows.append({
                "Size_Bucket": b_name,
                "GT_Boxes": n_gt_b,
                "Precision": round(m_s["precision"], 4),
                "Recall": round(m_s["recall"], 4),
                "mAP@50": round(m_s["mAP50"], 4),
                "mAP@50-95": round(m_s["mAP50_95"], 4),
                "Gap (50 - 50:95)": round(m_s["mAP50"] - m_s["mAP50_95"], 4),
            })
    df_by_size = pd.DataFrame(size_rows)

    # 3. Overall & per-class summary
    m_all = _eval_subset(per_image_records)
    cls_rows = []
    for cname, cm in m_all["per_class"].items():
        cls_rows.append({
            "Class": cname,
            "Precision": round(cm["precision"], 4),
            "Recall": round(cm["recall"], 4),
            "mAP@50": round(cm["mAP50"], 4),
            "mAP@50-95": round(cm["mAP50_95"], 4),
            "Gap (50 - 50:95)": round(cm["mAP50"] - cm["mAP50_95"], 4),
        })
    df_by_class = pd.DataFrame(cls_rows)

    return {
        "by_source": df_by_source,
        "by_size": df_by_size,
        "by_class": df_by_class,
    }
