"""Đánh giá OCR: 4 nhóm metrics, bảng 6 cột cốt lõi, Error Analysis & xuất file McNemar."""
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

LABEL_KINDS = [
    ("civil", r"\d{2}[A-ZĐ]{1,2}\d? \d{4,5}"),
    ("military", r"[A-Z]{2} \d{4}"),
    ("old_moto", r"\d{2} \d{3}[A-Z]{1,2}\d?"),
]
RARE_CHARS = list("IJRYZUXSQNV")
CONFUSION_FOCUS = list("0DQ8B17L2Z5S6GĐ")


def infer_label_kind(label: str) -> str:
    for name, pat in LABEL_KINDS:
        if re.fullmatch(pat, label):
            return name
    return "other"


def edit_distance_and_ops(gt: str, pred: str) -> Tuple[int, List[Tuple[str, str]]]:
    """Tính khoảng cách Levenshtein và danh sách cặp ký tự thay thế (gt_ch, pred_ch)."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        gi = gt[i - 1]
        row, prev = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if gi == pred[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    subs: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 1:
                    subs.append((gt[i - 1], pred[j - 1]))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            subs.append((gt[i - 1], "<DEL>"))
            i -= 1
        else:
            subs.append(("<INS>", pred[j - 1]))
            j -= 1
    subs.reverse()
    return dp[n][m], subs


def compute_sample_metrics(df_meta: pd.DataFrame, preds: Sequence[str]) -> Tuple[pd.DataFrame, Counter]:
    """Tính metric từng mẫu và thống kê cặp nhầm lẫn ký tự."""
    rows = []
    conf_counter: Counter = Counter()
    for row, pred in zip(df_meta.itertuples(), preds):
        gt = row.label
        ed, ops = edit_distance_and_ops(gt, pred)
        for g_ch, p_ch in ops:
            conf_counter[(g_ch, p_ch)] += 1
        max_len = max(len(gt), len(pred), 1)
        rows.append({
            "path": row.path,
            "type": str(row.type),
            "kind": infer_label_kind(gt),
            "lines": int(row.lines) if not pd.isna(row.lines) else 1,
            "w": float(row.w) if not pd.isna(row.w) else np.nan,
            "h": float(row.h) if not pd.isna(row.h) else np.nan,
            "px2_per_char": float(row.px2_per_char) if not pd.isna(row.px2_per_char) else np.nan,
            "label": gt,
            "pred": pred,
            "strict_match": int(pred == gt),
            "nospace_match": int(pred.replace(" ", "") == gt.replace(" ", "")),
            "edit_dist": int(ed),
            "gt_len": int(len(gt)),
            "ned": float(1.0 - ed / max_len),
        })
    return pd.DataFrame(rows), conf_counter


def _agg_metrics(sub: pd.DataFrame) -> Dict[str, Any]:
    if len(sub) == 0:
        return {"n": 0, "strict_em": np.nan, "nospace_em": np.nan, "cer": np.nan, "char_acc": np.nan, "one_minus_ned": np.nan}
    total_gt = max(1, int(sub["gt_len"].sum()))
    cer = float(sub["edit_dist"].sum()) / total_gt * 100.0
    return {
        "n": int(len(sub)),
        "strict_em": round(float(sub["strict_match"].mean()) * 100.0, 2),
        "nospace_em": round(float(sub["nospace_match"].mean()) * 100.0, 2),
        "cer": round(cer, 2),
        "char_acc": round(100.0 - cer, 2),
        "one_minus_ned": round(float(sub["ned"].mean()) * 100.0, 2),
    }


def _rare_char_recall(pred_df: pd.DataFrame, conf_counter: Counter) -> List[Dict[str, Any]]:
    gt_counts = Counter("".join(pred_df["label"]).replace(" ", ""))
    err_counts: Counter = Counter()
    for (g_ch, p_ch), cnt in conf_counter.items():
        if g_ch not in ("<INS>", " "):
            err_counts[g_ch] += cnt
    out = []
    for ch in RARE_CHARS:
        tot = gt_counts.get(ch, 0)
        if tot == 0:
            continue
        err = min(tot, err_counts.get(ch, 0))
        out.append({"char": ch, "gt_count": int(tot), "errors": int(err), "recall_pct": round((tot - err) / tot * 100.0, 2)})
    return out


def summarize_evaluation(
    pred_df: pd.DataFrame,
    conf_counter: Counter,
    model_name: str,
    params_m: float,
    latency_ms: float | None = None,
    device_name: str = "",
) -> Dict[str, Any]:
    """Tổng hợp đầy đủ 4 nhóm metrics, bảng 6 cột và Error Analysis."""
    primary = _agg_metrics(pred_df)
    unique_plate_em = round(float(pred_df.groupby("label")["strict_match"].mean().mean()) * 100.0, 2)

    by_lines = {
        "1_line": _agg_metrics(pred_df[pred_df["lines"] == 1]),
        "2_line": _agg_metrics(pred_df[pred_df["lines"] == 2]),
    }

    by_res = {}
    if pred_df["h"].notna().any():
        by_res["h_lt_28"] = _agg_metrics(pred_df[pred_df["h"] < 28])
        by_res["h_ge_28"] = _agg_metrics(pred_df[pred_df["h"] >= 28])
    if pred_df["px2_per_char"].notna().any():
        q_labels = ["Q1_smallest", "Q2", "Q3", "Q4_largest"]
        bins = pd.qcut(pred_df["px2_per_char"], q=4, labels=q_labels, duplicates="drop")
        for ql in bins.cat.categories:
            by_res[f"px2_{ql}"] = _agg_metrics(pred_df[bins == ql])

    by_type = {t: _agg_metrics(pred_df[pred_df["type"] == t]) for t in sorted(pred_df["type"].unique())}
    by_kind = {k: _agg_metrics(pred_df[pred_df["kind"] == k]) for k in sorted(pred_df["kind"].unique())}

    top_confusions = [
        {"gt": g, "pred": p, "count": int(c)}
        for (g, p), c in conf_counter.most_common(20)
        if g != " " and p != " "
    ]

    two_line_em = by_lines["2_line"]["strict_em"]
    core_6_cols = {
        "Model": model_name,
        "Strict EM (%)": primary["strict_em"],
        "No-Space EM (%)": primary["nospace_em"],
        "CER (%)": primary["cer"],
        "1-NED (%)": primary["one_minus_ned"],
        "2-Line EM (%)": two_line_em,
        "Params (M)": params_m,
        "Latency (ms)": latency_ms,
        "Params / Latency": f"{params_m:.2f}M / {latency_ms:.2f}ms" if latency_ms is not None else f"{params_m:.2f}M / N/A",
    }

    return {
        "model_name": model_name,
        "device": device_name,
        "group1_primary": primary,
        "group2_diagnostics": {
            "unique_plate_macro_em": unique_plate_em,
            "by_lines": by_lines,
            "by_resolution": by_res,
            "by_type": by_type,
            "by_kind": by_kind,
            "rare_char_recall": _rare_char_recall(pred_df, conf_counter),
            "top_confusions": top_confusions,
        },
        "group3_efficiency": {
            "params_m": params_m,
            "latency_ms_bs1": latency_ms,
        },
        "group4_e2e_note": "Sẵn sàng ghép sau Stage 1 Detector qua deploy model.",
        "core_6_cols": core_6_cols,
    }


def save_evaluation_outputs(
    out_dir: str | Path,
    prefix: str,
    pred_df: pd.DataFrame,
    conf_counter: Counter,
    summary: Dict[str, Any],
) -> None:
    """Lưu predictions CSV, confusion pairs CSV, core 6-col CSV và summary JSON."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary["core_6_cols"]]).to_csv(out_path / f"{prefix}_core6.csv", index=False, encoding="utf-8-sig")
    conf_rows = [{"gt": g, "pred": p, "count": int(c)} for (g, p), c in conf_counter.most_common()]
    pd.DataFrame(conf_rows).to_csv(out_path / f"{prefix}_confusions.csv", index=False, encoding="utf-8-sig")
    (out_path / f"{prefix}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
