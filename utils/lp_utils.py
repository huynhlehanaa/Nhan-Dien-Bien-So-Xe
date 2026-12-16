"""Tiện ích dùng chung cho các notebook phân tích dataset lp_ocr_dataset_vi.

- load_labels(): đọc labels/{train,val}.txt -> DataFrame
- compute_metrics(): tính chỉ số chất lượng ảnh
- show_grid(): vẽ lưới ảnh kèm nhãn
- setup_style(), PALETTE: style biểu đồ thống nhất
"""
import hashlib
import os
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- style
# Palette phân loại theo thứ tự cố định (đã kiểm định cho người mù màu, thứ tự là cơ chế an toàn)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ_CMAP = "Blues"  # tuần tự: 1 hue, nhạt -> đậm
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"   # màu trạng thái (chỉ dùng cho giữ/loại)
SPLIT_COLOR = {"train": PALETTE[0], "val": PALETTE[1]}
TYPE_ORDER = ["car", "mb", "type1", "type2", "type3", "type4", "type5", "type6", "type7"]


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 110,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
        "font.family": "DejaVu Sans",  # có đủ dấu tiếng Việt
        "patch.linewidth": 0,
    })
    pd.set_option("display.max_colwidth", 80)


def bar_labels(ax, bars, fmt="{:,.0f}", horizontal=False):
    """Nhãn giá trị cạnh cột (dùng chọn lọc cho biểu đồ ít cột)."""
    for b in bars:
        if horizontal:
            ax.annotate(fmt.format(b.get_width()), (b.get_width(), b.get_y() + b.get_height() / 2),
                        ha="left", va="center", fontsize=8, color=TEXT2, xytext=(3, 0),
                        textcoords="offset points")
        else:
            ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                        ha="center", va="bottom", fontsize=8, color=TEXT2, xytext=(0, 2),
                        textcoords="offset points")


# ---------------------------------------------------------------- data
def project_root():
    """Thư mục dự án = thư mục cha gần nhất chứa utils/lp_utils.py (chạy được ở mọi độ sâu)."""
    p = Path.cwd().resolve()
    return next(q for q in [p, *p.parents] if (q / "utils" / "lp_utils.py").exists())


def norm_label(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def load_labels(root, splits=("train", "val")):
    """Đọc labels của 1 dataset. Trả về DataFrame: path, split, line, label_raw, label, id, type."""
    rows = []
    for split in splits:
        f = Path(root) / "labels" / f"{split}.txt"
        with open(f, encoding="utf-8-sig") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                path, lab = line.split("\t")
                rows.append((path, split, ln, lab))
    df = pd.DataFrame(rows, columns=["path", "split", "line", "label_raw"])
    df["label"] = df["label_raw"].map(norm_label)
    df["id"] = df["path"].map(lambda p: Path(p).stem)
    df["type"] = df["id"].str.split("_").str[0]
    df["type"] = pd.Categorical(df["type"], TYPE_ORDER, ordered=True)
    return df


def label_shape(s):
    return re.sub(r"[A-ZĐ]", "A", re.sub(r"\d", "9", s))


LABEL_KINDS = [
    ("civil", r"\d{2}[A-ZĐ]{1,2}\d? \d{4,5}"),
    ("military", r"[A-Z]{2} \d{4}"),
    ("old_moto", r"\d{2} \d{3}[A-Z]{1,2}\d?"),
]


def label_kind(s):
    for name, pat in LABEL_KINDS:
        if re.fullmatch(pat, s):
            return name
    return "invalid"


def read_gray(root, path):
    return cv2.imdecode(np.fromfile(str(Path(root) / path), np.uint8), cv2.IMREAD_GRAYSCALE)


def read_rgb(root, path):
    im = cv2.imdecode(np.fromfile(str(Path(root) / path), np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _char_cc_score(g, n_chars):
    """Số thành phần liên thông có hình dạng giống ký tự / số ký tự của nhãn."""
    h, w = g.shape
    lines = 2 if w / h < 2.2 else 1
    H = 64 * lines
    g = cv2.resize(g, (max(8, int(w * H / h)), H), interpolation=cv2.INTER_CUBIC)
    g = cv2.createCLAHE(2.0, (4, 4)).apply(g)
    best = 0
    for flag in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        _, b = cv2.threshold(g, 0, 255, flag + cv2.THRESH_OTSU)
        _, _, st, _ = cv2.connectedComponentsWithStats(b, 8)
        c = sum(1 for x, y, ww, hh, a in st[1:]
                if 0.3 * 64 <= hh <= 0.95 * 64 and 0.08 * hh <= ww <= 0.9 * hh and a >= 0.15 * ww * hh)
        best = max(best, c)
    return best / max(1, n_chars)


def compute_metrics(root, df):
    """Chỉ số chất lượng cho từng ảnh (~30 giây cho lp_ocr_dataset_vi)."""
    out = []
    for path, lab in zip(df["path"], df["label"]):
        fp = Path(root) / path
        data = fp.read_bytes() if fp.exists() else b""
        g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE) if data else None
        if g is None:
            out.append(dict(path=path, ok=False))
            continue
        h, w = g.shape
        n = len(lab.replace(" ", ""))
        gn = cv2.resize(g.astype(np.float32), (max(2, int(round(w * 48 / h))), 48))
        gn = (gn - gn.mean()) / (gn.std() + 1e-6)
        out.append(dict(
            path=path, ok=True, w=w, h=h, aspect=w / h, lines=2 if w / h < 2.2 else 1,
            px2_per_char=w * h / max(1, n),
            brightness=float(g.mean()), contrast=float(g.std()),
            dyn_range=float(np.percentile(g, 98) - np.percentile(g, 2)),
            laplacian=float(cv2.Laplacian(g, cv2.CV_64F).var()),
            edge=float(np.abs(cv2.Sobel(gn, cv2.CV_32F, 1, 0)).mean()),
            char_cc=_char_cc_score(g, n),
            md5=hashlib.md5(data).hexdigest(),
        ))
    m = pd.DataFrame(out)
    # điểm rủi ro: hạng thấp nhất giữa (độ sắc nét) và (cấu trúc ký tự) -> 0 = rủi ro nhất
    r1 = m["edge"].rank(method="first") - 1
    r2 = (m["char_cc"] + 1e-3 * m["edge"]).rank(method="first") - 1
    m["risk_rank"] = np.minimum(r1, r2).astype(int)
    return df.merge(m, on="path", how="left")


# ---------------------------------------------------------------- image grid
def show_grid(root, rows, cols=6, cell=(2.2, 1.9), title=None, caption=None, pixelated=True):
    """rows: iterable các dict/Series có 'path', 'label' (và tùy chọn 'note')."""
    rows = list(rows)
    if not rows:
        print("(không có ảnh)")
        return
    n = len(rows)
    r = (n + cols - 1) // cols
    fig, axes = plt.subplots(r, cols, figsize=(cell[0] * cols, cell[1] * r), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, rows):
        im = read_rgb(root, row["path"])
        if im is None:
            ax.text(0.5, 0.5, "ảnh hỏng", ha="center", color=CRITICAL)
            continue
        ax.imshow(im, interpolation="nearest" if pixelated else "bilinear")
        h, w = im.shape[:2]
        t = f"{Path(row['path']).stem} {w}×{h}\n'{row['label']}'"
        if row.get("note"):
            t += f"\n{row['note']}"
        ax.set_title(t, fontsize=8, color=TEXT, fontweight="normal", loc="left")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", x=0.01, ha="left", color=TEXT)
    if caption:
        fig.text(0.01, -0.01, caption, fontsize=9, color=TEXT2, ha="left", va="top")
    fig.tight_layout()
    plt.show()
