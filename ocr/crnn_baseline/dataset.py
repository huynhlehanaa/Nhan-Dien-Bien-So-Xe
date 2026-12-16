"""Dataset, tiền xử lý biển 1/2 dòng, augmentation và CTC codec cho OCR."""
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import unicodedata

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import (
    BLANK_IDX,
    CHARSET,
    IMG_H,
    IMG_W,
    TWO_LINE_ASPECT_TH,
    TWO_LINE_OVERLAP,
)


class CTCLabelConverter:
    """Chuyển đổi chuỗi nhãn <-> tensor index cho CTC Loss (blank = 0)."""

    def __init__(self, charset: str = CHARSET, blank_idx: int = BLANK_IDX):
        self.charset = charset
        self.blank_idx = blank_idx
        self.char_to_idx: Dict[str, int] = {}
        self.idx_to_char: Dict[int, str] = {blank_idx: ""}
        idx = 0
        for ch in charset:
            while idx == blank_idx:
                idx += 1
            self.char_to_idx[ch] = idx
            self.idx_to_char[idx] = ch
            idx += 1
        self.num_classes = len(self.char_to_idx) + 1

    def encode(self, texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mã hóa batch nhãn thành tensor 1D nối tiếp và độ dài từng nhãn."""
        encoded: List[int] = []
        lengths: List[int] = []
        for text in texts:
            norm = " ".join(unicodedata.normalize("NFC", text).split())
            seq = [self.char_to_idx[c] for c in norm if c in self.char_to_idx]
            encoded.extend(seq)
            lengths.append(len(seq))
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)

    def decode_greedy(self, indices: np.ndarray | torch.Tensor) -> List[str]:
        """Giải mã greedy CTC (gộp ký tự lặp liên tiếp và bỏ blank_idx)."""
        if isinstance(indices, torch.Tensor):
            indices = indices.detach().cpu().numpy()
        results: List[str] = []
        for row in indices:
            chars: List[str] = []
            prev = self.blank_idx
            for idx in row.tolist():
                if idx != self.blank_idx and idx != prev:
                    chars.append(self.idx_to_char.get(idx, ""))
                prev = idx
            results.append("".join(chars))
        return results


def merge_two_line_plate(
    img_rgb: np.ndarray,
    aspect_th: float = TWO_LINE_ASPECT_TH,
    overlap: float = TWO_LINE_OVERLAP,
) -> np.ndarray:
    """Nếu biển 2 dòng (w/h < aspect_th), cắt nửa trên/dưới có overlap nhẹ rồi ghép ngang."""
    h, w = img_rgb.shape[:2]
    if h == 0 or w == 0 or (w / h) >= aspect_th:
        return img_rgb

    top_end = max(2, min(h, int(round((0.5 + overlap) * h))))
    bot_start = max(0, min(h - 2, int(round((0.5 - overlap) * h))))
    top = img_rgb[:top_end, :]
    bot = img_rgb[bot_start:, :]

    target_h = max(top.shape[0], bot.shape[0], 16)
    top_w = max(4, int(round(top.shape[1] * target_h / top.shape[0])))
    bot_w = max(4, int(round(bot.shape[1] * target_h / bot.shape[0])))
    top_r = cv2.resize(top, (top_w, target_h), interpolation=cv2.INTER_CUBIC)
    bot_r = cv2.resize(bot, (bot_w, target_h), interpolation=cv2.INTER_CUBIC)
    return np.concatenate([top_r, bot_r], axis=1)


def augment_plate(img_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentation đồng nhất cho OCR trên ảnh crop gốc trước khi tách ghép dòng."""
    out = img_rgb.copy()
    h, w = out.shape[:2]

    # 1. Xoay nhẹ ±4 độ (xử lý biển chụp nghiêng như type2, type6)
    if rng.random() < 0.55 and h >= 8 and w >= 8:
        angle = float(rng.uniform(-4.0, 4.0))
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Giả lập ảnh chụp xa / độ phân giải thấp (downscale-upscale hoặc Gaussian blur)
    if rng.random() < 0.45 and min(h, w) >= 16:
        scale = float(rng.uniform(0.45, 0.85))
        dw, dh = max(8, int(round(w * scale))), max(6, int(round(h * scale)))
        down = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))

    # 3. Nén JPEG nhẹ
    if rng.random() < 0.25:
        q = int(rng.integers(40, 85))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    # 4. Độ sáng, tương phản và nhiễu Gaussian
    if rng.random() < 0.65:
        alpha = float(rng.uniform(0.80, 1.25))
        beta = float(rng.uniform(-22.0, 22.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 7.0)), size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


def preprocess_plate(
    img_rgb: np.ndarray,
    img_h: int = IMG_H,
    img_w: int = IMG_W,
    aspect_th: float = TWO_LINE_ASPECT_TH,
    overlap: float = TWO_LINE_OVERLAP,
) -> torch.Tensor:
    """Tách ghép 2 dòng -> resize về (img_h, img_w) -> tensor (3, H, W) chuẩn hóa [-1, 1]."""
    merged = merge_two_line_plate(img_rgb, aspect_th=aspect_th, overlap=overlap)
    interp = cv2.INTER_CUBIC if merged.shape[1] < img_w else cv2.INTER_AREA
    resized = cv2.resize(merged, (img_w, img_h), interpolation=interp)
    arr = resized.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1))).contiguous()


def load_split_dataframe(data_dir: str | Path, split: str) -> pd.DataFrame:
    """Đọc labels/<split>.txt và ghép metadata chất lượng ảnh nếu có."""
    root = Path(data_dir)
    label_file = root / "labels" / f"{split}.txt"
    rows = []
    with open(label_file, encoding="utf-8-sig") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            rel_path, lab = line.split("\t")
            norm = " ".join(unicodedata.normalize("NFC", lab).split())
            stem = Path(rel_path).stem
            rows.append((rel_path, norm, stem, stem.split("_")[0], ln))

    df = pd.DataFrame(rows, columns=["path", "label", "id", "type", "line"])
    meta_path = root / "reports" / "metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        meta = meta[meta["new_path"].notna()][["new_path", "w", "h", "px2_per_char"]].copy()
        df = df.merge(meta, left_on="path", right_on="new_path", how="left").drop(columns=["new_path"])
    else:
        df["w"] = np.nan
        df["h"] = np.nan
        df["px2_per_char"] = np.nan

    df["aspect"] = df["w"] / df["h"]
    df["lines"] = np.where(df["aspect"] < TWO_LINE_ASPECT_TH, 2, 1)
    return df


def build_rare_char_sampler(
    df: pd.DataFrame,
    max_weight: float = 4.0,
    seed: int = 42,
) -> WeightedRandomSampler:
    """Tạo sampler tăng nhẹ tần suất lấy mẫu các ảnh chứa ký tự hiếm."""
    char_counts = Counter("".join(df["label"]).replace(" ", ""))
    median_cnt = float(np.median(list(char_counts.values())))
    weights = []
    for lab in df["label"]:
        chars = [c for c in lab if c != " "]
        rarest = min(char_counts.get(c, 1) for c in chars) if chars else median_cnt
        w = min(max_weight, max(1.0, (median_cnt / max(1, rarest)) ** 0.35))
        weights.append(w)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights=torch.DoubleTensor(weights), num_samples=len(df), replacement=True, generator=generator)


class OCRPlateDataset(Dataset):
    """Dataset OCR đọc ảnh từ đĩa và tiền xử lý nhất quán 1/2 dòng."""

    def __init__(
        self,
        data_dir: str | Path,
        split: str,
        img_h: int = IMG_H,
        img_w: int = IMG_W,
        aspect_th: float = TWO_LINE_ASPECT_TH,
        overlap: float = TWO_LINE_OVERLAP,
        is_train: bool = False,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.df = load_split_dataframe(self.data_dir, split)
        self.img_h = img_h
        self.img_w = img_w
        self.aspect_th = aspect_th
        self.overlap = overlap
        self.is_train = is_train
        self.seed = seed
        self._rng = None

    def _get_rng(self) -> np.random.Generator:
        if self._rng is None:
            worker_info = torch.utils.data.get_worker_info()
            wid = worker_info.id if worker_info is not None else 0
            self._rng = np.random.default_rng(self.seed + wid * 1009)
        return self._rng

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        row = self.df.iloc[idx]
        img_path = self.data_dir / row["path"]
        raw = cv2.imdecode(np.fromfile(str(img_path), np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
        img_rgb = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if self.is_train:
            img_rgb = augment_plate(img_rgb, self._get_rng())
        tensor = preprocess_plate(
            img_rgb,
            img_h=self.img_h,
            img_w=self.img_w,
            aspect_th=self.aspect_th,
            overlap=self.overlap,
        )
        return tensor, row["label"], idx


def ocr_collate_fn(batch: Sequence[Tuple[torch.Tensor, str, int]]) -> Tuple[torch.Tensor, List[str], List[int]]:
    """Gom batch ảnh, nhãn text và index trong DataFrame."""
    imgs, labels, indices = zip(*batch)
    return torch.stack(imgs, dim=0), list(labels), list(indices)
