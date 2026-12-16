"""
Pure PyTorch Dataset with RAM Cache & Polygon/BBox Support for `archive_clean/`
===============================================================================
Upgraded for Kaggle GPU T4 x2 (30 GB RAM, 4 vCPU) & Team `archive_clean/`:
  - Reads BOTH 4-corner polygon labels (`cls x1 y1 x2 y2 x3 y3 x4 y4`) from `archive_clean/`
    AND standard YOLO bbox labels (`cls cx cy w h`) automatically, clamping to [0.0, 1.0].
  - `cache_ram=True`: Pre-loads & resizes all Train images to `max_side=imgsz` in RAM (~3 GB)
    and pre-letterboxes all Val images in RAM (~0.9 GB) using ThreadPoolExecutor -> eliminates
    >13,500 PNG disk reads/decodes per epoch (2x-3x faster on Kaggle/Colab!).
  - Supports `exclude_filenames` (e.g. 79 OCR-overlap images in `e2e_eval_exclude.csv`).
  - Hard-locks `flipud=0.0`, `fliplr=0.0` for license plates.
"""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

try:
    import cv2  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    HAS_CV2 = True
except ImportError:
    cv2 = None
    HAS_CV2 = False


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def get_available_ram_gb() -> float:
    """Estimate available system RAM in GB (Linux /proc/meminfo or fallback)."""
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import psutil  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
        return float(psutil.virtual_memory().available) / (1024.0 ** 3)
    except Exception:
        return 8.0


def load_rgb_image(path: Path) -> np.ndarray:
    """Read image as RGB uint8 numpy array (H, W, 3)."""
    if HAS_CV2:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_yolo_labels(label_path: Path) -> np.ndarray:
    """
    Load YOLO labels from either:
      - 4-corner (or N-vertex) polygon: `cls x1 y1 x2 y2 ... xN yN` (team `archive_clean/`)
      - Standard axis-aligned bbox:     `cls cx cy w h`
    Automatically clamps to [0.0, 1.0] and returns float32 array (N, 5): [cls, cx, cy, w, h].
    """
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = float(int(float(parts[0])))
            coords = [float(v) for v in parts[1:]]
            if len(coords) == 4:
                cx, cy, w, h = coords
                x1 = max(0.0, min(1.0, cx - w * 0.5))
                y1 = max(0.0, min(1.0, cy - h * 0.5))
                x2 = max(0.0, min(1.0, cx + w * 0.5))
                y2 = max(0.0, min(1.0, cy + h * 0.5))
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs = [max(0.0, min(1.0, v)) for v in coords[0::2]]
                ys = [max(0.0, min(1.0, v)) for v in coords[1::2]]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
            else:
                continue
            bw, bh = x2 - x1, y2 - y1
            if bw > 1e-6 and bh > 1e-6:
                rows.append([cls_id, (x1 + x2) * 0.5, (y1 + y2) * 0.5, bw, bh])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """Uniformly downscale image so max(H, W) <= max_side (keeps normalized YOLO coords invariant!)."""
    h0, w0 = img.shape[:2]
    r = max_side / float(max(h0, w0))
    if r >= 1.0:
        return img
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    if HAS_CV2:
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.array(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)


def letterbox(
    img: np.ndarray,
    new_shape: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    h0, w0 = img.shape[:2]
    r = min(new_shape / h0, new_shape / w0)
    new_unpad_w = int(round(w0 * r))
    new_unpad_h = int(round(h0 * r))
    dw = (new_shape - new_unpad_w) / 2.0
    dh = (new_shape - new_unpad_h) / 2.0

    if (w0, h0) != (new_unpad_w, new_unpad_h):
        if HAS_CV2:
            interp = cv2.INTER_LINEAR if r >= 1.0 else cv2.INTER_AREA
            img = cv2.resize(img, (new_unpad_w, new_unpad_h), interpolation=interp)
        else:
            img = np.array(
                Image.fromarray(img).resize((new_unpad_w, new_unpad_h), Image.BILINEAR),
                dtype=np.uint8,
            )

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    if HAS_CV2:
        padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    else:
        padded = np.full((new_unpad_h + top + bottom, new_unpad_w + left + right, 3), color, dtype=np.uint8)
        padded[top : top + new_unpad_h, left : left + new_unpad_w] = img

    if padded.shape[0] != new_shape or padded.shape[1] != new_shape:
        if HAS_CV2:
            padded = cv2.resize(padded, (new_shape, new_shape), interpolation=cv2.INTER_LINEAR)
        else:
            padded = np.array(
                Image.fromarray(padded).resize((new_shape, new_shape), Image.BILINEAR),
                dtype=np.uint8,
            )
    return padded, r, (float(left), float(top))


def xywhn_to_xyxy(labels: np.ndarray, w: float, h: float, padw: float = 0.0, padh: float = 0.0) -> np.ndarray:
    out = labels.copy()
    if len(out) == 0:
        return out
    cx = out[:, 1] * w
    cy = out[:, 2] * h
    bw = out[:, 3] * w
    bh = out[:, 4] * h
    out[:, 1] = cx - bw * 0.5 + padw
    out[:, 2] = cy - bh * 0.5 + padh
    out[:, 3] = cx + bw * 0.5 + padw
    out[:, 4] = cy + bh * 0.5 + padh
    return out


def xyxy_to_xywhn(labels: np.ndarray, w: float, h: float) -> np.ndarray:
    out = labels.copy()
    if len(out) == 0:
        return out
    x1 = np.clip(out[:, 1], 0.0, w)
    y1 = np.clip(out[:, 2], 0.0, h)
    x2 = np.clip(out[:, 3], 0.0, w)
    y2 = np.clip(out[:, 4], 0.0, h)
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    cx = (x1 + x2) * 0.5 / w
    cy = (y1 + y2) * 0.5 / h
    out[:, 1] = np.clip(cx, 0.0, 1.0)
    out[:, 2] = np.clip(cy, 0.0, 1.0)
    out[:, 3] = np.clip(bw, 0.0, 1.0)
    out[:, 4] = np.clip(bh, 0.0, 1.0)
    keep = (out[:, 3] > 1e-4) & (out[:, 4] > 1e-4)
    return out[keep]


def augment_hsv(img_rgb: np.ndarray, hgain: float = 0.015, sgain: float = 0.50, vgain: float = 0.40) -> np.ndarray:
    if not HAS_CV2 or (hgain == 0 and sgain == 0 and vgain == 0):
        return img_rgb
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1.0
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    x = np.arange(0, 256, dtype=np.int16)
    lut_hue = ((x * r[0]) % 180).astype(np.uint8)
    lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
    lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
    hsv_aug = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(hsv_aug, cv2.COLOR_HSV2RGB)


def random_perspective(
    img: np.ndarray,
    targets_xyxy: np.ndarray,
    degrees: float = 8.0,
    translate: float = 0.10,
    scale: float = 0.50,
    shear: float = 3.0,
    perspective: float = 0.0005,
    border: Tuple[int, int] = (0, 0),
) -> Tuple[np.ndarray, np.ndarray]:
    if not HAS_CV2:
        h, w = img.shape[:2]
        out_h = h + border[0] * 2
        out_w = w + border[1] * 2
        if (out_h, out_w) != (h, w):
            img = np.array(Image.fromarray(img).resize((out_w, out_h), Image.BILINEAR), dtype=np.uint8)
        return img, targets_xyxy

    height = img.shape[0] + border[0] * 2
    width = img.shape[1] + border[1] * 2

    C = np.eye(3, dtype=np.float32)
    C[0, 2] = -img.shape[1] / 2.0
    C[1, 2] = -img.shape[0] / 2.0

    P = np.eye(3, dtype=np.float32)
    P[2, 0] = random.uniform(-perspective, perspective)
    P[2, 1] = random.uniform(-perspective, perspective)

    R = np.eye(3, dtype=np.float32)
    a = random.uniform(-degrees, degrees)
    s = random.uniform(1.0 - scale, 1.0 + scale)
    R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

    S = np.eye(3, dtype=np.float32)
    S[0, 1] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)
    S[1, 0] = math.tan(random.uniform(-shear, shear) * math.pi / 180.0)

    T = np.eye(3, dtype=np.float32)
    T[0, 2] = random.uniform(0.5 - translate, 0.5 + translate) * width
    T[1, 2] = random.uniform(0.5 - translate, 0.5 + translate) * height

    M = T @ S @ R @ P @ C
    if (border[0] != 0) or (border[1] != 0) or (M != np.eye(3)).any():
        if perspective != 0.0:
            img = cv2.warpPerspective(img, M, dsize=(width, height), borderValue=(114, 114, 114))
        else:
            img = cv2.warpAffine(img, M[:2], dsize=(width, height), borderValue=(114, 114, 114))

    n = len(targets_xyxy)
    if n == 0:
        return img, targets_xyxy

    xy = np.ones((n * 4, 3), dtype=np.float32)
    xy[:, :2] = targets_xyxy[:, [1, 2, 3, 4, 1, 4, 3, 2]].reshape(n * 4, 2)
    xy = xy @ M.T
    if perspective != 0.0:
        xy = xy[:, :2] / np.clip(xy[:, 2:3], 1e-6, None)
    else:
        xy = xy[:, :2]
    xy = xy.reshape(n, 8)

    x_coords = xy[:, [0, 2, 4, 6]]
    y_coords = xy[:, [1, 3, 5, 7]]
    new_boxes = np.stack([x_coords.min(1), y_coords.min(1), x_coords.max(1), y_coords.max(1)], axis=1)
    new_boxes[:, [0, 2]] = new_boxes[:, [0, 2]].clip(0, width)
    new_boxes[:, [1, 3]] = new_boxes[:, [1, 3]].clip(0, height)

    orig_w = targets_xyxy[:, 3] - targets_xyxy[:, 1]
    orig_h = targets_xyxy[:, 4] - targets_xyxy[:, 2]
    new_w = new_boxes[:, 2] - new_boxes[:, 0]
    new_h = new_boxes[:, 3] - new_boxes[:, 1]
    orig_area = np.maximum(orig_w * orig_h * s * s, 1e-6)
    new_area = new_w * new_h
    ar = np.maximum(new_w / (new_h + 1e-6), new_h / (new_w + 1e-6))

    keep = (new_w > 2.0) & (new_h > 2.0) & (new_area / orig_area > 0.15) & (ar < 20.0)
    out_targets = targets_xyxy[keep].copy()
    out_targets[:, 1:5] = new_boxes[keep]
    return img, out_targets


def build_plate_albumentations(aug_cfg: Dict[str, Any]):
    albu_cfg = aug_cfg.get("albumentations", {})
    if not albu_cfg.get("enabled", True):
        return None
    try:
        import albumentations as A  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None

    transforms = []
    bc = albu_cfg.get("brightness_contrast", {})
    if float(bc.get("p", 0.0)) > 0:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=float(bc.get("brightness_limit", 0.25)),
                contrast_limit=float(bc.get("contrast_limit", 0.25)),
                p=float(bc.get("p", 0.50)),
            )
        )
    gb = albu_cfg.get("gaussian_blur", {})
    if float(gb.get("p", 0.0)) > 0:
        transforms.append(
            A.GaussianBlur(
                blur_limit=tuple(int(x) for x in gb.get("blur_limit", [3, 5])),
                p=float(gb.get("p", 0.20)),
            )
        )
    mb = albu_cfg.get("motion_blur", {})
    if float(mb.get("p", 0.0)) > 0:
        transforms.append(
            A.MotionBlur(
                blur_limit=tuple(int(x) for x in mb.get("blur_limit", [3, 5])),
                p=float(mb.get("p", 0.20)),
            )
        )
    clahe = albu_cfg.get("clahe", {})
    if float(clahe.get("p", 0.0)) > 0:
        transforms.append(
            A.CLAHE(
                clip_limit=float(clahe.get("clip_limit", 2.0)),
                tile_grid_size=(8, 8),
                p=float(clahe.get("p", 0.15)),
            )
        )
    return A.Compose(transforms) if transforms else None


class LicensePlateYOLODataset(Dataset):
    """
    High-speed Pure PyTorch Dataset for `archive_clean/` (`train` / `val`).
    Supports:
      - Direct reading of 4-corner polygon labels OR bbox labels
      - `cache_ram` ("auto", True, False): caches resized images & parsed labels in RAM
        (eliminates PNG disk decoding bottleneck during 200-epoch Mosaic training!)
      - Optional `exclude_filenames` set for E2E-clean evaluation
    """

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        imgsz: int = 640,
        augment: bool = False,
        aug_cfg: Optional[Dict[str, Any]] = None,
        cache_ram: bool | str = "auto",
        exclude_filenames: Optional[Set[str]] = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.imgsz = int(imgsz)
        self.augment = bool(augment)
        self.aug_cfg = aug_cfg or {}

        if self.augment:
            assert float(self.aug_cfg.get("flipud", 0.0)) == 0.0, "flipud MUST be 0.0 for license plates!"
            assert float(self.aug_cfg.get("fliplr", 0.0)) == 0.0, "fliplr MUST be 0.0 for license plates!"

        excl = set(exclude_filenames) if exclude_filenames else set()
        self.img_paths = sorted(
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name not in excl
        )
        assert len(self.img_paths) > 0, f"No images found in {self.images_dir}"

        self.lbl_paths = [self.labels_dir / f"{p.stem}.txt" for p in self.img_paths]
        self.mosaic_prob = float(self.aug_cfg.get("mosaic", 1.0)) if self.augment else 0.0
        self.mosaic_enabled = self.augment and self.mosaic_prob > 0.0
        self.albu = build_plate_albumentations(self.aug_cfg) if self.augment else None

        # Pre-parse all label files once into RAM (tiny: < 1 MB total!)
        self._labels_cache: List[np.ndarray] = [load_yolo_labels(lp) for lp in self.lbl_paths]

        # Decide RAM caching
        if str(cache_ram).lower() == "auto":
            avail_gb = get_available_ram_gb()
            # Estimate ~0.9 MB/img resized @640 -> require >= 8 GB available RAM
            self.cache_ram = avail_gb >= 8.0
        else:
            self.cache_ram = bool(cache_ram)

        self._img_cache: Optional[List[Any]] = None
        if self.cache_ram:
            self._build_ram_cache(verbose=verbose)

    def _build_ram_cache(self, verbose: bool = True) -> None:
        """Load & pre-resize all images in parallel into RAM."""
        n = len(self.img_paths)
        num_threads = min(8, max(2, (os.cpu_count() or 2) * 2))

        if self.augment:
            def _load_train_item(idx: int):
                img = load_rgb_image(self.img_paths[idx])
                img_small = resize_max_side(img, self.imgsz)
                return img_small

            with ThreadPoolExecutor(max_workers=num_threads) as ex:
                self._img_cache = list(ex.map(_load_train_item, range(n)))
            total_mb = sum(im.nbytes for im in self._img_cache) / (1024.0 ** 2)
        else:
            def _load_val_item(idx: int):
                img_raw = load_rgb_image(self.img_paths[idx])
                h0, w0 = img_raw.shape[:2]
                padded, ratio, pad = letterbox(img_raw, new_shape=self.imgsz)
                return padded, (h0, w0), ratio, pad

            with ThreadPoolExecutor(max_workers=num_threads) as ex:
                self._img_cache = list(ex.map(_load_val_item, range(n)))
            total_mb = sum(item[0].nbytes for item in self._img_cache) / (1024.0 ** 2)

        if verbose:
            split_tag = "TRAIN" if self.augment else "VAL"
            print(f"[RAM CACHE] Đã nạp {n} ảnh {split_tag} vào RAM ({total_mb/1024.0:.2f} GB, {total_mb:.0f} MB) -> 0 disk I/O khi train!")

    def set_mosaic(self, enabled: bool) -> None:
        self.mosaic_enabled = bool(enabled) and self.augment and (self.mosaic_prob > 0.0)

    def __len__(self) -> int:
        return len(self.img_paths)

    def _load_train_image_and_labels(self, idx: int) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
        if self._img_cache is not None:
            img = self._img_cache[idx]
        else:
            img = resize_max_side(load_rgb_image(self.img_paths[idx]), self.imgsz)
        h, w = img.shape[:2]
        return img, self._labels_cache[idx], (h, w)

    def _load_mosaic(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        s = self.imgsz
        yc = int(random.uniform(s * 0.5, s * 1.5))
        xc = int(random.uniform(s * 0.5, s * 1.5))
        indices = [idx] + random.choices(range(len(self.img_paths)), k=3)

        mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        mosaic_labels = []

        for i, img_idx in enumerate(indices):
            img, labels, (h, w) = self._load_train_image_and_labels(img_idx)
            # If image wasn't downscaled yet or smaller than s, scale to max_side == s
            r = s / float(max(h, w))
            if abs(r - 1.0) > 1e-3:
                nw, nh = int(round(w * r)), int(round(h * r))
                if HAS_CV2:
                    interp = cv2.INTER_LINEAR if r > 1.0 else cv2.INTER_AREA
                    img = cv2.resize(img, (nw, nh), interpolation=interp)
                else:
                    img = np.array(Image.fromarray(img).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
                h, w = img.shape[:2]

            if i == 0:
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            else:
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = float(x1a - x1b), float(y1a - y1b)
            if len(labels) > 0:
                mosaic_labels.append(xywhn_to_xyxy(labels, w=float(w), h=float(h), padw=padw, padh=padh))

        if mosaic_labels:
            all_lbl = np.concatenate(mosaic_labels, axis=0)
            all_lbl[:, [1, 3]] = np.clip(all_lbl[:, [1, 3]], 0, 2 * s)
            all_lbl[:, [2, 4]] = np.clip(all_lbl[:, [2, 4]], 0, 2 * s)
        else:
            all_lbl = np.zeros((0, 5), dtype=np.float32)

        mosaic_img, all_lbl = random_perspective(
            mosaic_img,
            all_lbl,
            degrees=float(self.aug_cfg.get("degrees", 8.0)),
            translate=float(self.aug_cfg.get("translate", 0.10)),
            scale=float(self.aug_cfg.get("scale", 0.50)),
            shear=float(self.aug_cfg.get("shear", 3.0)),
            perspective=float(self.aug_cfg.get("perspective", 0.0005)),
            border=(-s // 2, -s // 2),
        )
        return mosaic_img, all_lbl

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        if self.augment:
            if self.mosaic_enabled and random.random() < self.mosaic_prob:
                img, labels_xyxy = self._load_mosaic(idx)
                orig_shape = (self.imgsz, self.imgsz)
                ratio, pad = 1.0, (0.0, 0.0)
                gt_xyxy_orig = labels_xyxy.copy()
            else:
                img_base, labels_norm, orig_shape = self._load_train_image_and_labels(idx)
                h0, w0 = orig_shape
                gt_xyxy_orig = xywhn_to_xyxy(labels_norm, w=float(w0), h=float(h0))
                img, ratio, pad = letterbox(img_base, new_shape=self.imgsz)
                dw, dh = pad
                labels_xyxy = xywhn_to_xyxy(labels_norm, w=float(w0) * ratio, h=float(h0) * ratio, padw=dw, padh=dh)
                img, labels_xyxy = random_perspective(
                    img,
                    labels_xyxy,
                    degrees=float(self.aug_cfg.get("degrees", 8.0)),
                    translate=float(self.aug_cfg.get("translate", 0.10)),
                    scale=float(self.aug_cfg.get("scale", 0.50)),
                    shear=float(self.aug_cfg.get("shear", 3.0)),
                    perspective=float(self.aug_cfg.get("perspective", 0.0005)),
                    border=(0, 0),
                )

            if self.albu is not None:
                img = self.albu(image=img)["image"]
            img = augment_hsv(
                img,
                hgain=float(self.aug_cfg.get("hsv_h", 0.015)),
                sgain=float(self.aug_cfg.get("hsv_s", 0.50)),
                vgain=float(self.aug_cfg.get("hsv_v", 0.40)),
            )
        else:
            labels_norm = self._labels_cache[idx]
            if self._img_cache is not None:
                img, orig_shape, ratio, pad = self._img_cache[idx]
            else:
                img_raw = load_rgb_image(self.img_paths[idx])
                orig_shape = img_raw.shape[:2]
                img, ratio, pad = letterbox(img_raw, new_shape=self.imgsz)
            h0, w0 = orig_shape
            gt_xyxy_orig = xywhn_to_xyxy(labels_norm, w=float(w0), h=float(h0))
            dw, dh = pad
            labels_xyxy = xywhn_to_xyxy(labels_norm, w=float(w0) * ratio, h=float(h0) * ratio, padw=dw, padh=dh)

        labels_out = xyxy_to_xywhn(labels_xyxy, w=float(self.imgsz), h=float(self.imgsz))
        img_tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float() / 255.0
        target_tensor = torch.zeros((len(labels_out), 6), dtype=torch.float32)
        if len(labels_out) > 0:
            target_tensor[:, 1:] = torch.from_numpy(labels_out)

        meta = {
            "img_path": str(self.img_paths[idx]),
            "filename": self.img_paths[idx].name,
            "orig_shape": orig_shape,
            "ratio": ratio,
            "pad": pad,
            "gt_xyxy_orig": gt_xyxy_orig,
        }
        return img_tensor, target_tensor, meta


def yolo_collate_fn(batch):
    imgs, targets, metas = zip(*batch)
    imgs_tensor = torch.stack(imgs, dim=0)
    non_empty = []
    for b_idx, t in enumerate(targets):
        if t.shape[0] > 0:
            t_copy = t.clone()
            t_copy[:, 0] = float(b_idx)
            non_empty.append(t_copy)
    targets_tensor = torch.cat(non_empty, dim=0) if non_empty else torch.zeros((0, 6), dtype=torch.float32)
    return imgs_tensor, targets_tensor, list(metas)
