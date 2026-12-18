"""Dataset PyTorch cho OCR biển số + collate cho CTC. Nạp toàn bộ ảnh vào RAM (~30 MB).

Tiền xử lý & tăng cường: dùng chung mã với Mô hình 1 (xem preprocess.py)."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocess import aspect_lines, augment_plate, preprocess_plate
from .utils import load_line_labels, read_split


def _read_rgb(path):
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Không đọc được ảnh {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


class PlateOCRDataset(Dataset):
    """split: 'train_sub' | 'val_sub' | 'test'.
    `lines`      = 1/2 theo tỉ lệ khung w/h < 2.2, lấy từ mã Mô hình 1 → dùng tính 2-Line EM (giống hệt Mô hình 1).
    `lines_hand` = 1/2 gán tay (annotations/), -1 nếu chưa gán → chỉ dùng trong phân tích lỗi."""

    def __init__(self, ds_dir, split, cfg, charset, train=False):
        self.ds_dir, self.split, self.train = Path(ds_dir), split, train
        self.inp, self.charset = cfg["input"], charset
        self.augment = train and cfg["augment"].get("enabled", True)
        rows = read_split(ds_dir, split)
        self.paths = [p for p, _ in rows]
        self.labels = [lab for _, lab in rows]
        self.images = [_read_rgb(self.ds_dir / p) for p in self.paths]
        self.lines = aspect_lines(ds_dir, split, self.paths)
        known = load_line_labels()
        self.lines_hand = [known.get(p, -1) for p in self.paths]
        self.targets = [charset.encode(lab) for lab in self.labels]
        self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.augment:
            img = augment_plate(img, self.rng)
        x = preprocess_plate(img, self.inp["height"], self.inp["width"],
                             self.inp["two_line_aspect_th"], self.inp["two_line_overlap"])
        return x, torch.tensor(self.targets[i], dtype=torch.long), i


def ctc_collate(batch):
    xs, ts, idx = zip(*batch)
    return (torch.stack(xs), torch.cat(ts), torch.tensor([len(t) for t in ts], dtype=torch.long),
            torch.tensor(idx, dtype=torch.long))


def worker_init_fn(worker_id):
    """Mỗi worker một bộ sinh số ngẫu nhiên riêng cho tăng cường (tái lập được theo seed của torch)."""
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(info.seed % (2 ** 32))
