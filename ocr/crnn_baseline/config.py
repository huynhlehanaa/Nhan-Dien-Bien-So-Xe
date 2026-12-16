"""Cấu hình chuẩn cho Mô hình 1 (Baseline): Custom CRNN."""
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Dict, Any

CHARSET = " 0123456789ABCDEFGHIJKLMNPQRSTUVXYZĐ"
BLANK_IDX = 0
NUM_CLASSES = len(CHARSET) + 1  # 36 ký tự + 1 CTC <blank> = 37 lớp

IMG_H = 48
IMG_W = 192
TWO_LINE_ASPECT_TH = 2.2
TWO_LINE_OVERLAP = 0.05

MODAL_APP_NAME = "lp-ocr-crnn-baseline"
MODAL_DATASET_VOL = "lp-ocr-dataset"
MODAL_ARTIFACTS_VOL = "lp-ocr-artifacts"

HP_SEARCH_SPACE: List[Dict[str, Any]] = [
    {"name": "lr3e4_h256_d01", "lr": 3e-4, "rnn_hidden": 256, "dropout": 0.10},
    {"name": "lr5e4_h256_d01", "lr": 5e-4, "rnn_hidden": 256, "dropout": 0.10},
    {"name": "lr5e4_h256_d25", "lr": 5e-4, "rnn_hidden": 256, "dropout": 0.25},
    {"name": "lr1e3_h256_d25", "lr": 1e-3, "rnn_hidden": 256, "dropout": 0.25},
    {"name": "lr5e4_h128_d15", "lr": 5e-4, "rnn_hidden": 128, "dropout": 0.15},
    {"name": "lr1e3_h128_d25", "lr": 1e-3, "rnn_hidden": 128, "dropout": 0.25},
]


def find_project_root(start: Path | None = None) -> Path:
    """Tìm thư mục gốc dự án dựa theo file utils/lp_utils.py."""
    p = (start or Path.cwd()).resolve()
    for q in [p, *p.parents]:
        if (q / "utils" / "lp_utils.py").exists():
            return q
    raise FileNotFoundError("Không tìm thấy thư mục gốc dự án chứa utils/lp_utils.py")


@dataclass
class TrainConfig:
    model_name: str = "crnn_baseline"
    img_h: int = IMG_H
    img_w: int = IMG_W
    two_line_aspect_th: float = TWO_LINE_ASPECT_TH
    two_line_overlap: float = TWO_LINE_OVERLAP
    in_channels: int = 3
    rnn_hidden: int = 256
    rnn_layers: int = 2
    dropout: float = 0.20

    epochs: int = 120
    hp_epochs: int = 45
    batch_size: int = 64
    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    grad_clip: float = 5.0
    num_workers: int = 4
    seed: int = 42
    use_amp: bool = True
    use_rare_sampler: bool = True
    rare_sampler_max_weight: float = 4.0
    save_every: int = 30

    data_dir: str = ""
    output_dir: str = ""

    def resolve_paths(self) -> "TrainConfig":
        """Điền đường dẫn mặc định theo thư mục gốc dự án nếu chưa chỉ định."""
        if not self.data_dir or not self.output_dir:
            root = find_project_root(Path(__file__).parent)
            if not self.data_dir:
                self.data_dir = str(root / "lp_ocr_dataset_vi_clean")
            if not self.output_dir:
                self.output_dir = str(root / "ocr" / "crnn_baseline" / "outputs")
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
