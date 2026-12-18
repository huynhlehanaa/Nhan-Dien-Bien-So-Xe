"""THAM CHIẾU: kiến trúc Mô hình 1 (CustomCRNN, ocr/crnn_baseline/model.py) chạy trong vòng huấn luyện của Mô hình 2.

Chỉ dùng cho notebook 01 (khảo sát cấu hình): đặt CRNN cạnh các biến thể ResNet trong cùng vòng huấn luyện, cùng dữ liệu,
cùng siêu tham số, để so sánh kiến trúc trong điều kiện như nhau.
Import thẳng mã Mô hình 1, không sao chép; chỉ đổi thứ tự trục đầu ra (B×T×K → T×B×K) cho khớp giao diện build_model.
"""
import torch.nn as nn

from ..preprocess import m1_config  # noqa: F401  (đảm bảo repo root đã có trong sys.path trước khi import ocr.*)
from ocr.crnn_baseline.model import CustomCRNN


class CRNNM1(nn.Module):
    def __init__(self, cfg, num_classes, input_cfg):
        super().__init__()
        self.net = CustomCRNN(num_classes=num_classes, in_channels=input_cfg["channels"],
                              rnn_hidden=cfg.get("hidden", 256), rnn_layers=cfg.get("seq_layers", 2),
                              dropout=cfg.get("dropout", 0.2))

    def forward(self, x):
        return self.net(x).permute(1, 0, 2)   # B×T×K → T×B×K


def build(model_cfg, num_classes, input_cfg):
    assert (input_cfg["height"], input_cfg["width"]) == (48, 192), "CRNN của Mô hình 1 cố định đầu vào 48×192"
    return CRNNM1(model_cfg, num_classes, input_cfg)
