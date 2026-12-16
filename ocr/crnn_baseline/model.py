"""Kiến trúc Mô hình 1 (Baseline): Custom CRNN (Plain CNN + 2-layer BiLSTM + CTC)."""
import time
from typing import Tuple

import torch
import torch.nn as nn

from .config import NUM_CLASSES


def _conv_bn_relu(in_ch: int, out_ch: int, k: int | Tuple[int, int] = 3, p: int | Tuple[int, int] = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=1, padding=p, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class CustomCRNN(nn.Module):
    """Plain CNN (5 block, MaxPool bất đối xứng (2,1)) + BiLSTM 2 tầng + Linear head.

    Đầu vào chuẩn: (B, 3, 48, 192)
    Đầu ra CNN:    (B, 512, 1, 48) -> chuỗi T=48 bước thời gian
    Đầu ra logits: (B, 48, num_classes)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = 3,
        rnn_hidden: int = 256,
        rnn_layers: int = 2,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1: (3, 48, 192) -> (64, 24, 96)
            _conv_bn_relu(in_channels, 64, k=3, p=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (64, 24, 96) -> (128, 12, 48)
            _conv_bn_relu(64, 128, k=3, p=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: (128, 12, 48) -> (256, 6, 48)
            _conv_bn_relu(128, 256, k=3, p=1),
            _conv_bn_relu(256, 256, k=3, p=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 4: (256, 6, 48) -> (512, 3, 48)
            _conv_bn_relu(256, 512, k=3, p=1),
            _conv_bn_relu(512, 512, k=3, p=1),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 5: (512, 3, 48) -> (512, 1, 48)
            _conv_bn_relu(512, 512, k=(3, 1), p=(0, 0)),
        )
        self.seq_drop = nn.Dropout(p=dropout)
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
        )
        self.head_drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)
        self._init_weights()

    def _init_weights(self) -> None:
        """Khởi tạo trọng số hoàn toàn từ đầu (0% pretrain)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if "weight_ih" in name:
                        nn.init.xavier_uniform_(param.data)
                    elif "weight_hh" in name:
                        nn.init.orthogonal_(param.data)
                    elif "bias" in name:
                        nn.init.zeros_(param.data)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)                 # (B, 512, 1, T)
        if feat.shape[2] != 1:
            feat = feat.mean(dim=2, keepdim=True)
        seq = feat.squeeze(2).permute(0, 2, 1)  # (B, T, 512)
        seq = self.seq_drop(seq)
        rnn_out, _ = self.rnn(seq)         # (B, T, 2 * rnn_hidden)
        logits = self.fc(self.head_drop(rnn_out))
        return logits


def count_parameters(model: nn.Module) -> Tuple[int, float]:
    """Trả về (tổng số tham số trainable, số triệu tham số)."""
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return n_params, round(n_params / 1e6, 3)


@torch.no_grad()
def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    img_size: Tuple[int, int, int] = (3, 48, 192),
    warmup: int = 30,
    iters: int = 200,
) -> float:
    """Đo độ trễ suy luận trung bình (ms/ảnh) tại batch_size = 1."""
    model.eval()
    x = torch.randn(1, *img_size, device=device)
    for _ in range(warmup):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return round(elapsed_ms, 3)
