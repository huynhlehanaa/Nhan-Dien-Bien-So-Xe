"""
Pure PyTorch YOLOv3 (Darknet-53 + 3-Scale FPN + Anchor-Based Coupled Heads)
===========================================================================
Exact vanilla architecture from Redmon & Farhadi (2018),
"YOLOv3: An Incremental Improvement" — written from scratch without Ultralytics.

Optimizations (zero architectural change):
  - `channels_last` (NHWC) compatible for Tesla T4 FP16 TensorCore acceleration
  - Cached coordinate grids in `decode()` (avoids per-batch meshgrid allocation)
  - Kaiming fan_in + Zero-Gamma Residual BN + calibrated detection bias init
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn


DEFAULT_YOLOV3_ANCHORS: Tuple[Tuple[Tuple[float, float], ...], ...] = (
    ((10.0, 13.0), (16.0, 30.0), (33.0, 23.0)),       # P3 / stride 8  (80x80 @640)
    ((30.0, 61.0), (62.0, 45.0), (59.0, 119.0)),      # P4 / stride 16 (40x40 @640)
    ((116.0, 90.0), (156, 198.0), (373.0, 326.0)),    # P5 / stride 32 (20x20 @640)
)
DEFAULT_YOLOV3_STRIDES: Tuple[int, int, int] = (8, 16, 32)


class ConvBlock(nn.Module):
    """Standard YOLOv3 CBL block: Conv2d -> BatchNorm2d -> LeakyReLU(0.1)."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int | None = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-3, momentum=0.03)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """Darknet-53 Residual block: 1x1 reduce -> 3x3 expand + identity shortcut."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 2
        self.block = nn.Sequential(
            ConvBlock(channels, hidden, k=1, s=1),
            ConvBlock(hidden, channels, k=3, s=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Darknet53(nn.Module):
    """Darknet-53 Backbone outputting C3 (/8, 256ch), C4 (/16, 512ch), C5 (/32, 1024ch)."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.stem = ConvBlock(in_channels, 32, k=3, s=1)
        self.stage1 = self._make_stage(32, 64, num_blocks=1)     # /2
        self.stage2 = self._make_stage(64, 128, num_blocks=2)    # /4
        self.stage3 = self._make_stage(128, 256, num_blocks=8)   # /8  -> C3
        self.stage4 = self._make_stage(256, 512, num_blocks=8)   # /16 -> C4
        self.stage5 = self._make_stage(512, 1024, num_blocks=4)  # /32 -> C5

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int) -> nn.Sequential:
        layers: List[nn.Module] = [ConvBlock(in_ch, out_ch, k=3, s=2)]
        for _ in range(num_blocks):
            layers.append(ResidualBlock(out_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        c3 = self.stage3(x)
        c4 = self.stage4(c3)
        c5 = self.stage5(c4)
        return c3, c4, c5


class FPNBlock(nn.Module):
    """5-convolution feature extraction block (DBL x 5) before each YOLOv3 head."""

    def __init__(self, in_ch: int, mid_ch: int):
        super().__init__()
        out_ch = mid_ch * 2
        self.layers = nn.Sequential(
            ConvBlock(in_ch, mid_ch, k=1, s=1),
            ConvBlock(mid_ch, out_ch, k=3, s=1),
            ConvBlock(out_ch, mid_ch, k=1, s=1),
            ConvBlock(mid_ch, out_ch, k=3, s=1),
            ConvBlock(out_ch, mid_ch, k=1, s=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DetectionHead(nn.Module):
    """Coupled YOLOv3 detection head: 3x3 ConvBlock -> 1x1 Conv2d -> (B, A, G, G, 5+nc)."""

    def __init__(self, in_ch: int, mid_ch: int, num_anchors: int = 3, nc: int = 2):
        super().__init__()
        self.num_anchors = num_anchors
        self.nc = nc
        self.no = 5 + nc
        self.conv = ConvBlock(in_ch, mid_ch, k=3, s=1)
        self.pred = nn.Conv2d(mid_ch, num_anchors * self.no, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pred(self.conv(x))
        bs, _, gh, gw = out.shape
        # reshape() handles both contiguous (NCHW) and channels_last (NHWC) tensors cleanly
        out = out.reshape(bs, self.num_anchors, self.no, gh, gw).permute(0, 1, 3, 4, 2).contiguous()
        return out


class YOLOv3(nn.Module):
    """
    Vanilla YOLOv3 (Darknet-53 + Top-Down FPN + 3 Anchor-Based Coupled Heads).
    Output order: [P3 (stride 8), P4 (stride 16), P5 (stride 32)].
    """

    def __init__(
        self,
        nc: int = 2,
        anchors: Sequence[Sequence[Sequence[float]]] = DEFAULT_YOLOV3_ANCHORS,
        strides: Sequence[int] = DEFAULT_YOLOV3_STRIDES,
        ref_imgsz: int = 640,
    ):
        super().__init__()
        self.nc = int(nc)
        self.no = 5 + self.nc
        self.num_scales = len(strides)
        self.num_anchors = len(anchors[0])
        self.ref_imgsz = int(ref_imgsz)

        assert len(anchors) == 3 and len(strides) == 3, "Vanilla YOLOv3 requires exactly 3 scales."
        self.register_buffer("anchors", torch.tensor(anchors, dtype=torch.float32))
        self.register_buffer("strides", torch.tensor(strides, dtype=torch.float32))
        self._grid_cache: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

        # Backbone
        self.backbone = Darknet53(in_channels=3)

        # FPN Neck & Coupled Detection Heads
        self.fpn_p5 = FPNBlock(1024, 512)
        self.head_p5 = DetectionHead(512, 1024, num_anchors=self.num_anchors, nc=self.nc)

        self.up_p5_to_p4 = nn.Sequential(
            ConvBlock(512, 256, k=1, s=1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        self.fpn_p4 = FPNBlock(256 + 512, 256)
        self.head_p4 = DetectionHead(256, 512, num_anchors=self.num_anchors, nc=self.nc)

        self.up_p4_to_p3 = nn.Sequential(
            ConvBlock(256, 128, k=1, s=1),
            nn.Upsample(scale_factor=2, mode="nearest"),
        )
        self.fpn_p3 = FPNBlock(128 + 256, 128)
        self.head_p3 = DetectionHead(128, 256, num_anchors=self.num_anchors, nc=self.nc)

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming fan_in + zero-gamma residual BN + calibrated detection head bias init."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_in", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        for m in self.modules():
            if isinstance(m, ResidualBlock):
                nn.init.zeros_(m.block[1].bn.weight)

        heads = (self.head_p3, self.head_p4, self.head_p5)
        for head, stride in zip(heads, self.strides.tolist()):
            nn.init.normal_(head.pred.weight, mean=0.0, std=0.01)
            b = head.pred.bias.view(self.num_anchors, self.no)
            with torch.no_grad():
                b[:, 0:4] = 0.0
                grid_sz = self.ref_imgsz / float(stride)
                b[:, 4] = math.log(8.0 / (grid_sz ** 2))
                b[:, 5:] = math.log(0.15 / 0.85)
            head.pred.bias = nn.Parameter(b.view(-1))

    def _get_grid(self, gh: int, gw: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (gh, gw, str(device), dtype)
        grid = self._grid_cache.get(key)
        if grid is None:
            gy, gx = torch.meshgrid(
                torch.arange(gh, device=device, dtype=dtype),
                torch.arange(gw, device=device, dtype=dtype),
                indexing="ij",
            )
            grid = torch.stack((gx, gy), dim=-1).view(1, 1, gh, gw, 2)
            self._grid_cache[key] = grid
        return grid

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c3, c4, c5 = self.backbone(x)

        r5 = self.fpn_p5(c5)
        p5 = self.head_p5(r5)

        u4 = self.up_p5_to_p4(r5)
        r4 = self.fpn_p4(torch.cat([u4, c4], dim=1))
        p4 = self.head_p4(r4)

        u3 = self.up_p4_to_p3(r4)
        r3 = self.fpn_p3(torch.cat([u3, c3], dim=1))
        p3 = self.head_p3(r3)

        return [p3, p4, p5]

    @torch.no_grad()
    def decode(self, raw_preds: List[torch.Tensor]) -> torch.Tensor:
        """Decode raw [p3, p4, p5] into (B, N_total, 5+nc) pixel boxes [cx, cy, w, h, obj, cls...]."""
        decoded_scales = []
        for s_idx, pred in enumerate(raw_preds):
            bs, na, gh, gw, no = pred.shape
            device = pred.device
            dtype = pred.dtype
            stride = self.strides[s_idx].to(device=device, dtype=dtype)
            anchor_wh = self.anchors[s_idx].to(device=device, dtype=dtype).view(1, na, 1, 1, 2)
            grid = self._get_grid(gh, gw, device, dtype)

            xy = (torch.sigmoid(pred[..., 0:2]) + grid) * stride
            wh = anchor_wh * torch.exp(pred[..., 2:4].clamp(-8.0, 8.0))
            obj = torch.sigmoid(pred[..., 4:5])
            cls = torch.sigmoid(pred[..., 5:])

            out = torch.cat((xy, wh, obj, cls), dim=-1).view(bs, -1, no)
            decoded_scales.append(out)

        return torch.cat(decoded_scales, dim=1)

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable
