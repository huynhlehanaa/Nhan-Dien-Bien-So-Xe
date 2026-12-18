"""Danh mục kiến trúc. Giao diện mọi kiến trúc tuân theo (để train.py / hpo.py dùng chung):

    build(model_cfg: dict, num_classes: int, input_cfg: dict) -> nn.Module
        input_cfg = {height: 48, width: 192, channels: 3, ...}   (lấy từ config → input)
    forward(x: FloatTensor[B, C, H, W]) -> logits: FloatTensor[T, B, num_classes]   (chưa softmax)

Đầu vào do tiền xử lý dùng chung với Mô hình 1 tạo ra: biển 2 dòng đã được cắt ghép thành 1 dải, nên backbone gộp
chiều cao còn 1 hàng và đọc theo chiều ngang thành chuỗi T = W/4 = 48 bước cho CTC.

- num_classes đã gồm lớp 0 = CTC blank.
- Viết từ đầu bằng PyTorch (nn.Conv2d, nn.LSTM, ...), KHÔNG dùng backbone torchvision/timm hay trọng số pretrained.
"""
from importlib import import_module

REGISTRY = {
    "resattn": "resattn",    # ResNet + SE/CBAM + BiLSTM/BiGRU/Transformer + CTC
    "crnn_m1": "crnn_m1",    # tham chiếu: CRNN của Mô hình 1 trong vòng huấn luyện Mô hình 2 (chỉ notebook 01)
}


def build_model(model_cfg, num_classes, input_cfg):
    name = model_cfg["name"]
    if name not in REGISTRY:
        raise KeyError(f"Mô hình '{name}' chưa đăng ký. Có: {list(REGISTRY)}")
    mod = import_module(f".{REGISTRY[name]}", __name__)
    return mod.build(model_cfg, num_classes, input_cfg)
