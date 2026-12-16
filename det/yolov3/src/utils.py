"""
Utilities for Pure PyTorch YOLOv3 Pipeline inside `Nhan-Dien-Bien-So-Xe/det/`
=============================================================================
Supports Local repo (`utils/lp_utils.py`), Kaggle `GPU T4 x2` (`/kaggle/input`, `/kaggle/working`),
and Google Colab (`/content`, `/content/drive/MyDrive`) seamlessly.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn

from .dataset import letterbox, load_rgb_image
from .metrics import non_max_suppression, scale_boxes_to_orig


def detect_runtime_env() -> str:
    if Path("/kaggle/working").exists():
        return "kaggle"
    try:
        import google.colab  # type: ignore[import-not-found]  # pyright: ignore[reportMissingImports]  # noqa: F401
        return "colab"
    except ImportError:
        return "local"


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Team convention from README.md: locate project root by searching upward for `utils/lp_utils.py`."""
    cur = (start or Path.cwd()).resolve()
    for p in [cur, *cur.parents]:
        if (p / "utils" / "lp_utils.py").exists():
            return p
    return cur


def resolve_archive_clean_dir(
    repo_root: Path,
    override: Optional[str | Path] = None,
) -> Path:
    """
    Auto-locate team `archive_clean/` directory containing `images/{train,val}` and `labels/{train,val}`:
      1. `override` (directory or .zip file)
      2. Local repo `archive_clean/`
      3. Kaggle `/kaggle/input/...`
      4. Google Colab `/content/` & `/content/drive/MyDrive/`
    """
    import zipfile

    def _is_valid_clean_dir(p: Path) -> bool:
        return (
            (p / "images" / "train").is_dir()
            and (p / "images" / "val").is_dir()
            and (p / "labels" / "train").is_dir()
            and (p / "labels" / "val").is_dir()
        )

    def _walk_find(base: Path, max_depth: int = 4) -> Optional[Path]:
        if not base.exists():
            return None
        if _is_valid_clean_dir(base):
            return base
        for root_str, dirs, _ in os.walk(base):
            depth = len(Path(root_str).relative_to(base).parts)
            if depth > max_depth:
                dirs[:] = []
                continue
            cur = Path(root_str)
            if _is_valid_clean_dir(cur):
                return cur
        return None

    env = detect_runtime_env()
    extract_base = Path("/kaggle/working/archive_clean_extracted") if env == "kaggle" else Path("/content/archive_clean_extracted")

    # 1. Explicit override
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_file() and p.suffix.lower() == ".zip":
            extract_base.mkdir(parents=True, exist_ok=True)
            print(f"[UNZIP] Đang giải nén {p} -> {extract_base} ...")
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(extract_base)
            found = _walk_find(extract_base, max_depth=4)
            if found:
                return found
        elif p.is_dir():
            found = _walk_find(p, max_depth=4)
            if found:
                return found

    # 2. Local repo & working dirs
    for cand in [
        repo_root / "archive_clean",
        Path("/kaggle/working/archive_clean"),
        extract_base,
        Path("/content/archive_clean"),
    ]:
        found = _walk_find(cand, max_depth=3)
        if found:
            return found

    # 3. Kaggle input datasets
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.exists():
        # Prefer folder explicitly named archive_clean if multiple datasets attached
        for d in sorted(kaggle_in.rglob("*")):
            if d.is_dir() and "clean" in d.name.lower() and _is_valid_clean_dir(d):
                return d
        found = _walk_find(kaggle_in, max_depth=4)
        if found:
            return found

    # 4. Google Drive
    gdrive = Path("/content/drive/MyDrive")
    if gdrive.exists():
        for z_cand in [
            gdrive / "archive_clean.zip",
            gdrive / "Nhan-Dien-Bien-So-Xe" / "archive_clean.zip",
            gdrive / "yolo" / "archive_clean.zip",
        ]:
            if z_cand.is_file():
                extract_base.mkdir(parents=True, exist_ok=True)
                print(f"[UNZIP] Tìm thấy {z_cand}. Đang giải nén -> {extract_base} ...")
                with zipfile.ZipFile(z_cand, "r") as zf:
                    zf.extractall(extract_base)
                found = _walk_find(extract_base, max_depth=4)
                if found:
                    return found
        found = _walk_find(gdrive, max_depth=3)
        if found:
            return found

    raise FileNotFoundError(
        "Không tìm thấy `archive_clean/` chứa `images/{train,val}` và `labels/{train,val}`!\n"
        "  - Local : Chạy `det/02_clean.ipynb` (đặt WRITE_OUTPUT=True) để tạo `archive_clean/`.\n"
        "  - Kaggle: Upload thư mục `archive_clean` lên Kaggle Dataset và Add Data vào Notebook.\n"
        "  - Colab : Upload `archive_clean.zip` lên Google Drive hoặc đặt `ARCHIVE_CLEAN_OVERRIDE`."
    )


def load_e2e_exclude_filenames(archive_clean_dir: Path, repo_root: Optional[Path] = None) -> Set[str]:
    """Load the 79 val filenames from `archive_clean/reports/e2e_eval_exclude.csv` if present."""
    cands = [
        archive_clean_dir / "reports" / "e2e_eval_exclude.csv",
        archive_clean_dir.parent / "reports" / "e2e_eval_exclude.csv",
    ]
    if repo_root is not None:
        cands.append(repo_root / "archive_clean" / "reports" / "e2e_eval_exclude.csv")
    csv_path = next((p for p in cands if p.exists()), None)
    if csv_path is None:
        return set()
    excluded = set()
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_val = row.get("img") or row.get("filename") or ""
            if img_val:
                excluded.add(Path(img_val).name)
    return excluded


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_split_sha256(split_lists: Dict[str, List[str]], splits: Sequence[str] = ("train", "val")) -> str:
    """Deterministic SHA-256 fingerprint of train/val file lists for reproducibility."""
    hasher = hashlib.sha256()
    for split_name in splits:
        hasher.update(f"[{split_name}]\n".encode("utf-8"))
        for fname in sorted(split_lists[split_name]):
            hasher.update(f"{fname}\n".encode("utf-8"))
    return hasher.hexdigest()


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


class ModelEMA:
    """Exponential Moving Average of model weights (always wraps unwrapped single-GPU module)."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0, updates: int = 0):
        base = unwrap_model(model)
        self.ema = copy.deepcopy(base).eval()
        self.updates = int(updates)
        self.decay = lambda x: decay * (1.0 - math.exp(-x / tau))
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay(self.updates)
        msd = unwrap_model(model).state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def build_sgd_optimizer(
    model: nn.Module,
    lr0: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 0.0005,
) -> torch.optim.SGD:
    base = unwrap_model(model)
    g_weight, g_bn, g_bias = [], [], []
    for m in base.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
            if m.weight is not None:
                g_bn.append(m.weight)
            if m.bias is not None:
                g_bias.append(m.bias)
        elif isinstance(m, nn.Conv2d):
            if m.weight is not None:
                g_weight.append(m.weight)
            if m.bias is not None:
                g_bias.append(m.bias)
    return torch.optim.SGD(
        [
            {"params": g_weight, "weight_decay": weight_decay},
            {"params": g_bn, "weight_decay": 0.0},
            {"params": g_bias, "weight_decay": 0.0},
        ],
        lr=lr0,
        momentum=momentum,
        nesterov=True,
    )


def update_lr_and_momentum(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    step_in_epoch: int,
    steps_per_epoch: int,
    total_epochs: int,
    lr0: float = 0.01,
    lrf: float = 0.01,
    momentum: float = 0.937,
    warmup_epochs: float = 3.0,
    warmup_momentum: float = 0.8,
    warmup_bias_lr: float = 0.1,
    cos_lr: bool = True,
) -> float:
    global_step = epoch * steps_per_epoch + step_in_epoch
    nw = max(int(round(warmup_epochs * steps_per_epoch)), 1)

    if cos_lr:
        lf = ((1.0 - math.cos(epoch * math.pi / max(total_epochs, 1))) / 2.0) * (lrf - 1.0) + 1.0
    else:
        lf = (1.0 - epoch / max(total_epochs, 1)) * (1.0 - lrf) + lrf
    target_lr = lr0 * lf

    if global_step <= nw:
        xi = global_step / float(nw)
        cur_mom = warmup_momentum + (momentum - warmup_momentum) * xi
        for g_idx, pg in enumerate(optimizer.param_groups):
            start_lr = warmup_bias_lr if g_idx == 2 else 0.0
            pg["lr"] = start_lr + (target_lr - start_lr) * xi
            if "momentum" in pg:
                pg["momentum"] = cur_mom
    else:
        for pg in optimizer.param_groups:
            pg["lr"] = target_lr
            if "momentum" in pg:
                pg["momentum"] = momentum

    return float(optimizer.param_groups[0]["lr"])


def save_yolov3_checkpoint(
    path: Path,
    model: nn.Module,
    ema: Optional[ModelEMA],
    optimizer: Optional[torch.optim.Optimizer],
    scaler: Optional[torch.amp.GradScaler],
    epoch: int,
    total_epochs: int,
    best_fitness: float,
    cfg: Dict[str, Any],
    split_sha256: str,
    completed: bool = False,
    weights_only_ckpt: bool = False,
) -> None:
    """DataParallel-safe checkpoint saver (never stores `module.` key prefix)."""
    base = unwrap_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    if weights_only_ckpt:
        state_to_save = ema.ema.state_dict() if ema is not None else base.state_dict()
        payload = {
            "arch": "yolov3",
            "epoch": -1,
            "completed_epochs": int(epoch + 1),
            "total_epochs": int(total_epochs),
            "best_fitness": float(best_fitness),
            "nc": int(base.nc),
            "anchors": base.anchors.detach().cpu().tolist(),
            "strides": base.strides.detach().cpu().tolist(),
            "model_state": state_to_save,
            "ema_state": None,
            "cfg": cfg,
            "split_sha256": split_sha256,
        }
    else:
        payload = {
            "arch": "yolov3",
            "epoch": -1 if completed else int(epoch),
            "completed_epochs": int(total_epochs) if completed else int(epoch + 1),
            "total_epochs": int(total_epochs),
            "best_fitness": float(best_fitness),
            "nc": int(base.nc),
            "anchors": base.anchors.detach().cpu().tolist(),
            "strides": base.strides.detach().cpu().tolist(),
            "model_state": base.state_dict(),
            "ema_state": ema.ema.state_dict() if ema is not None else None,
            "ema_updates": ema.updates if ema is not None else 0,
            "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "cfg": cfg,
            "split_sha256": split_sha256,
        }
    torch.save(payload, str(path))


def load_yolov3_for_inference(ckpt_path: Path, device: torch.device, channels_last: bool = True):
    from .model import YOLOv3

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    imgsz = int(ckpt.get("cfg", {}).get("training", {}).get("imgsz", 640))
    model = YOLOv3(
        nc=int(ckpt["nc"]),
        anchors=ckpt["anchors"],
        strides=ckpt["strides"],
        ref_imgsz=imgsz,
    )
    state = ckpt.get("ema_state") or ckpt["model_state"]
    # Strip `module.` prefix defensively if ever loaded from external DataParallel save
    if any(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    if channels_last and device.type == "cuda":
        model = model.to(device=device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()
    return model, ckpt


def get_ckpt_completed_epoch(ckpt_path: Path) -> int:
    try:
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        ep = int(ckpt.get("epoch", -1))
        return (ep + 1) if ep >= 0 else -1
    except Exception:
        return -1


def find_best_resumable_checkpoint(candidate_paths: List[Optional[Path]]) -> Tuple[Optional[Path], int]:
    candidates = []
    seen = set()
    for p in candidate_paths:
        if not p or not p.exists():
            continue
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        ep = get_ckpt_completed_epoch(p)
        print(f"  [CHECK] {p} -> epoch đã hoàn thành: {ep if ep > 0 else 'đã xong / không resume được'}")
        if ep > 0:
            candidates.append((ep, p))
    if not candidates:
        return None, 0
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][0]


@torch.no_grad()
def predict_single_image(
    model: nn.Module,
    img_input: str | Path | np.ndarray,
    device: torch.device,
    imgsz: int = 640,
    conf_thres: float = 0.25,
    iou_thres: float = 0.60,
    max_det: int = 300,
    amp: bool = True,
    channels_last: bool = True,
) -> List[Dict[str, Any]]:
    base_model = unwrap_model(model)
    base_model.eval()
    img_rgb = load_rgb_image(Path(img_input)) if isinstance(img_input, (str, Path)) else img_input

    h0, w0 = img_rgb.shape[:2]
    padded, ratio, pad = letterbox(img_rgb, new_shape=imgsz)
    tensor = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).float().unsqueeze(0) / 255.0
    use_cl = bool(channels_last) and device.type == "cuda"
    tensor = tensor.to(device, memory_format=torch.channels_last) if use_cl else tensor.to(device)

    use_amp = bool(amp) and device.type == "cuda"
    with torch.amp.autocast("cuda", enabled=use_amp):
        raw_preds = base_model(tensor)
        decoded = base_model.decode(raw_preds)

    dets = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres, max_det=max_det)[0]
    if len(dets) == 0:
        return []

    dets_np = dets.cpu().numpy()
    boxes = scale_boxes_to_orig(dets_np[:, :4], (h0, w0), ratio, pad)
    confs = dets_np[:, 4]
    clss = dets_np[:, 5].astype(int)
    order = np.argsort(-confs)
    return [
        {"cls": int(clss[i]), "conf": float(confs[i]), "box": boxes[i].tolist()}
        for i in order
    ]
