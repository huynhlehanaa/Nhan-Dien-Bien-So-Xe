"""Chạy tìm siêu tham số, train 120 epochs và eval trên Modal GPU cho Custom CRNN."""
import json
import sys
from pathlib import Path

import modal

REMOTE_DATA_DIR = "/data/lp_ocr_dataset_vi_clean"
REMOTE_ARTIFACT_DIR = "/artifacts/crnn_baseline"

app = modal.App("lp-ocr-crnn-baseline")
dataset_vol = modal.Volume.from_name("lp-ocr-dataset", create_if_missing=True)
artifacts_vol = modal.Volume.from_name("lp-ocr-artifacts", create_if_missing=True)

base_image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch",
    "torchvision",
    "opencv-python-headless",
    "pandas",
    "numpy",
    "scipy",
    "matplotlib",
    "tqdm",
)

if modal.is_local():
    LOCAL_CRNN_DIR = Path(__file__).resolve().parent
    LOCAL_PROJECT_ROOT = LOCAL_CRNN_DIR.parents[1]
    LOCAL_DATA_DIR = LOCAL_PROJECT_ROOT / "lp_ocr_dataset_vi_clean"
    LOCAL_OUTPUT_DIR = LOCAL_CRNN_DIR / "outputs"
    image = base_image.add_local_dir(
        str(LOCAL_CRNN_DIR),
        remote_path="/root/ocr/crnn_baseline",
        ignore=["outputs", "__pycache__", "*.pyc", "*.ipynb"],
    )
else:
    LOCAL_CRNN_DIR = Path("/root/ocr/crnn_baseline")
    LOCAL_PROJECT_ROOT = Path("/root")
    LOCAL_DATA_DIR = Path(REMOTE_DATA_DIR)
    LOCAL_OUTPUT_DIR = Path(REMOTE_ARTIFACT_DIR)
    image = base_image


def _setup_remote_path() -> None:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    if not Path(REMOTE_DATA_DIR).exists():
        raise FileNotFoundError(
            f"Chưa có dữ liệu tại {REMOTE_DATA_DIR} trên Modal Volume. "
            "Hãy chạy `modal run ocr/crnn_baseline/modal_train.py --action upload` trước."
        )


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
    volumes={"/data": dataset_vol, "/artifacts": artifacts_vol},
)
def modal_hp_search(hp_epochs: int = 45, batch_size: int = 64) -> str:
    _setup_remote_path()
    from ocr.crnn_baseline.config import TrainConfig
    from ocr.crnn_baseline.train import run_hp_search

    cfg = TrainConfig(
        hp_epochs=hp_epochs,
        batch_size=batch_size,
        num_workers=4,
        data_dir=REMOTE_DATA_DIR,
        output_dir=REMOTE_ARTIFACT_DIR,
    )
    hp_df = run_hp_search(cfg)
    artifacts_vol.commit()
    return hp_df.to_csv(index=False)


@app.function(
    image=image,
    gpu="T4",
    timeout=3600,
    volumes={"/data": dataset_vol, "/artifacts": artifacts_vol},
)
def modal_train_full(
    epochs: int = 120,
    batch_size: int = 64,
    lr: float = 0.0,
    rnn_hidden: int = 0,
    dropout: float = -1.0,
) -> dict:
    _setup_remote_path()
    from ocr.crnn_baseline.config import TrainConfig
    from ocr.crnn_baseline.train import train_one_run

    best_hp_file = Path(REMOTE_ARTIFACT_DIR) / "best_hp.json"
    if (lr <= 0 or rnn_hidden <= 0 or dropout < 0) and best_hp_file.exists():
        best = json.loads(best_hp_file.read_text(encoding="utf-8"))
        lr = float(best["lr"]) if lr <= 0 else lr
        rnn_hidden = int(best["rnn_hidden"]) if rnn_hidden <= 0 else rnn_hidden
        dropout = float(best["dropout"]) if dropout < 0 else dropout
        print(f"Áp dụng best_hp.json ({best['name']}): lr={lr}, rnn_hidden={rnn_hidden}, dropout={dropout}")
    else:
        lr = lr if lr > 0 else 5e-4
        rnn_hidden = rnn_hidden if rnn_hidden > 0 else 256
        dropout = dropout if dropout >= 0 else 0.20

    cfg = TrainConfig(
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        rnn_hidden=rnn_hidden,
        dropout=dropout,
        num_workers=4,
        data_dir=REMOTE_DATA_DIR,
        output_dir=REMOTE_ARTIFACT_DIR,
    )
    res = train_one_run(cfg, run_name="full_120ep", save_checkpoints=True)
    artifacts_vol.commit()
    return res


@app.function(
    image=image,
    gpu="T4",
    timeout=900,
    volumes={"/data": dataset_vol, "/artifacts": artifacts_vol},
)
def modal_eval_split(split: str = "test") -> dict:
    _setup_remote_path()
    from ocr.crnn_baseline.train import evaluate_deploy_on_split

    deploy_path = Path(REMOTE_ARTIFACT_DIR) / "deploy" / "crnn_baseline_deploy.pt"
    res = evaluate_deploy_on_split(deploy_path, REMOTE_DATA_DIR, split, REMOTE_ARTIFACT_DIR)
    artifacts_vol.commit()
    return res["summary"]


def upload_dataset() -> None:
    print(f"Đang tải {LOCAL_DATA_DIR} lên Modal Volume '{dataset_vol.name}'...")
    with dataset_vol.batch_upload(force=True) as batch:
        batch.put_directory(str(LOCAL_DATA_DIR), "lp_ocr_dataset_vi_clean")
    print("Upload dataset hoàn tất.")


def download_artifacts(include_checkpoints: bool = False) -> None:
    LOCAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = list(artifacts_vol.listdir("crnn_baseline", recursive=True))
    for entry in entries:
        if entry.type.name != "FILE":
            continue
        rel = entry.path.removeprefix("crnn_baseline/")
        if not include_checkpoints and rel.startswith("checkpoints/"):
            continue
        target = LOCAL_OUTPUT_DIR / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as f:
            for chunk in artifacts_vol.read_file(entry.path):
                f.write(chunk)
        print("Đã tải:", target)


@app.local_entrypoint()
def main(
    action: str = "all",
    epochs: int = 120,
    hp_epochs: int = 45,
    batch_size: int = 64,
    include_checkpoints: bool = False,
) -> None:
    if action in ("upload", "all"):
        upload_dataset()
    if action in ("hp", "all"):
        hp_csv = modal_hp_search.remote(hp_epochs=hp_epochs, batch_size=batch_size)
        print("Kết quả HP Search:\n" + hp_csv)
    if action in ("train", "all"):
        res = modal_train_full.remote(epochs=epochs, batch_size=batch_size)
        print("Train full hoàn tất:", json.dumps(res, ensure_ascii=False, indent=2))
    if action in ("eval-test", "all"):
        summary = modal_eval_split.remote(split="test")
        print("Kết quả trên tập test:", json.dumps(summary["core_6_cols"], ensure_ascii=False, indent=2))
    if action in ("download", "hp", "train", "eval-test", "all"):
        download_artifacts(include_checkpoints=include_checkpoints)
