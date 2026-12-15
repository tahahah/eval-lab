"""Modal GPU launcher for Real-Data Streaming Self Forcing (Tahahah/PacmanDataset_3).

Runs with isolated credentials from `eval-lab/.env` (never touches global ~/.modal.toml).
Uploads base Sana/TAESD checkpoints to a persistent Modal Volume, runs streaming GPU
training with progressive `vol.commit()` after every checkpoint, and downloads the
exported drop-in FP32/FP16 ONNX models + real-game held-out eval set locally.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

EVAL_LAB_ROOT = Path("/Users/taha/Repos/eval-lab")
SANA_ROOT = Path("/Users/taha/Repos/sana-fork")
LOCAL_CKPT = SANA_ROOT / "datasets/realtime/diffusion/epoch_11_step_277500.pth"
LOCAL_TAESD_DEC = SANA_ROOT / "datasets/realtime/vae/taesd_finetuned.pth"
LOCAL_OUT = EVAL_LAB_ROOT / "logs/self_forcing/sf_real_1step"

VOL_NAME = "pacman-self-forcing"
VOL_MOUNT = "/vol"
MAX_LOG_LINES = 500_000

app = modal.App("pacman-real-self-forcing")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0",
        "torchvision==0.21.0",
        "diffusers==0.36.0",
        "transformers==4.57.6",
        "accelerate==1.16.0",
        "datasets==3.6.0",
        "timm==1.0.32",
        "mmcv==1.7.2",
        "einops==0.8.2",
        "pyrallis==0.3.1",
        "omegaconf==2.4.0",
        "termcolor==3.4.0",
        "python-dotenv==1.2.4",
        "fastapi==0.115.12",
        "ftfy",
        "beautifulsoup4",
        "scipy",
        "pillow",
        "pytz",
        "tqdm",
        "opencv-python-headless",
        "numpy>=2.0",
        "onnx",
        "onnxruntime",
    )
    .pip_install("mmengine")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ipdb")
    .add_local_dir(SANA_ROOT / "diffusion", remote_path="/opt/sana/diffusion")
    .add_local_dir(SANA_ROOT / "app", remote_path="/opt/sana/app")
    .add_local_dir(SANA_ROOT / "configs", remote_path="/opt/sana/configs")
    .add_local_file(
        SANA_ROOT / "scripts/export_web.py",
        remote_path="/opt/sana/scripts/export_web.py",
    )
    .add_local_file(
        EVAL_LAB_ROOT / "experiments/self_forcing/train_real_sf.py",
        remote_path="/opt/sf/train_real_sf.py",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=24576,
    timeout=3600,
    volumes={VOL_MOUNT: vol},
)
def train_on_modal(
    run_name: str = "run_v1",
    steps: int = 1600,
    batch_size: int = 16,
    rollout_len: int = 8,
    buffer_capacity: int = 512,
    eval_every: int = 200,
) -> dict:
    vol.reload()
    ckpt = Path(VOL_MOUNT) / "base/epoch_11_step_277500.pth"
    dec = Path(VOL_MOUNT) / "base/taesd_finetuned.pth"
    out_dir = Path(VOL_MOUNT) / run_name
    assert ckpt.is_file(), f"Missing base ckpt on volume: {ckpt}"
    assert dec.is_file(), f"Missing TAESD decoder on volume: {dec}"

    env = dict(os.environ)
    env["SANA_ROOT"] = "/opt/sana"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = f"{VOL_MOUNT}/hf_cache"
    cmd = [
        sys.executable,
        "/opt/sf/train_real_sf.py",
        "--ckpt",
        str(ckpt),
        "--ft-decoder",
        str(dec),
        "--out-dir",
        str(out_dir),
        "--steps",
        str(steps),
        "--batch-size",
        str(batch_size),
        "--rollout-len",
        str(rollout_len),
        "--buffer-capacity",
        str(buffer_capacity),
        "--eval-every",
        str(eval_every),
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdout is not None
    for _ in range(MAX_LOG_LINES):
        line = proc.stdout.readline()
        if not line:
            break
        print(line, end="", flush=True)
        if line.startswith(("[Eval ", "[Stream] Saved ", "[Export]")):
            vol.commit()
    code = proc.wait()
    vol.commit()
    assert code == 0, f"train_real_sf.py exited with code {code}"
    return {
        "run_name": run_name,
        "fp32_onnx": f"{run_name}/exports/step_sf_real_1step.onnx",
        "fp16_onnx": f"{run_name}/exports/step_sf_real_1step_fp16.onnx",
        "eval_clips": f"{run_name}/eval_real_clips.pt",
        "metrics": f"{run_name}/metrics.jsonl",
        "best_ckpt": f"{run_name}/best.pt",
    }


def upload_base_checkpoints() -> None:
    assert LOCAL_CKPT.is_file(), f"Missing {LOCAL_CKPT}"
    assert LOCAL_TAESD_DEC.is_file(), f"Missing {LOCAL_TAESD_DEC}"
    existing = (
        {entry.path for entry in vol.listdir("/base")}
        if _dir_exists("/base")
        else set()
    )
    needed = [
        (LOCAL_CKPT, "/base/epoch_11_step_277500.pth"),
        (LOCAL_TAESD_DEC, "/base/taesd_finetuned.pth"),
    ]
    to_upload = [(src, dst) for src, dst in needed if dst.lstrip("/") not in existing]
    if not to_upload:
        print("[Modal] Base checkpoints already cached on Volume.", flush=True)
        return
    print(
        f"[Modal] Uploading {len(to_upload)} base checkpoints to {VOL_NAME}...",
        flush=True,
    )
    with vol.batch_upload(force=True) as batch:
        for src, dst in to_upload:
            batch.put_file(str(src), dst)
    print("[Modal] Upload complete.", flush=True)


def _dir_exists(path: str) -> bool:
    try:
        vol.listdir(path)
        return True
    except modal.exception.NotFoundError:
        return False


def download_artifacts(paths: dict[str, str], dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for key, remote_rel in paths.items():
        if key == "run_name":
            continue
        local_path = dest_dir / Path(remote_rel).name
        data = b"".join(vol.read_file(remote_rel))
        local_path.write_bytes(data)
        print(
            f"[Download] {local_path.name}: {local_path.stat().st_size / 1e6:.2f} MB",
            flush=True,
        )


@app.local_entrypoint()
def main(
    run_name: str = "run_v1",
    steps: int = 1600,
    batch_size: int = 16,
    rollout_len: int = 8,
    buffer_capacity: int = 512,
    eval_every: int = 200,
) -> None:
    upload_base_checkpoints()
    print(
        f"[Modal] Launching A10G Real-Data Streaming Self Forcing "
        f"(run={run_name}, steps={steps}, B={batch_size}, N={rollout_len}, buf={buffer_capacity})...",
        flush=True,
    )
    artifacts = train_on_modal.remote(
        run_name=run_name,
        steps=steps,
        batch_size=batch_size,
        rollout_len=rollout_len,
        buffer_capacity=buffer_capacity,
        eval_every=eval_every,
    )
    download_artifacts(artifacts, LOCAL_OUT)
    print(f"[Done] All artifacts saved under {LOCAL_OUT}", flush=True)
