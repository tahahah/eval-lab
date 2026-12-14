import hashlib
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import torch

from .benchmark import (
    BATCHES,
    EPOCHS,
    LEARNING_RATE,
    SEED,
    SPARSITIES,
    TRAIN_BATCH,
    TRIALS,
    WARMUPS,
    train,
)

ROOT = Path(__file__).resolve().parents[2]
CASES = {f"p{p}-b{b}": (p, b) for p in SPARSITIES for b in BATCHES}
MODEL = "mockllm/model"
LOCK = "experiment.lock.json"
INPUTS = ("weights.pt", "dataset.pt")


def hardware(device: str) -> str:
    if device == "cpu":
        return platform.platform()
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError(f"Unavailable device: {device}")
    return torch.cuda.get_device_name()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings(device: str, workers: int) -> dict:
    if workers not in (1, 2) or (device == "cuda" and workers != 1):
        raise ValueError("Two workers are only supported for CPU smoke tests")
    source = sorted((ROOT / "src/eval_lab").rglob("*.py"))
    source.extend(
        ROOT / name for name in ("pyproject.toml", "uv.lock", ".python-version")
    )
    return {
        "task": "eval_lab/pruning",
        "model": MODEL,
        "sample_ids": list(CASES),
        "device": device,
        "hardware": hardware(device),
        "workers": workers,
        "threads": 1,
        "dtype": "float32",
        "warmups": WARMUPS,
        "trials": TRIALS,
        "training": {
            "dataset": "sklearn.load_digits",
            "seed": SEED,
            "epochs": EPOCHS,
            "batch": TRAIN_BATCH,
            "lr": LEARNING_RATE,
        },
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("inspect-ai", "neocompute", "torch", "scikit-learn")
        },
        "source": {str(path.relative_to(ROOT)): digest(path) for path in source},
    }


def create_run(root: Path, device: str, workers: int) -> Path:
    config = settings(device, workers)
    run = root.resolve() / uuid4().hex
    run.mkdir(parents=True)
    torch.set_num_threads(config["threads"])
    weights, inputs, labels = train()
    torch.save(weights, run / "weights.pt")
    torch.save((inputs, labels), run / "dataset.pt")
    manifest = {
        "run_id": run.name,
        "settings": config,
        "weights.pt": digest(run / "weights.pt"),
        "dataset.pt": digest(run / "dataset.pt"),
    }
    # Publish last: workers never see a lock for a partially saved reference.
    (run / LOCK).write_text(json.dumps(manifest, indent=2) + "\n")
    return run.rename(run.with_name(digest(run / LOCK)))


def read_manifest(run: Path) -> dict:
    if digest(run / LOCK) != run.name:
        raise ValueError("Run manifest checksum mismatch")
    manifest = json.loads((run / LOCK).read_text())
    config = manifest["settings"]
    if config != settings(config["device"], config["workers"]):
        raise ValueError("Run settings, source or environment changed")
    for name in INPUTS:
        if not re.fullmatch("[0-9a-f]{64}", manifest[name]):
            raise ValueError(f"Invalid input digest: {name}")
    return manifest


def verify(run: Path) -> dict:
    manifest = read_manifest(run)
    for name in INPUTS:
        if digest(run / name) != manifest[name]:
            raise ValueError(f"Checksum mismatch: {name}")
    return manifest["settings"]
