"""Credit-checked isolated Modal L4 launcher for TinyPixelShuffleDecoder."""

import fcntl
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import neocompute as nc
from dotenv import dotenv_values
from neocompute.core.resources import ComputeOffer
from neocompute.core.workload import Workload
from neocompute.providers import register_provider
from neocompute.providers.modal import QUOTA_NAME, ModalProvider
from neocompute.runtime import modal_entry

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
APP = "eval-lab-pacman-decoder"
TIMEOUT = 1800
RESOURCES = {"gpu": "L4", "cpu": 4, "memory": 24, "timeout": TIMEOUT}

TRAIN_SHARDS = (
    "data/episode_100_episode_119/train-00000-of-00001.parquet",
    "data/episode_120_episode_139/train-00000-of-00001.parquet",
    "data/episode_1000_episode_1019/train-00000-of-00001.parquet",
    "data/episode_1020_episode_1039/train-00000-of-00001.parquet",
    "data/episode_1040_episode_1059/train-00000-of-00001.parquet",
    "data/episode_1060_episode_1079/train-00000-of-00001.parquet",
    "data/episode_1080_episode_1099/train-00000-of-00001.parquet",
    "data/episode_1100_episode_1119/train-00000-of-00001.parquet",
    "data/episode_1220_episode_1239/train-00000-of-00001.parquet",
    "data/episode_1240_episode_1259/train-00000-of-00001.parquet",
)
VAL_SHARD = "data/episode_1260_episode_1279/train-00000-of-00001.parquet"
R2_BUCKET = "eval-lab"


class CreditL4Modal(ModalProvider):
    """NeoCompute Modal provider restricted strictly to credit-backed L4 offers."""

    function: modal.Function

    async def store(self) -> None:
        return None

    async def _function(
        self, workload: Workload, offer: ComputeOffer
    ) -> modal.Function:
        return self.function

    def _app_name(self, workload: Workload, offer: ComputeOffer) -> str:
        return APP

    async def offers(self) -> list[ComputeOffer]:
        usage = await self.live_usage()
        if QUOTA_NAME not in usage:
            return []
        return [
            offer
            for offer in await super().offers()
            if offer.name == "L4"
            and offer.price_per_hour is not None
            and offer.price_per_hour > 0
            and offer.cpu_price_per_hour > 0
            and offer.memory_price_per_gb_hour > 0
        ]


def run_worker(config_json: str) -> tuple[bytes, str]:
    """Serialized by value into Modal L4 container; runs /root/worker.py."""
    with TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "config.json"
        out_dir = Path(tmp) / "out"
        cfg_path.write_text(config_json)
        subprocess.run(
            [sys.executable, "/root/worker.py", str(cfg_path), str(out_dir)],
            cwd="/root",
            check=True,
            timeout=TIMEOUT,
        )
        return (out_dir / "best.pt").read_bytes(), (
            out_dir / "metrics.json"
        ).read_text()


def worker_image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch",
            "torchvision",
            "diffusers",
            "huggingface-hub",
            "pyarrow",
            "pillow",
            "boto3",
            "numpy",
            f"neocompute=={version('neocompute')}",
            f"cloudpickle=={version('cloudpickle')}",
        )
        .add_local_file(HERE / "model.py", "/root/model.py", copy=True)
        .add_local_file(HERE / "worker.py", "/root/worker.py", copy=True)
    )


def checked_provider(state: Path) -> CreditL4Modal:
    register_provider("modal", CreditL4Modal)
    nc.configure(provider="modal", state_dir=state, free_only=True, max_attempts=1)
    plan = nc.plan(provider="modal", **RESOURCES)
    if not any(q.name == QUOTA_NAME and q.source == "provider" for q in plan.quotas):
        raise SystemExit("Cannot verify Modal billing; refusing to launch.")
    if len(plan.candidates) != 1 or not plan.candidates[0].quota:
        raise SystemExit(f"No eligible credit-backed L4: {plan.explain()}")
    candidate = plan.candidates[0]
    print(candidate.describe(), flush=True)
    assert isinstance(candidate.provider, CreditL4Modal)
    return candidate.provider


def load_env_secrets() -> dict[str, str]:
    values = dotenv_values(ROOT / ".env", interpolate=False)
    required = (
        "MODAL_TOKEN_ID",
        "MODAL_TOKEN_SECRET",
        "HUGGINGFACE_TOKEN",
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
    )
    out: dict[str, str] = {}
    for key in required:
        val = values.get(key)
        assert val and val.strip(), f"Missing {key} in {ROOT / '.env'}"
        out[key] = val.strip()
    return out


def launch() -> None:
    assert sys.version_info[:2] == (3, 12), "Modal serialization requires Python 3.12"
    assert os.environ.get("MODAL_CONFIG_PATH") == os.devnull
    assert os.environ.get("NEOCOMPUTE_CONFIG") == os.devnull
    secrets = load_env_secrets()
    assert os.environ.get("MODAL_TOKEN_ID") == secrets["MODAL_TOKEN_ID"]
    assert os.environ.get("MODAL_TOKEN_SECRET") == secrets["MODAL_TOKEN_SECRET"]
    modal.Workspace.from_context().hydrate()

    run_id = datetime.now(UTC).strftime("ps_m_%Y%m%d_%H%M%S")
    resume_r2_key = os.environ.get("RESUME_R2_KEY", "")
    start_step = int(os.environ.get("START_STEP", "0"))
    steps = int(os.environ.get("TRAIN_STEPS", "8000"))
    lr = float(os.environ.get("TRAIN_LR", "6e-4"))
    config = {
        "run_id": run_id,
        "steps": steps,
        "start_step": start_step,
        "resume_r2_key": resume_r2_key,
        "batch_size": 64,
        "lr": lr,
        "save_every": 2000,
        "noise_prob": 0.35,
        "noise_max_std": 0.04,
        "r2_bucket": R2_BUCKET,
        "train_shards": list(TRAIN_SHARDS),
        "val_shard": VAL_SHARD,
        "spec": {"c32": 96, "c64": 64, "c128": 32, "b32": 3, "b64": 3, "b128": 2},
    }
    remote_secrets = {
        k: secrets[k]
        for k in (
            "HUGGINGFACE_TOKEN",
            "R2_ACCOUNT_ID",
            "R2_ACCESS_KEY_ID",
            "R2_SECRET_ACCESS_KEY",
        )
    }

    state = ROOT / "logs/.neocompute-modal"
    state.mkdir(parents=True, exist_ok=True)
    app = modal.App(APP)
    job = nc.App(APP, provider="modal").function(**RESOURCES)(run_worker)

    with (state / "admission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provider = checked_provider(state)
        provider.function = app.function(
            image=worker_image(),
            gpu=RESOURCES["gpu"],
            cpu=RESOURCES["cpu"],
            memory=RESOURCES["memory"] * 1024,
            timeout=TIMEOUT,
            max_containers=1,
            retries=0,
            secrets=[modal.Secret.from_dict(remote_secrets)],
            serialized=True,
            include_source=False,
            name="train_pacman_decoder",
        )(modal_entry.run)
        with modal.enable_output(), app.run():
            call = job.spawn(json.dumps(config))
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                best_bytes, history_json = call.get(timeout=TIMEOUT + 120)
            except (TimeoutError, KeyboardInterrupt):
                call.cancel()
                raise

    out_dir = ROOT / "logs/pacman_decoder" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "best.pt").write_bytes(best_bytes)
    (out_dir / "metrics.json").write_text(history_json)
    print(f"RUN_DIR={out_dir}", flush=True)


if __name__ == "__main__":
    launch()
