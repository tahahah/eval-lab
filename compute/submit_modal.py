"""Isolated Modal client. Enter through with_modal.py before importing the SDK."""

import fcntl
import os
import re
import ssl
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import modal
import neocompute as nc
from neocompute.core.resources import ComputeOffer
from neocompute.core.workload import Workload
from neocompute.providers import register_provider
from neocompute.providers.modal import QUOTA_NAME, ModalProvider
from neocompute.runtime import modal_entry

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/opt/eval-lab")
APP = "eval-lab"
TIMEOUT = 900
RESOURCES = {"gpu": "T4", "cpu": 2, "memory": 8, "timeout": TIMEOUT}


class EphemeralModal(ModalProvider):
    """Keep NeoCompute's scheduling and calls, bypass its persistent app and store."""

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
        # NeoCompute normally falls back to local accounting on billing errors.
        usage = await self.live_usage()
        if QUOTA_NAME not in usage:
            return []
        return [
            offer
            for offer in await super().offers()
            if offer.name == "T4"
            and offer.price_per_hour is not None
            and offer.price_per_hour > 0
            and offer.cpu_price_per_hour > 0
            and offer.memory_price_per_gb_hour > 0
        ]


def evaluate(args: list[str]) -> tuple[str, bytes]:
    """Serialized by value. Only the Modal runtime supplies service credentials."""
    with TemporaryDirectory() as tmp:
        env = os.environ.copy()
        if ca := env.pop("EVAL_LAB_PG_CA", None):
            path = Path(tmp) / "root.crt"
            path.write_text(ca)
            env["PGSSLROOTCERT"] = str(path)
        logs = Path(tmp) / "logs"
        subprocess.run(
            [
                PROJECT / ".venv/bin/python",
                "-m",
                "eval_lab",
                "--device",
                "cuda",
                "--log-dir",
                logs,
                *args,
            ],
            cwd=PROJECT,
            env=env,
            check=True,
            timeout=TIMEOUT,
        )
        (run,) = logs.iterdir()
        return run.name, (run / "pruning.eval").read_bytes()


def job_inputs() -> tuple[list[str], dict[str, str]]:
    store = os.environ.get("EVAL_LAB_STORE", "r2://eval-lab")
    if not re.fullmatch("r2://[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", store):
        raise SystemExit("EVAL_LAB_STORE must be r2://bucket")
    args = ["--store", store]
    if "EVAL_LAB_RESTORE" in os.environ:
        digest = os.environ["EVAL_LAB_RESTORE"]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise SystemExit("EVAL_LAB_RESTORE must be a manifest SHA-256")
        args.extend(["--restore", digest])

    keys = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    secrets = {key: os.environ[key] for key in keys}
    if os.environ.get("EVAL_LAB_WANDB") == "1":
        args.append("--wandb")
        secrets["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
        secrets["WANDB_ENTITY"] = os.environ["WANDB_ENTITY"]
        if project := os.environ.get("WANDB_PROJECT"):
            secrets["WANDB_PROJECT"] = project
    if os.environ.get("EVAL_LAB_SUPABASE") == "1":
        args.append("--supabase")
        secrets["SUPABASE_DB_URL"] = os.environ["SUPABASE_DB_URL"]
        root = os.environ["PGSSLROOTCERT"]
        if root == "system":
            secrets["PGSSLROOTCERT"] = root
        else:
            # Export only parsed CA certificates, never an arbitrary local file.
            context = ssl.create_default_context(
                cadata=Path(root).expanduser().read_text()
            )
            certs = context.get_ca_certs(binary_form=True)
            if not certs:
                raise SystemExit("PGSSLROOTCERT must contain a trusted CA")
            secrets["EVAL_LAB_PG_CA"] = "".join(
                ssl.DER_cert_to_PEM_cert(c) for c in certs
            )
    return args, secrets


def worker_image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "uv==0.13.6",
            f"neocompute=={version('neocompute')}",
            f"cloudpickle=={version('cloudpickle')}",
        )
        .add_local_file(ROOT / "dist/eval-lab.zip", "/tmp/eval-lab.zip", copy=True)
        .run_commands(
            f"python -m zipfile -e /tmp/eval-lab.zip {PROJECT}"
            f" && cd {PROJECT} && uv sync --locked --no-dev"
        )
    )


def checked_provider(state: Path) -> EphemeralModal:
    register_provider("modal", EphemeralModal)
    nc.configure(provider="modal", state_dir=state, free_only=True, max_attempts=1)
    plan = nc.plan(provider="modal", **RESOURCES)
    if not any(q.name == QUOTA_NAME and q.source == "provider" for q in plan.quotas):
        raise SystemExit("Cannot verify Modal billing; refusing to launch.")
    if len(plan.candidates) != 1 or not plan.candidates[0].quota:
        raise SystemExit(f"No eligible credit-backed T4: {plan.explain()}")
    candidate = plan.candidates[0]
    print(candidate.describe(), flush=True)
    assert isinstance(candidate.provider, EphemeralModal)
    return candidate.provider


def launch() -> None:
    if os.environ.get("CREDITS_CONFIRMED") != "yes":
        raise SystemExit("Check the Modal spend limit and set CREDITS_CONFIRMED=yes")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Modal worker serialization requires Python 3.12")
    args, secrets = job_inputs()
    state = ROOT / "logs/.neocompute-modal"
    state.mkdir(parents=True, exist_ok=True)
    app = modal.App(APP)
    job = nc.App(APP, provider="modal").function(**RESOURCES)(evaluate)

    # Serialize admission through reservation, not through execution.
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
            secrets=[modal.Secret.from_dict(secrets)],
            serialized=True,
            include_source=False,
            name="run",
        )(modal_entry.run)
        with modal.enable_output(), app.run():
            call = job.spawn(args)
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                digest, data = call.get(timeout=TIMEOUT + 120)
            except (TimeoutError, KeyboardInterrupt):
                call.cancel()
                raise

    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Unexpected manifest SHA-256 from worker")
    output = ROOT / "logs/modal" / digest / "pruning.eval"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Inspect log: {output}")


if __name__ == "__main__":
    if not (
        sys.flags.isolated
        and os.environ.get("MODAL_CONFIG_PATH") == os.devnull
        and os.environ.get("NEOCOMPUTE_CONFIG") == os.devnull
        and os.environ.get("MODAL_TOKEN_ID")
        and os.environ.get("MODAL_TOKEN_SECRET")
    ):
        raise SystemExit("Use make modal-check or make modal.")
    if sys.argv[1:] == ["check"]:
        modal.Workspace.from_context().hydrate()
        print("Modal workspace authenticated with repo .env.")
        with TemporaryDirectory() as tmp:
            checked_provider(Path(tmp))
    elif sys.argv[1:] == ["launch"]:
        launch()
    else:
        raise SystemExit("Expected check or launch")
