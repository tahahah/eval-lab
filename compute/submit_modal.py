"""Isolated Modal client. Enter through with_modal.py before importing the SDK."""

import fcntl
import os
import re
import ssl
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import modal
import neocompute as nc
from neocompute.core.resources import ComputeOffer
from neocompute.core.workload import Workload
from neocompute.providers import register_provider
from neocompute.providers.modal import QUOTA_NAME, ModalProvider
from neocompute.runtime import modal_entry

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path("/opt/eval-lab")
SANA_RUNTIME = Path("/opt/sana-runtime")
NODE_VERSION = "22.14.0"
APP = "eval-lab"
TIMEOUT = 900

ProfileName = Literal["pruning-t4", "sana-cpu", "sana-t4"]
SANA_VARIANTS = ("v0-baseline", "v1-opt", "v2-capture", "v3-fp16-capture")


@dataclass(frozen=True)
class ModalProfile:
    name: ProfileName
    module: Literal["eval_lab", "eval_lab.sana"]
    output_file: Literal["pruning.eval", "sana.eval"]
    gpu: str | None
    cpu: float
    memory: int
    hard_cap: bool
    fixed_args: tuple[str, ...]
    node_packages: tuple[str, ...] = ()
    apt_packages: tuple[str, ...] = ()

    @property
    def offer_name(self) -> str:
        return self.gpu or "cpu"

    @property
    def nc_resources(self) -> dict:
        return {
            "gpu": self.gpu,
            "cpu": self.cpu,
            "memory": self.memory,
            "timeout": TIMEOUT,
        }


PROFILES: dict[ProfileName, ModalProfile] = {
    "pruning-t4": ModalProfile(
        name="pruning-t4",
        module="eval_lab",
        output_file="pruning.eval",
        gpu="T4",
        cpu=2,
        memory=8,
        hard_cap=False,
        fixed_args=("--device", "cuda"),
    ),
    "sana-cpu": ModalProfile(
        name="sana-cpu",
        module="eval_lab.sana",
        output_file="sana.eval",
        gpu=None,
        cpu=0.125,
        memory=2,
        hard_cap=True,
        fixed_args=("--backend", "wasm"),
        node_packages=("onnxruntime-web@1.31.1",),
    ),
    "sana-t4": ModalProfile(
        name="sana-t4",
        module="eval_lab.sana",
        output_file="sana.eval",
        gpu="T4",
        cpu=2,
        memory=8,
        hard_cap=True,
        fixed_args=("--backend", "webgpu-vulkan"),
        node_packages=("onnxruntime-web@1.31.1", "webgpu@0.6.2"),
        apt_packages=("libvulkan1", "libegl1", "libx11-6", "libxext6", "libglvnd0"),
    ),
}


def current_profile() -> ModalProfile:
    raw = os.environ.get("EVAL_LAB_PROFILE", "pruning-t4")
    if raw not in PROFILES:
        raise SystemExit(
            f"Unknown EVAL_LAB_PROFILE={raw!r}; expected {', '.join(PROFILES)}"
        )
    return PROFILES[raw]


class EphemeralModal(ModalProvider):
    """Keep NeoCompute's scheduling and calls, bypass its persistent app and store."""

    function: modal.Function
    target_offer: str = "T4"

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
        target = self.target_offer
        assert target in ("T4", "cpu"), f"Unsupported offer target: {target}"
        eligible: list[ComputeOffer] = []
        for offer in await super().offers():
            if offer.name != target:
                continue
            if offer.cpu_price_per_hour <= 0 or offer.memory_price_per_gb_hour <= 0:
                continue
            if target != "cpu" and (
                offer.price_per_hour is None or offer.price_per_hour <= 0
            ):
                continue
            eligible.append(offer)
        return eligible


def evaluate(
    args: list[str],
    module: str = "eval_lab",
    output_file: str = "pruning.eval",
    fixed_args: tuple[str, ...] = ("--device", "cuda"),
    has_node_runtime: bool = False,
) -> tuple[str, bytes]:
    """Serialized by value. Only the Modal runtime supplies service credentials."""
    with TemporaryDirectory() as tmp:
        env = os.environ.copy()
        if ca := env.pop("EVAL_LAB_PG_CA", None):
            path = Path(tmp) / "root.crt"
            path.write_text(ca)
            env["PGSSLROOTCERT"] = str(path)
        if has_node_runtime:
            env["EVAL_LAB_NODE_MODULES"] = str(SANA_RUNTIME / "node_modules")
        logs = Path(tmp) / "logs"
        subprocess.run(
            [
                PROJECT / ".venv/bin/python",
                "-m",
                module,
                *fixed_args,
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
        return run.name, (run / output_file).read_bytes()


def job_inputs(profile: ModalProfile | None = None) -> tuple[list[str], dict[str, str]]:
    active = profile or current_profile()
    store = os.environ.get("EVAL_LAB_STORE", "r2://eval-lab")
    if not re.fullmatch("r2://[a-z0-9][a-z0-9-]{1,61}[a-z0-9]", store):
        raise SystemExit("EVAL_LAB_STORE must be r2://bucket")
    args = ["--store", store]
    if active.module == "eval_lab.sana":
        variant = os.environ.get("EVAL_LAB_VARIANT", "v0-baseline")
        if variant not in SANA_VARIANTS:
            raise SystemExit(
                f"Unknown EVAL_LAB_VARIANT={variant!r}; expected {', '.join(SANA_VARIANTS)}"
            )
        args.extend(["--variant", variant])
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


def worker_image(profile: ModalProfile) -> modal.Image:
    base = (
        modal.Image.from_registry("debian:trixie-slim", add_python="3.12")
        if profile.gpu is not None and profile.node_packages
        else modal.Image.debian_slim(python_version="3.12")
    )
    image = base.pip_install(
        "uv==0.13.6",
        f"neocompute=={version('neocompute')}",
        f"cloudpickle=={version('cloudpickle')}",
    )
    if profile.node_packages:
        apt = ("ca-certificates", "curl", "xz-utils", *profile.apt_packages)
        pkgs = " ".join(profile.node_packages)
        node_url = (
            f"https://nodejs.org/dist/v{NODE_VERSION}/"
            f"node-v{NODE_VERSION}-linux-x64.tar.xz"
        )
        image = image.apt_install(*apt).run_commands(
            f"curl -fsSL {node_url} | tar -xJ -C /usr/local --strip-components=1",
            f"mkdir -p {SANA_RUNTIME} && cd {SANA_RUNTIME} && npm install --no-save {pkgs}",
        )
        if profile.gpu is not None:
            egl_vendor = (
                '{"file_format_version":"1.0.0","ICD":'
                '{"library_path":"libEGL_nvidia.so.0"}}'
            )
            image = image.env({"NVIDIA_DRIVER_CAPABILITIES": "all"}).run_commands(
                "mkdir -p /usr/share/glvnd/egl_vendor.d"
                f" && printf '%s\\n' '{egl_vendor}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json"
            )
    return image.add_local_file(
        ROOT / "dist/eval-lab.zip", "/tmp/eval-lab.zip", copy=True
    ).run_commands(
        f"python -m zipfile -e /tmp/eval-lab.zip {PROJECT}"
        f" && cd {PROJECT} && uv sync --frozen --no-dev"
    )


def checked_provider(state: Path, profile: ModalProfile) -> EphemeralModal:
    EphemeralModal.target_offer = profile.offer_name
    register_provider("modal", EphemeralModal)
    nc.configure(provider="modal", state_dir=state, free_only=True, max_attempts=1)
    plan = nc.plan(provider="modal", **profile.nc_resources)
    if not any(q.name == QUOTA_NAME and q.source == "provider" for q in plan.quotas):
        raise SystemExit("Cannot verify Modal billing; refusing to launch.")
    if len(plan.candidates) != 1 or not plan.candidates[0].quota:
        raise SystemExit(
            f"No eligible credit-backed {profile.offer_name}: {plan.explain()}"
        )
    candidate = plan.candidates[0]
    print(candidate.describe(), flush=True)
    assert isinstance(candidate.provider, EphemeralModal)
    return candidate.provider


def launch() -> None:
    if os.environ.get("CREDITS_CONFIRMED") != "yes":
        raise SystemExit("Check the Modal spend limit and set CREDITS_CONFIRMED=yes")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Modal worker serialization requires Python 3.12")
    profile = current_profile()
    args, secrets = job_inputs(profile)
    state = ROOT / "logs/.neocompute-modal"
    state.mkdir(parents=True, exist_ok=True)
    app = modal.App(APP)
    job = nc.App(APP, provider="modal").function(**profile.nc_resources)(evaluate)
    cpu = (profile.cpu, profile.cpu) if profile.hard_cap else profile.cpu
    memory = (
        (profile.memory * 1024, profile.memory * 1024)
        if profile.hard_cap
        else profile.memory * 1024
    )

    # Serialize admission through reservation, not through execution.
    with (state / "admission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provider = checked_provider(state, profile)
        provider.function = app.function(
            image=worker_image(profile),
            gpu=profile.gpu,
            cpu=cpu,
            memory=memory,
            timeout=TIMEOUT,
            max_containers=1,
            retries=0,
            secrets=[modal.Secret.from_dict(secrets)],
            serialized=True,
            include_source=False,
            name="run",
        )(modal_entry.run)
        with modal.enable_output(), app.run():
            call = job.spawn(
                args,
                profile.module,
                profile.output_file,
                profile.fixed_args,
                bool(profile.node_packages),
            )
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                digest, data = call.get(timeout=TIMEOUT + 120)
            except (TimeoutError, KeyboardInterrupt):
                call.cancel()
                raise

    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Unexpected manifest SHA-256 from worker")
    output = ROOT / "logs/modal" / digest / profile.output_file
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
        profile = current_profile()
        modal.Workspace.from_context().hydrate()
        print("Modal workspace authenticated with repo .env.")
        with TemporaryDirectory() as tmp:
            checked_provider(Path(tmp), profile)
    elif sys.argv[1:] == ["launch"]:
        launch()
    else:
        raise SystemExit("Expected check or launch")
