"""Inspect AI harness for the full Sana + PixelShuffle WebGPU/WASM pipeline."""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import re
import subprocess
from contextlib import ExitStack
from contextvars import ContextVar
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Literal, get_args
from uuid import uuid4

import wandb
from inspect_ai import Task, eval, task
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, merge_eval_log_shards
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from .manifest import LOCK, MODEL, ROOT, digest
from .registry import registry
from .shared import checked_log, publish_case
from .store import LocalStore, R2Store, open_store
from .tracking import Tracking

Backend = Literal["wasm", "webgpu-metal", "webgpu-vulkan"]
Variant = Literal["v0-baseline", "v1-opt", "v2-capture", "v3-fp16-capture"]
Case = Literal["parity", "fps"]

BACKENDS: tuple[Backend, ...] = get_args(Backend)
VARIANTS: tuple[Variant, ...] = get_args(Variant)
CASES: tuple[Case, ...] = get_args(Case)
BENCH = Path(__file__).with_name("sana_bench.mjs")
ASSETS_FILE = Path(__file__).with_name("sana_assets.json")
WARMUP_AND_FRAMES: dict[Backend, tuple[int, int]] = {
    "wasm": (2, 5),
    "webgpu-metal": (5, 20),
    "webgpu-vulkan": (5, 20),
}
METRIC_KEYS: tuple[str, ...] = (
    "latent_max_err",
    "latent_mae",
    "rgb_max_err_vs_baseline",
    "rgb_psnr_vs_baseline_db",
    "rgb_psnr_vs_viewer_db",
    "rgb_mae_vs_viewer",
    "distinct_actions",
    "quality_pass",
    "e2e_fps",
    "e2e_median_fps",
    "e2e_median_ms",
    "e2e_p95_ms",
    "step_median_ms",
    "decoder_median_ms",
    "rgba_median_ms",
    "warmup_frames",
    "timed_frames",
)

_assets_dir = ContextVar[Path]("sana_assets_dir")
_node_modules = ContextVar[Path]("sana_node_modules")


def resolve_node_modules() -> Path:
    candidates = [
        os.environ.get("EVAL_LAB_NODE_MODULES"),
        "/opt/sana-runtime/node_modules",
        str(ROOT / "node_modules"),
        str(ROOT.parent / "sana-fork/web/node_modules"),
    ]
    for raw in candidates:
        if raw and (Path(raw) / "onnxruntime-web/package.json").is_file():
            return Path(raw).resolve()
    raise FileNotFoundError("onnxruntime-web not found; set EVAL_LAB_NODE_MODULES")


def pinned_assets() -> dict[str, dict[str, int | str]]:
    data = json.loads(ASSETS_FILE.read_text())
    assert isinstance(data, dict) and data, "Empty sana_assets.json"
    return data


def node_version() -> str:
    out = subprocess.run(
        ["node", "--version"], check=True, capture_output=True, text=True, timeout=10
    )
    return out.stdout.strip()


def ort_version(node_modules: Path) -> str:
    pkg = json.loads((node_modules / "onnxruntime-web/package.json").read_text())
    return str(pkg["version"])


def settings(backend: Backend, variant: Variant, node_modules: Path) -> dict:
    assert backend in BACKENDS, f"Unknown backend: {backend}"
    assert variant in VARIANTS, f"Unknown variant: {variant}"
    warmup, frames = WARMUP_AND_FRAMES[backend]
    source = sorted(
        p
        for p in (ROOT / "src/eval_lab").iterdir()
        if p.name in ("sana.py", "sana_bench.mjs", "sana_assets.json")
    )
    source.extend(
        ROOT / name for name in ("pyproject.toml", "uv.lock", ".python-version")
    )
    return {
        "task": "eval_lab/sana",
        "model": MODEL,
        "sample_ids": list(CASES),
        "backend": backend,
        "variant": variant,
        "hardware": platform.platform(),
        "cpu_count": os.cpu_count(),
        "warmup_frames": warmup,
        "timed_frames": frames,
        "node": node_version(),
        "ort_web": ort_version(node_modules),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("inspect-ai", "neocompute")},
        "assets": pinned_assets(),
        "source": {str(path.relative_to(ROOT)): digest(path) for path in source},
    }


def ensure_assets(cache: Path, store: LocalStore | R2Store) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    for name, meta in pinned_assets().items():
        expected = str(meta["sha256"])
        size = int(meta["bytes"])
        dest = cache / name
        if dest.is_file() and dest.stat().st_size == size and digest(dest) == expected:
            continue
        blob = store.get(f"inputs/{expected}")
        if blob is None:
            raise FileNotFoundError(
                f"Missing pinned asset in store: {name} ({expected})"
            )
        assert len(blob) == size, f"Size mismatch for {name}"
        assert hashlib.sha256(blob).hexdigest() == expected, (
            f"SHA-256 mismatch for {name}"
        )
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        tmp.write_bytes(blob)
        tmp.replace(dest)
    return cache


def create_run(
    root: Path, backend: Backend, variant: Variant, node_modules: Path
) -> Path:
    config = settings(backend, variant, node_modules)
    run = root.resolve() / uuid4().hex
    run.mkdir(parents=True)
    manifest = {"run_id": run.name, "settings": config}
    (run / LOCK).write_text(json.dumps(manifest, indent=2) + "\n")
    return run.rename(run.with_name(digest(run / LOCK)))


def read_manifest(run: Path, node_modules: Path) -> dict:
    assert digest(run / LOCK) == run.name, "Run manifest checksum mismatch"
    manifest = json.loads((run / LOCK).read_text())
    config = manifest["settings"]
    expected = settings(config["backend"], config["variant"], node_modules)
    if config != expected:
        raise ValueError("Run settings, assets, source or environment changed")
    return manifest


def restore_run(
    root: Path, run_id: str, store: LocalStore | R2Store, node_modules: Path
) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", run_id):
        raise ValueError("Expected a manifest SHA-256")
    dest = root.resolve() / run_id
    if dest.exists():
        raise FileExistsError(f"Destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        run = Path(tmp) / run_id
        run.mkdir()
        lock = store.get(f"runs/{run_id}/{LOCK}")
        if lock is None:
            raise FileNotFoundError(f"No shared manifest: {run_id}")
        (run / LOCK).write_bytes(lock)
        read_manifest(run, node_modules)
        return run.rename(dest)


def read_shard(run: Path, index: int, case: Case) -> tuple[str, dict] | None:
    shard = run / "sana.shards" / str(index)
    if not shard.exists():
        return None
    (path,) = shard.glob("*.eval")
    checksum = digest(path)
    assert checksum == (shard / "sha256").read_text(), f"Checksum mismatch: {case}"
    (sample,) = checked_log(path, run, [case]).samples
    metrics = {
        k: v for k, v in sample.scores["performance"].value.items() if v is not None
    }
    return checksum, metrics


def sync_shards(run: Path, store: LocalStore | R2Store) -> None:
    for index, case in enumerate(CASES):
        shard = run / "sana.shards" / str(index)
        obj = store.get(f"runs/{run.name}/{case}")
        if obj is None:
            if shard.exists():
                (path,) = shard.glob("*.eval")
                publish_case(store, run, case, path)
            continue
        checksum, data = obj[:32], obj[32:]
        assert hashlib.sha256(data).digest() == checksum, (
            f"Shared checksum mismatch: {case}"
        )
        if shard.exists():
            assert (shard / "sha256").read_text() == checksum.hex(), (
                f"Conflicting results: {case}"
            )
            continue
        with TemporaryDirectory(dir=run) as tmp:
            attempt = Path(tmp)
            path = attempt / f"{case}.eval"
            path.write_bytes(data)
            checked_log(path, run, [case])
            (attempt / "sha256").write_text(checksum.hex())
            attempt.rename(shard)


def run_node_case(
    case: Case, backend: Backend, variant: Variant, assets: Path, node_modules: Path
) -> dict[str, float]:
    warmup, frames = WARMUP_AND_FRAMES[backend]
    env = os.environ.copy()
    env["EVAL_LAB_NODE_MODULES"] = str(node_modules)
    proc = subprocess.run(
        [
            "node",
            str(BENCH),
            case,
            backend,
            variant,
            str(assets),
            str(warmup),
            str(frames),
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=540,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"sana_bench.mjs failed (rc={proc.returncode}): {detail}")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    assert lines, f"No output from sana_bench.mjs: {proc.stderr}"
    metrics = json.loads(lines[-1])
    assert isinstance(metrics, dict) and metrics, "Expected JSON metrics dict"
    return metrics


@solver
def measure_sana(backend: Backend, variant: Variant) -> Solver:
    assets = _assets_dir.get()
    node_modules = _node_modules.get()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        case = state.metadata["case"]
        assert case in CASES, f"Unknown case: {case}"
        state.store.set(
            "measurements",
            run_node_case(case, backend, variant, assets, node_modules),
        )
        return state

    return solve


@scorer(metrics={"*": [mean()]})
def performance() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        measured = state.store.get("measurements")
        unknown = set(measured) - set(METRIC_KEYS)
        assert not unknown, f"Unexpected metric keys: {sorted(unknown)}"
        return Score(value={key: measured.get(key) for key in METRIC_KEYS})

    return score


@task
def sana(
    backend: Backend = "wasm",
    variant: Variant = "v0-baseline",
    run_id: str | None = None,
) -> Task:
    return Task(
        dataset=[
            Sample(
                id=case,
                input=f"Sana + PixelShuffle {variant} on {backend}: {case}",
                metadata={"case": case, "backend": backend, "variant": variant},
            )
            for case in CASES
        ],
        solver=measure_sana(backend, variant),
        scorer=performance(),
        metadata={
            "task": "eval_lab/sana",
            "backend": backend,
            "variant": variant,
            "hardware": platform.platform(),
            "manifest_sha256": run_id,
        },
    )


def start_wandb(run: Path, config: dict) -> wandb.Run:
    mode = os.environ.get("WANDB_MODE", "online")
    if mode not in ("online", "offline"):
        raise ValueError("Set WANDB_MODE to online or offline")
    if mode == "online":
        for key in ("WANDB_ENTITY", "WANDB_API_KEY"):
            if not os.environ.get(key):
                raise ValueError(f"Missing {key}")
    return wandb.init(
        dir=str(run),
        id=run.name,
        name=f"{config['variant']}-{config['backend']}-{run.name[:8]}",
        group=f"sana-{config['backend']}",
        tags=["sana", config["backend"], config["variant"]],
        project=os.environ.get("WANDB_PROJECT", "eval-lab"),
        entity=os.environ.get("WANDB_ENTITY"),
        mode=mode,
        resume="allow" if mode == "online" else None,
        config=config,
        settings=wandb.Settings(
            console="off",
            disable_code=True,
            disable_git=True,
            x_disable_meta=True,
            x_disable_stats=True,
            init_timeout=30,
            x_graphql_retry_max=2,
            x_file_stream_retry_max=2,
            x_file_transfer_retry_max=2,
        ),
    )


def execute(
    run: Path,
    store_location: str,
    tracking: Tracking,
    assets_cache: Path,
    node_modules: Path,
) -> EvalLog:
    store = open_store(store_location)
    bucket = store.bucket if isinstance(store, R2Store) else None
    with (run / LOCK).open() as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = read_manifest(run, node_modules)["settings"]
        (run / "sana.shards").mkdir(exist_ok=True)
        print(f"Run: {run}", flush=True)
        print(
            f"Variant: {config['variant']}  Backend: {config['backend']}",
            flush=True,
        )

        lock_key = f"runs/{run.name}/{LOCK}"
        lock_bytes = (run / LOCK).read_bytes()
        existing = store.get(lock_key)
        if existing is None:
            store.put(lock_key, lock_bytes)
        else:
            assert existing == lock_bytes, "Conflicting shared manifest"

        sync_shards(run, store)
        assets = ensure_assets(assets_cache, store)

        record = history = None
        if tracking.supabase:
            record = resources.enter_context(registry(run.name, config, bucket))
        if tracking.wandb:
            history = resources.enter_context(start_wandb(run, config))

        completed: dict[str, dict] = {}

        def sync_tracking() -> None:
            for index, case in enumerate(CASES):
                if case in completed:
                    continue
                found = read_shard(run, index, case)
                if found is None:
                    continue
                checksum, metrics = found
                if record is not None:
                    record(case, checksum, metrics)
                completed[case] = metrics
            if history is None:
                return
            for index, case in enumerate(CASES):
                if index < history.step:
                    assert case in completed, f"Missing logged case: {case}"
                    continue
                if case not in completed:
                    break
                history.log(
                    {
                        "case": case,
                        "variant": config["variant"],
                        "backend": config["backend"],
                        **completed[case],
                    },
                    step=index,
                    commit=True,
                )

        sync_tracking()
        pending = [
            (index, case)
            for index, case in enumerate(CASES)
            if read_shard(run, index, case) is None
        ]
        print(f"Remaining: {len(pending)}/{len(CASES)}", flush=True)

        t_assets = _assets_dir.set(assets)
        t_nm = _node_modules.set(node_modules)
        try:
            task_obj = sana(config["backend"], config["variant"], run.name)
            for index, case in pending:
                attempt = Path(mkdtemp(dir=run, prefix=f".{case}-"))
                (log,) = eval(
                    task_obj,
                    model=MODEL,
                    sample_id=[case],
                    max_samples=1,
                    log_dir=str(attempt),
                    log_buffer=1,
                    display="none",
                )
                path = Path(log.location)
                checked_log(path, run, [case])
                (attempt / "sha256").write_text(digest(path))
                publish_case(store, run, case, path)
                attempt.rename(run / "sana.shards" / str(index))
                print(f"Saved {case}", flush=True)
                sync_tracking()
        finally:
            _assets_dir.reset(t_assets)
            _node_modules.reset(t_nm)

        output = run / "sana.eval"
        t_assets = _assets_dir.set(assets)
        t_nm = _node_modules.set(node_modules)
        try:
            merge_eval_log_shards(
                str(output),
                sana(config["backend"], config["variant"], run.name),
                sample_ids=list(CASES),
            )
        finally:
            _assets_dir.reset(t_assets)
            _node_modules.reset(t_nm)

        merged = checked_log(output, run, list(CASES))
        if history is not None:
            summary = {}
            for sample in merged.samples:
                summary.update(
                    {
                        k: v
                        for k, v in sample.scores["performance"].value.items()
                        if v is not None
                    }
                )
            history.summary.update(summary)
        return merged


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Sana + PixelShuffle full WebGPU/WASM pipeline"
    )
    parser.add_argument("--backend", choices=BACKENDS, default="wasm")
    parser.add_argument("--variant", choices=VARIANTS, default="v0-baseline")
    parser.add_argument("--store", required=True, help="Shared dir or r2://bucket")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/sana"))
    parser.add_argument("--assets-cache", type=Path, default=Path("logs/.sana-assets"))
    parser.add_argument("--restore", help="Manifest SHA-256 from the shared store")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--supabase", action="store_true")
    args = parser.parse_args()

    node_modules = resolve_node_modules()
    if args.restore is not None:
        run = restore_run(
            args.log_dir, args.restore, open_store(args.store), node_modules
        )
    else:
        run = create_run(args.log_dir, args.backend, args.variant, node_modules)

    merged = execute(
        run,
        args.store,
        Tracking(wandb=args.wandb, supabase=args.supabase),
        args.assets_cache,
        node_modules,
    )
    print(f"Inspect log: {merged.location}")
    for sample in merged.samples:
        vals = {
            k: v for k, v in sample.scores["performance"].value.items() if v is not None
        }
        print(f"{sample.id:8}  {json.dumps(vals, sort_keys=True)}")


if __name__ == "__main__":
    main()
