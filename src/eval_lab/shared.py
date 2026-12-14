"""Portable, immutable snapshots of the small pruning evaluation."""

import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from inspect_ai.log import EvalLog, read_eval_log

from .manifest import CASES, INPUTS, LOCK, digest, read_manifest, verify
from .store import LocalStore, R2Store

Store = LocalStore | R2Store


def checked_log(path: Path, run: Path, ids: list[str]) -> EvalLog:
    log = read_eval_log(str(path))
    if log.status != "success":
        raise RuntimeError(log.error.message if log.error else log.status)
    if (
        not log.eval.metadata
        or log.eval.metadata.get("manifest_sha256") != run.name
        or sorted(sample.id for sample in log.samples) != sorted(ids)
        or any(
            sample.error or not sample.scores or "performance" not in sample.scores
            for sample in log.samples
        )
    ):
        raise ValueError(f"Unexpected run or samples: {path}")
    return log


def read_case(run: Path, index: int, case: str) -> tuple[str, dict] | None:
    shard = run / "pruning.shards" / str(index)
    if not shard.exists():
        return None
    (path,) = shard.glob("*.eval")
    checksum = digest(path)
    if checksum != (shard / "sha256").read_text():
        raise ValueError(f"Checksum mismatch: {case}")
    (sample,) = checked_log(path, run, [case]).samples
    return checksum, sample.scores["performance"].value


def restore(root: Path, run_id: str, store: Store) -> Path:
    if not re.fullmatch("[0-9a-f]{64}", run_id):
        raise ValueError("Expected a manifest SHA-256")
    dest = root.resolve() / run_id
    if dest.exists():
        raise FileExistsError(f"Use --resume {dest} --store ... or a fresh --log-dir")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        run = Path(tmp) / run_id
        run.mkdir()
        lock = store.get(f"runs/{run_id}/{LOCK}")
        if lock is None:
            raise FileNotFoundError(f"No shared manifest: {run_id}")
        (run / LOCK).write_bytes(lock)
        manifest = read_manifest(run)
        for name in INPUTS:
            data = store.get(f"inputs/{manifest[name]}")
            if data is None:
                raise FileNotFoundError(f"Missing shared input: {name}")
            (run / name).write_bytes(data)
        verify(run)
        return run.rename(dest)


def publish_inputs(run: Path, store: Store) -> None:
    manifest = read_manifest(run)
    keys = {name: f"inputs/{manifest[name]}" for name in INPUTS}
    # The lock is the commit point. Never publish it before both inputs.
    keys[LOCK] = f"runs/{run.name}/{LOCK}"
    for name, key in keys.items():
        data = (run / name).read_bytes()
        existing = store.get(key)
        if existing is None:
            store.put(key, data)
        elif existing != data:
            raise ValueError(f"Conflicting shared input: {name}")


def publish_case(store: Store, run: Path, case: str, path: Path) -> None:
    # A single conditional write commits both the digest and the Inspect bytes.
    data = path.read_bytes()
    store.put(f"runs/{run.name}/{case}", hashlib.sha256(data).digest() + data)


def sync_cases(run: Path, store: Store) -> None:
    for index, case in enumerate(CASES):
        shard = run / "pruning.shards" / str(index)
        obj = store.get(f"runs/{run.name}/{case}")
        if obj is None:
            if shard.exists():
                (path,) = shard.glob("*.eval")
                publish_case(store, run, case, path)
            continue
        checksum, data = obj[:32], obj[32:]
        if hashlib.sha256(data).digest() != checksum:
            raise ValueError(f"Shared checksum mismatch: {case}")
        if shard.exists():
            if (shard / "sha256").read_text() != checksum.hex():
                raise ValueError(f"Conflicting results: {case}")
            continue
        with TemporaryDirectory(dir=run) as tmp:
            attempt = Path(tmp)
            path = attempt / f"{case}.eval"
            path.write_bytes(data)
            checked_log(path, run, [case])
            (attempt / "sha256").write_text(checksum.hex())
            attempt.rename(shard)
