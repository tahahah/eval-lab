import fcntl
from pathlib import Path
from tempfile import mkdtemp

import neocompute as nc
from inspect_ai import eval
from inspect_ai.log import EvalLog, merge_eval_log_shards, read_eval_log

from .manifest import CASES, LOCK, MODEL, digest, verify
from .pruning import pruning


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


def pending_cases(run: Path) -> list[int]:
    pending = []
    for index, case in enumerate(CASES):
        shard = run / "pruning.shards" / str(index)
        if not shard.exists():
            pending.append(index)
            continue
        (path,) = shard.glob("*.eval")
        if digest(path) != (shard / "sha256").read_text():
            raise ValueError(f"Checksum mismatch: {case}")
        checked_log(path, run, [case])
    return pending


def evaluate(run: Path, slot: int) -> None:
    config = verify(run)
    task = pruning(config["device"], str(run))
    for index in pending_cases(run):
        if index % config["workers"] != slot:
            continue
        case = config["sample_ids"][index]
        attempt = Path(mkdtemp(dir=run, prefix=f".{case}-"))
        (log,) = eval(
            task,
            model=MODEL,
            sample_id=[case],
            metadata={"workers": config["workers"]},
            max_samples=1,
            log_dir=str(attempt),
            log_buffer=1,
            display="none",
        )
        path = Path(log.location)
        checked_log(path, run, [case])
        (attempt / "sha256").write_text(digest(path))
        # Only complete attempts enter Inspect's merge set. A late worker
        # cannot replace an already published, non-empty directory.
        attempt.rename(run / "pruning.shards" / str(index))
        print(f"Saved {case}", flush=True)


def execute(run: Path) -> EvalLog:
    with (run / LOCK).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = verify(run)
        (run / "pruning.shards").mkdir(exist_ok=True)
        pending = pending_cases(run)
        print(f"Run: {run}\nRemaining: {len(pending)}/{len(CASES)}", flush=True)
        if config["workers"] == 2:
            print("Parallel smoke test: do not use these timings for speedup claims.")
        if pending and config["workers"] == 2:
            nc.configure(
                provider="local",
                auto_providers=["local"],
                providers={"local": {"mode": "subprocess"}},
                free_only=True,
                state_dir=run / ".neo",
                storage=str(run / ".neo/home"),
                storage_options={},
                poll_interval=0.1,
            )

            @nc.App("pruning").function(provider="local", timeout=120, max_attempts=1)
            def worker(slot: int) -> None:
                # Local jobs can outlive the controller. Keep the same ownership
                # on resume and recheck completed cases after taking the lock.
                with (run / f".worker-{slot}").open("a") as lease:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    evaluate(run, slot)

            worker.map(sorted({index % 2 for index in pending}), max_concurrency=2)
        elif pending:
            evaluate(run, 0)

        if pending_cases(run):
            raise RuntimeError("Incomplete evaluation; resume before merging")
        output = run / "pruning.eval"
        merge_eval_log_shards(
            str(output), pruning(config["device"], str(run)), sample_ids=list(CASES)
        )
        return checked_log(output, run, list(CASES))
