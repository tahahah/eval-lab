import fcntl
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp

import neocompute as nc
from inspect_ai import eval
from inspect_ai.log import EvalLog, merge_eval_log_shards

from .manifest import CASES, LOCK, MODEL, digest, verify
from .pruning import locked_task
from .shared import checked_log, publish_case, publish_inputs, read_case, sync_cases
from .store import LocalStore, R2Store, open_store
from .tracking import Tracking, track

NO_TRACKING = Tracking()


def pending_cases(run: Path) -> list[int]:
    return [
        index for index, case in enumerate(CASES) if read_case(run, index, case) is None
    ]


def evaluate(
    run: Path, slot: int, location: str | None, sync: Callable[[], None] | None
) -> None:
    store = open_store(location) if location is not None else None
    config = verify(run)
    task = locked_task(run, config["device"])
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
        if store is not None:
            publish_case(store, run, case, path)
        # Only complete attempts enter Inspect's merge set. A late worker
        # cannot replace an already published, non-empty directory.
        attempt.rename(run / "pruning.shards" / str(index))
        print(f"Saved {case}", flush=True)
        if sync is not None:
            sync()


def execute(
    run: Path, location: str | None = None, tracking: Tracking = NO_TRACKING
) -> EvalLog:
    with (run / LOCK).open() as lock, ExitStack() as resources:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = verify(run)
        (run / "pruning.shards").mkdir(exist_ok=True)
        print(f"Run: {run}", flush=True)
        bucket = None
        if location is not None:
            store = open_store(location)
            if isinstance(store, LocalStore):
                location = str(store.root)
            elif isinstance(store, R2Store):
                bucket = store.bucket
            pending_cases(run)  # Never export unchecked local results.
            publish_inputs(run, store)
            sync_cases(run, store)
        pending = pending_cases(run)
        print(f"Remaining: {len(pending)}/{len(CASES)}", flush=True)
        sync = resources.enter_context(track(run, tracking, bucket))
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
                    evaluate(run, slot, location, None)

            slots = sorted({index % 2 for index in pending})
            if sync is None:
                worker.map(slots, max_concurrency=2)
            else:
                # Keep both clients in the controller, never in a serialized job.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    job = pool.submit(worker.map, slots, max_concurrency=2)
                    for _ in range(130):
                        done, _pending = wait([job], timeout=1)
                        sync()
                        if done:
                            break
                    job.result(timeout=0)
        elif pending:
            evaluate(run, 0, location, sync)

        if pending_cases(run):
            raise RuntimeError("Incomplete evaluation; resume before merging")
        output = run / "pruning.eval"
        merge_eval_log_shards(
            str(output), locked_task(run, config["device"]), sample_ids=list(CASES)
        )
        return checked_log(output, run, list(CASES))
