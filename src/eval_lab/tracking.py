"""Controller-only projections of verified Inspect checkpoints."""

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import wandb

from .manifest import CASES, read_manifest
from .registry import registry
from .shared import read_case


@dataclass(frozen=True)
class Tracking:
    wandb: bool = False
    supabase: bool = False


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


@contextmanager
def track(
    run: Path, targets: Tracking, bucket: str | None
) -> Iterator[Callable[[], None] | None]:
    if not targets.wandb and not targets.supabase:
        yield None
        return

    config = read_manifest(run)["settings"]
    with ExitStack() as stack:
        record = history = None
        if targets.supabase:
            record = stack.enter_context(registry(run.name, config, bucket))
        if targets.wandb:
            history = stack.enter_context(start_wandb(run, config))

        completed = {}

        def sync() -> None:
            for index, case in enumerate(CASES):
                if case in completed:
                    continue
                result = read_case(run, index, case)
                if result is None:
                    continue
                checksum, metrics = result
                if record is not None:
                    record(case, checksum, metrics)
                completed[case] = metrics

            if history is None:
                return
            # Workers may finish out of order. Never advance past a gap:
            # W&B resumes from the next contiguous history step.
            for index, (case, (percent, batch)) in enumerate(CASES.items()):
                if index < history.step:
                    if case not in completed:
                        raise ValueError(f"Missing checkpoint for logged case: {case}")
                    continue
                if case not in completed:
                    break
                history.log(
                    {
                        "case": case,
                        "sparsity": percent,
                        "batch": batch,
                        **completed[case],
                    },
                    step=index,
                    commit=True,
                )

        sync()
        yield sync
