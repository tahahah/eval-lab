from pathlib import Path
from typing import Literal

import torch
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from .benchmark import SEED, benchmark, train
from .manifest import CASES, hardware, verify


@solver
def measure(device: str, run_dir: str | None) -> Solver:
    torch.set_num_threads(1)
    if run_dir is None:
        weights, x, y = train()
    else:
        run = Path(run_dir)
        if verify(run)["device"] != device:
            raise ValueError("Device does not match the locked run")
        weights = torch.load(run / "weights.pt", weights_only=True, map_location="cpu")
        x, y = torch.load(run / "dataset.pt", weights_only=True, map_location="cpu")
    reference = tuple(w.to(device) for w in weights)
    inputs, labels = x.to(device), y.to(device)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        result = benchmark(
            reference,
            inputs,
            labels,
            state.metadata["percent"],
            state.metadata["batch"],
        )
        state.store.set("measurements", result)
        return state

    return solve


@scorer(metrics={"*": [mean()]})
def performance() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=state.store.get("measurements"))

    return score


@task
def pruning(device: Literal["cpu", "cuda"] = "cpu", run_dir: str | None = None) -> Task:
    machine = hardware(device)
    return Task(
        dataset=[
            Sample(
                id=case,
                input=f"Prune {percent}% per layer; time batch size {batch}.",
                metadata={"percent": percent, "batch": batch},
            )
            for case, (percent, batch) in CASES.items()
        ],
        solver=measure(device, run_dir),
        scorer=performance(),
        metadata={
            "device": device,
            "hardware": machine,
            "manifest_sha256": Path(run_dir).name if run_dir else None,
            "torch": str(torch.__version__),
            "dtype": "float32",
            "seed": SEED,
        },
    )
