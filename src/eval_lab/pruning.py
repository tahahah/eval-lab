import platform
from typing import Literal

import torch
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from .benchmark import BATCHES, SEED, SPARSITIES, benchmark, train


@solver
def measure(device: str) -> Solver:
    torch.set_num_threads(1)
    weights, x, y = train()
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
def pruning(device: Literal["cpu", "cuda"] = "cpu") -> Task:
    assert device in ("cpu", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime.")
    return Task(
        dataset=[
            Sample(
                id=f"p{percent}-b{batch}",
                input=f"Prune {percent}% per layer; time batch size {batch}.",
                metadata={"percent": percent, "batch": batch},
            )
            for percent in SPARSITIES
            for batch in BATCHES
        ],
        solver=measure(device),
        scorer=performance(),
        metadata={
            "device": device,
            "hardware": torch.cuda.get_device_name()
            if device == "cuda"
            else platform.platform(),
            "torch": str(torch.__version__),
            "dtype": "float32",
            "seed": SEED,
        },
    )
