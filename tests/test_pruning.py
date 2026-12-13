from pathlib import Path

import pytest
import torch
from inspect_ai import eval
from inspect_ai.log import read_eval_log

from eval_lab import pruning
from eval_lab.benchmark import BATCHES, SPARSITIES, prune


@pytest.mark.parametrize("percent", SPARSITIES)
def test_pruning_preserves_largest_magnitudes(percent: int) -> None:
    weights = torch.arange(1, 101, dtype=torch.float32).reshape(10, 10)
    weights[:, ::2] *= -1
    original = weights.clone()
    masked = prune(weights, percent)
    assert torch.equal(weights, original)
    assert torch.equal(masked, weights * (weights.abs() > percent))


def test_pruning_breaks_ties_without_overpruning() -> None:
    assert prune(torch.ones(10, 10), 80).count_nonzero() == 20


def test_offline_sweep(tmp_path: Path) -> None:
    (run,) = eval(
        pruning(),
        model="mockllm/model",
        max_samples=1,
        log_buffer=1,
        log_dir=str(tmp_path),
        display="none",
    )
    log = read_eval_log(run.location)
    assert log.status == "success", log.error
    assert {s.id for s in log.samples} == {
        f"p{p}-b{b}" for p in SPARSITIES for b in BATCHES
    }
    for sample in log.samples:
        scores = sample.scores["performance"].value
        assert 0.9 < scores["dense_accuracy"] <= 1
        assert 0 <= scores["pruned_accuracy"] <= 1
        assert scores["csr_ms"] > 0
        assert scores["speedup"] == pytest.approx(scores["dense_ms"] / scores["csr_ms"])
        assert scores["speedup_vs_masked"] == pytest.approx(
            scores["masked_ms"] / scores["csr_ms"]
        )
