import fcntl
from pathlib import Path
from shutil import copytree
from unittest.mock import patch

import pytest
from neocompute.config import get_config, reset_config

from eval_lab import manifest, runner
from eval_lab.manifest import CASES, LOCK, create_run
from eval_lab.runner import execute, pending_cases


def test_resume_only_unpublished_cases(tmp_path: Path) -> None:
    run = create_run(tmp_path, "cpu", 1)
    original = runner.eval
    seen = []

    def interrupt_after_two(*args, **kwargs):
        if len(seen) == 2:
            (Path(kwargs["log_dir"]) / "partial.eval").write_bytes(b"incomplete")
            raise InterruptedError
        seen.extend(kwargs["sample_id"])
        return original(*args, **kwargs)

    with (
        patch.object(runner, "eval", interrupt_after_two),
        pytest.raises(InterruptedError),
    ):
        execute(run)
    assert seen == list(CASES)[:2]
    assert pending_cases(run) == [2, 3, 4, 5]
    assert not (run / "pruning.eval").exists()

    with (
        patch("eval_lab.pruning.train", side_effect=AssertionError("retrained")),
        patch.object(runner, "eval", wraps=original) as evaluate,
    ):
        result = execute(run)
        assert sorted(sample.id for sample in result.samples) == sorted(CASES)
        assert result.eval.metadata["manifest_sha256"] == run.name
        assert evaluate.call_count == 4
        output = run / "pruning.eval"
        modified = output.stat().st_mtime_ns
        execute(run)
        assert evaluate.call_count == 4
        assert output.stat().st_mtime_ns == modified

    (first,) = (run / "pruning.shards/0").glob("*.eval")
    first.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Checksum mismatch: p70-b1"):
        execute(run)


def test_parallel_is_local_and_rejects_foreign_shard(tmp_path, monkeypatch):
    monkeypatch.setenv("NEOCOMPUTE_PROVIDER", "modal")
    monkeypatch.setenv("NEOCOMPUTE_HOME", "s3://unused-bucket")
    reset_config()
    run = create_run(tmp_path, "cpu", 2)
    result = execute(run)
    assert get_config().provider == "local"
    assert get_config().storage == str(run / ".neo/home")
    reset_config()
    assert len(list((run / ".neo/local/jobs").iterdir())) == 2
    assert sorted(sample.id for sample in result.samples) == sorted(CASES)
    assert result.eval.metadata["workers"] == 2

    other = create_run(tmp_path, "cpu", 2)
    copytree(run / "pruning.shards/0", other / "pruning.shards/0")
    with pytest.raises(ValueError, match="Unexpected run or samples"):
        execute(other)


@pytest.mark.parametrize("name", [LOCK, "weights.pt", "dataset.pt"])
def test_reject_modified_inputs(tmp_path, name):
    run = create_run(tmp_path, "cpu", 1)
    (run / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="(?i)checksum mismatch"):
        execute(run)


def test_reject_config_drift_and_concurrent_controller(tmp_path, monkeypatch):
    run = create_run(tmp_path, "cpu", 1)
    with (run / LOCK).open() as active:
        fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            execute(run)
    monkeypatch.setattr(manifest, "TRIALS", 1)
    with pytest.raises(ValueError, match="settings"):
        execute(run)
    with pytest.raises(ValueError, match="CPU smoke"):
        create_run(tmp_path, "cuda", 2)
