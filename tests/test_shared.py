import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from inspect_ai.log import read_eval_log

from eval_lab import runner
from eval_lab.__main__ import main
from eval_lab.manifest import CASES, LOCK, create_run
from eval_lab.runner import execute
from eval_lab.shared import publish_case, publish_inputs, restore
from eval_lab.store import LocalStore


def interrupt(store, run, case, path):
    publish_case(store, run, case, path)
    if case == "p70-b64":
        os.kill(os.getpid(), signal.SIGKILL)


if __name__ == "__main__":
    with patch.object(runner, "publish_case", interrupt):
        main()


def test_handoff_after_worker_loss(tmp_path, monkeypatch):
    location = tmp_path / "shared"
    with TemporaryDirectory(dir=tmp_path) as first:
        # Stop between the second shared write and its local rename.
        child = subprocess.run(
            [sys.executable, __file__, "--store", str(location)],
            check=False,
            cwd=first,
            timeout=60,
            capture_output=True,
            text=True,
        )
        assert child.returncode == -signal.SIGKILL, child.stderr
        (remote,) = (location / "runs").iterdir()
        assert {p.name for p in remote.iterdir()} == {LOCK, "p70-b1", "p70-b64"}
        assert remote.name in child.stdout

    assert not Path(first).exists()
    monkeypatch.chdir(tmp_path)
    with (
        patch("eval_lab.manifest.train", side_effect=AssertionError("retrained")),
        patch("eval_lab.pruning.train", side_effect=AssertionError("retrained")),
        patch.object(runner, "eval", wraps=runner.eval) as evaluate,
    ):
        run = restore(tmp_path / "replacement", remote.name, LocalStore(location))
        result = execute(run, str(location))
        assert [c.kwargs["sample_id"][0] for c in evaluate.call_args_list] == list(
            CASES
        )[2:]
        assert sorted(s.id for s in result.samples) == sorted(CASES)
        assert result.eval.task_args_passed["run_id"] == run.name
        assert result.plan.steps[0].params_passed["run_id"] == run.name

    objects = {p: p.stat().st_mtime_ns for p in location.rglob("*") if p.is_file()}
    assert len(objects) == 9
    replay = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval_lab",
            "--store",
            str(location),
            "--restore",
            run.name,
        ],
        check=True,
        timeout=60,
        capture_output=True,
        text=True,
    )
    assert "Remaining: 0/6" in replay.stdout
    merged = read_eval_log(str(tmp_path / "logs" / run.name / "pruning.eval"))
    assert sorted(s.id for s in merged.samples) == sorted(CASES)
    assert objects == {
        p: p.stat().st_mtime_ns for p in location.rglob("*") if p.is_file()
    }


def test_bad_inputs_are_not_installed(tmp_path):
    store = LocalStore(tmp_path / "objects")
    run = create_run(tmp_path / "first", "cpu", 1)
    root = tmp_path / "next"
    with pytest.raises(ValueError, match="SHA-256"):
        restore(root, "../invalid", store)
    with pytest.raises(FileNotFoundError, match="manifest"):
        restore(root, run.name, store)
    publish_inputs(run, store)
    blob = next((store.root / "inputs").iterdir())
    blob.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        restore(root, run.name, store)
    assert not (root / run.name).exists()


def test_interrupted_upload_and_invalid_case(tmp_path):
    store = LocalStore(tmp_path / "objects")
    run = create_run(tmp_path / "logs", "cpu", 1)
    with (
        patch.object(runner, "publish_case", side_effect=TimeoutError),
        pytest.raises(TimeoutError),
    ):
        execute(run, str(store.root))
    assert not list((run / "pruning.shards").iterdir())
    assert not (run / "pruning.eval").exists()
    store.put(f"runs/{run.name}/p70-b1", b"damaged")
    with (
        patch.object(runner, "eval", side_effect=AssertionError("computed")),
        pytest.raises(ValueError, match="Shared checksum mismatch"),
    ):
        execute(run, str(store.root))
