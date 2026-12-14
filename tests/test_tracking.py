from unittest.mock import patch

import pytest

from eval_lab import runner, tracking
from eval_lab.manifest import CASES, create_run
from eval_lab.runner import execute
from eval_lab.tracking import Tracking, track


@pytest.fixture
def history(monkeypatch):
    monkeypatch.setenv("WANDB_MODE", "online")
    monkeypatch.setenv("WANDB_API_KEY", "test-only")
    monkeypatch.setenv("WANDB_ENTITY", "example")
    with patch.object(tracking.wandb, "init") as init:
        run = init.return_value.__enter__.return_value
        run.step = 0

        def log(data, *, step, commit):
            assert step == run.step and commit
            assert data["case"] == list(CASES)[step]
            run.step += 1

        run.log.side_effect = log
        yield init, run


def test_default_run_and_backfill_have_no_implicit_clients(tmp_path, history):
    init, wb = history
    run = create_run(tmp_path, "cpu", 1)
    with patch.object(tracking, "registry") as db:
        execute(run)
        init.assert_not_called()
        db.assert_not_called()

        with patch.object(runner, "eval", side_effect=AssertionError("reran case")):
            execute(run, tracking=Tracking(supabase=True))
            record = db.return_value.__enter__.return_value
            assert [c.args[0] for c in record.call_args_list] == list(CASES)
            init.assert_not_called()

            wb.step = 2
            execute(run, tracking=Tracking(wandb=True))
            assert db.call_count == 1
            assert init.call_args.kwargs["id"] == run.name
            assert init.call_args.kwargs["resume"] == "allow"
            assert [c.kwargs["step"] for c in wb.log.call_args_list] == [2, 3, 4, 5]
            assert wb.log.call_args.args[0]["pruned_accuracy"] > 0
            execute(run, tracking=Tracking(wandb=True))
            assert wb.log.call_count == 4


def test_tracking_failure_leaves_case_resumable(tmp_path, history):
    _, wb = history
    run = create_run(tmp_path, "cpu", 1)
    targets = Tracking(wandb=True, supabase=True)
    with patch.object(tracking, "registry") as db:
        record = db.return_value.__enter__.return_value
        record.side_effect = TimeoutError("unavailable")
        with pytest.raises(TimeoutError, match="unavailable"):
            execute(run, tracking=targets)
        assert runner.pending_cases(run) == [1, 2, 3, 4, 5]
        wb.log.assert_not_called()
        record.side_effect = None
        with patch.object(runner, "eval", wraps=runner.eval) as evaluate:
            execute(run, tracking=targets)
        assert evaluate.call_count == 5
        assert record.call_args_list[0] == record.call_args_list[1]
        assert wb.step == 6


def test_parallel_steps_wait_for_gaps(tmp_path, history):
    _, wb = history
    run = create_run(tmp_path, "cpu", 2)
    available = {1, 3}

    def read(run, index, case):
        if index in available:
            return "b" * 64, {"speedup": 0.5}
        return None

    with (
        patch.object(tracking, "read_case", read),
        patch.object(tracking, "registry") as db,
        track(run, Tracking(wandb=True, supabase=True), "results") as sync,
    ):
        assert db.call_args.args[2] == "results"
        record = db.return_value.__enter__.return_value
        assert record.call_count == 2
        wb.log.assert_not_called()
        available.add(0)
        sync()
        assert wb.step == 2
        available.update([2, 4, 5])
        sync()
        sync()
        assert wb.step == record.call_count == 6


def test_online_requires_explicit_credentials(tmp_path, history, monkeypatch):
    init, _ = history
    monkeypatch.delenv("WANDB_API_KEY")
    with pytest.raises(ValueError, match="WANDB_API_KEY"):
        tracking.start_wandb(tmp_path, {})
    init.assert_not_called()
