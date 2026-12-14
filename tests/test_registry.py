from unittest.mock import Mock, patch

import pytest
from psycopg.types.json import Jsonb

from eval_lab.registry import registry

RUN = "a" * 64
CHECKSUM = "b" * 64
CONFIG = {"sample_ids": ["p0-b1"]}
METRICS = {"accuracy": 0.94}


@pytest.fixture
def connection(monkeypatch):
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://example.invalid/db")
    with patch("eval_lab.registry.psycopg.connect") as connect:
        db = connect.return_value.__enter__.return_value
        db.execute.return_value.rowcount = 1
        yield connect, db


def test_missing_url_never_connects(connection, monkeypatch):
    connect, _ = connection
    monkeypatch.delenv("SUPABASE_DB_URL")
    with (
        pytest.raises(ValueError, match="SUPABASE_DB_URL"),
        registry(RUN, CONFIG, None),
    ):
        pytest.fail("Missing URL accepted")
    connect.assert_not_called()


def test_checkpoints_and_identical_replay(connection):
    connect, db = connection
    with registry(RUN, CONFIG, "results") as record:
        connect.assert_called_once_with(
            "postgresql://example.invalid/db",
            sslmode="verify-full",
            connect_timeout=10,
            prepare_threshold=None,
            autocommit=True,
        )
        sql, (run, config, bucket) = db.execute.call_args.args
        assert "WHEN r.status = 'succeeded'" in sql
        assert (run, config.obj, bucket) == (RUN, CONFIG, "results")

        for attempt in (1, 2):
            record("p0-b1", CHECKSUM, METRICS)
            assert db.transaction.return_value.__exit__.call_count == attempt
            insert, progress = db.execute.call_args_list[-2:]
            assert "ON CONFLICT (run_id, case_id) DO NOTHING" in insert.args[0]
            run, case, checksum, metrics = insert.args[1]
            assert isinstance(metrics, Jsonb)
            assert (run, case, checksum) == (RUN, "p0-b1", CHECKSUM)
            assert metrics.obj == METRICS
            assert "c.checksum = %s AND c.metrics = %s" in progress.args[0]
            assert progress.args[1] == insert.args[1]

    assert db.execute.call_args.args[1] == ("succeeded", RUN)


def test_failed_merge_preserves_checkpoint(connection):
    _, db = connection
    with (
        pytest.raises(RuntimeError, match="merge"),
        registry(RUN, CONFIG, None) as record,
    ):
        record("p0-b1", CHECKSUM, METRICS)
        raise RuntimeError("merge failed")
    db.transaction.return_value.__exit__.assert_called_once_with(None, None, None)
    sql, params = db.execute.call_args.args
    assert "status <> 'succeeded'" in sql
    assert params == ("failed", RUN)


def test_conflicting_result_rolls_back_and_fails_run(connection):
    _, db = connection
    with (
        pytest.raises(ValueError, match="Conflicting results: p0-b1"),
        registry(RUN, CONFIG, None) as record,
    ):
        db.execute.side_effect = [Mock(rowcount=0), Mock(rowcount=0), Mock()]
        record("p0-b1", CHECKSUM, METRICS)
    assert db.transaction.return_value.__exit__.call_args.args[0] is ValueError
    assert db.execute.call_args.args[1] == ("failed", RUN)
