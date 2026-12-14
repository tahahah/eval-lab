import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import psycopg
from psycopg.types.json import Jsonb


@contextmanager
def registry(
    run_id: str, config: dict, bucket: str | None
) -> Iterator[Callable[[str, str, dict], None]]:
    url = os.environ.get("SUPABASE_DB_URL")
    if not url:
        raise ValueError("Missing SUPABASE_DB_URL")

    with psycopg.connect(
        url,
        sslmode="verify-full",
        connect_timeout=10,
        prepare_threshold=None,
        autocommit=True,
    ) as db:
        started = db.execute(
            """
            INSERT INTO eval_lab.runs AS r (run_id, config, bucket, status)
            VALUES (%s, %s, %s, 'running')
            ON CONFLICT (run_id) DO UPDATE SET
                status = CASE WHEN r.status = 'succeeded' THEN r.status ELSE 'running' END,
                bucket = coalesce(excluded.bucket, r.bucket),
                updated_at = now()
            WHERE r.config = excluded.config
            """,
            (run_id, Jsonb(config), bucket),
        )
        if not started.rowcount:
            raise ValueError(f"Conflicting run settings: {run_id}")

        def record(case: str, checksum: str, metrics: dict) -> None:
            if case not in config["sample_ids"]:
                raise ValueError(f"Unexpected case: {case}")
            row = (run_id, case, checksum, Jsonb(metrics))
            with db.transaction():
                db.execute(
                    """
                    INSERT INTO eval_lab.cases (run_id, case_id, checksum, metrics)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (run_id, case_id) DO NOTHING
                    """,
                    row,
                )
                # A separate statement sees the winning row after a concurrent insert.
                progress = db.execute(
                    """
                    UPDATE eval_lab.runs AS r SET updated_at = now()
                    FROM eval_lab.cases AS c
                    WHERE r.run_id = c.run_id AND c.run_id = %s AND c.case_id = %s
                      AND c.checksum = %s AND c.metrics = %s
                    """,
                    row,
                )
                if not progress.rowcount:
                    raise ValueError(f"Conflicting results: {case}")

        status = "failed"
        try:
            yield record
            status = "succeeded"
        finally:
            db.execute(
                """
                UPDATE eval_lab.runs SET status = %s, updated_at = now()
                WHERE run_id = %s AND status <> 'succeeded'
                """,
                (status, run_id),
            )
