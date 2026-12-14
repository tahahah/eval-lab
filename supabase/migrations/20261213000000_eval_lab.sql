-- Apply once as the database owner. Keep eval_lab out of the exposed API schemas.
create role eval_lab_writer nologin;
create schema eval_lab;
revoke all on schema eval_lab from public;

create table eval_lab.runs (
    run_id text primary key check (run_id ~ '^[0-9a-f]{64}$'),
    config jsonb not null,
    bucket text check (bucket ~ '^[a-z0-9][a-z0-9-]{1,61}[a-z0-9]$'),
    status text not null check (status in ('running', 'succeeded', 'failed')),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now()
);

create table eval_lab.cases (
    run_id text references eval_lab.runs (run_id),
    case_id text,
    checksum text not null check (checksum ~ '^[0-9a-f]{64}$'),
    metrics jsonb not null,
    created_at timestamptz not null default now(),
    primary key (run_id, case_id)
);

-- Grant eval_lab_writer to a dedicated login separately.
grant usage on schema eval_lab to eval_lab_writer;
grant select (run_id, config, bucket, status), insert (run_id, config, bucket, status),
    update (bucket, status, updated_at) on eval_lab.runs to eval_lab_writer;
grant select (run_id, case_id, checksum, metrics), insert (run_id, case_id, checksum, metrics)
    on eval_lab.cases to eval_lab_writer;
