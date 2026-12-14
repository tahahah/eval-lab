# eval-lab

An [Inspect AI](https://inspect.aisi.org.uk/) harness for comparing inference
implementations. The first task asks whether unstructured weight pruning improves
latency without sacrificing accuracy. It defaults to offline execution after installation;
`mockllm/model` is an Inspect placeholder, not a model call.

## Local

Install [uv](https://docs.astral.sh/uv/) and run from the repository root:

```sh
make local
make test
uv run inspect view
```

For local credentials, run `make secrets` in a private terminal. Input is
hidden and each nonempty answer updates the Git-ignored `.env` immediately.
The file is plaintext with owner-only permissions. Press Enter to skip a
field or keep its value. Load it explicitly for commands that need it:

```sh
uv run --locked --env-file .env python -m eval_lab --wandb --supabase
```

Only enable services you have configured. The file itself is never bundled.
The Modal launcher passes selected values as runtime secrets (see below).
See the Supabase migration instructions below before use.

`make local` trains once and prints a run directory under `logs/`. The directory
name is the SHA-256 of `experiment.lock.json`. That manifest pins the reference
weights, ordered test tensors and labels, case IDs, training and timing settings,
device, runtime versions, source files and dependency lock. Keep the directory
intact. The default is one worker so latency measurements do not compete.

```sh
# Exercise two local CPU workers (smoke test, not a latency benchmark).
uv run --locked python -m eval_lab --workers 2

# After interruption, pass the directory printed by the original run.
uv run --locked python -m eval_lab --resume "logs/<manifest-sha256>"
```

Each case publishes a checksummed Inspect log under `pruning.shards/` only
after scoring succeeds. Resume verifies the inputs and completed cases, skips
them and retries missing cases. Only a full set of six distinct IDs becomes
`pruning.eval`. A partial attempt outside the shard directory is ignored.
If a checksum or the environment changes, restore the original files and
environment or start a new run. The short reference fit must finish before a
run is resumable; these are evaluation checkpoints, not optimizer checkpoints.

The two-worker path uses [NeoCompute](https://github.com/MannanB/NeoCompute)
with local subprocesses, local storage and one attempt per dispatch. The
controller requires macOS or Linux and a filesystem supporting locks and atomic
directory renames. If a worker is still finishing after the controller exits,
let it finish before resuming. There is no automatic cloud failover.
See the [scheduler comparison](experiments/schedulers/README.md)
for the budget and recovery tests.

For an exploratory case **without** a locked run, use Inspect directly:

```sh
uv run inspect eval eval_lab/pruning --model mockllm/model --sample-id p80-b64 \
  --max-samples 1 --log-buffer 1
```

## Recover on another machine

Use `--store` to publish the inputs and each completed case as the run proceeds.
Try the handoff locally with two independent working directories:

```sh
STORE="$PWD/dist/shared"
uv run --locked python -m eval_lab --store "$STORE" --log-dir logs/first
# Copy the final directory name from "Run:" (64 hex characters).
RUN_ID="<manifest-sha256>"
uv run --locked python -m eval_lab --store "$STORE" --restore "$RUN_ID" --log-dir logs/second
```

`--restore` requires a fresh destination. It loads the original tensors, checks
the source, runtime and device against the manifest, and runs only missing cases.
Keep the same checkout and hardware type; a CPU run cannot turn into a GPU run.
If the local directory survived, use `--resume "logs/first/$RUN_ID" --store "$STORE"`.
Pass `--store` each time; omitting it keeps `--resume` local. Stop the old
controller first. Concurrent conflicting results are rejected, not overwritten.

For Cloudflare R2, use `--store r2://your-private-bucket` on both machines.
Supply `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` through
the runtime's secret manager, with read/write access to that bucket only.
Use a trusted bucket: checksums detect damage, not malicious writers.
No bucket is provisioned and [R2 operations and storage can incur charges](https://developers.cloudflare.com/r2/pricing/).
The directory backend needs atomic hard links; use a separate directory from the logs.

The store holds two content-addressed inputs shared across identical runs, one
manifest per run, and one checksummed object per successful case. The merged log,
failed attempts and NeoCompute state stay local. This is for small eval artifacts
that fit in memory, not large training checkpoints. There is no automatic deletion.

## Optional tracking

`--wandb` and `--supabase` are independent. Neither runs by default. The
controller reports verified cases, including those recovered by `--resume` or
`--restore`. The manifest SHA-256 identifies the same run in both services.
Keep the same W&B entity/project and Supabase database across machines.

```sh
# Try W&B locally without credentials or uploads.
WANDB_MODE=offline uv run --locked python -m eval_lab --wandb

# After configuring both services, backfill or continue a locked run.
uv run --locked python -m eval_lab --resume "logs/<manifest-sha256>" --wandb --supabase
```

For a shared run, include the original `--store` too. Tracking failures do
not invalidate saved cases. Fix the connection and repeat the resume command;
verified cases are reported without benchmarking them again. Only run one
controller at a time. For packaged GPU scripts, opt in via `EVAL_LAB_WANDB=1`
and/or `EVAL_LAB_SUPABASE=1` in the remote runtime. Inject credentials there
through a secret manager, not source files, command arguments or notebooks.

### Weights & Biases

Set `WANDB_ENTITY` and `WANDB_API_KEY` for online tracking. `WANDB_PROJECT`
defaults to `eval-lab`. The controller sends the locked settings and one step
per case, including sparsity, batch size, accuracy, latency and speedup.
Parallel results wait for earlier cases so online resume can continue at the
next W&B history step. Offline mode writes a new session under the run's
`wandb/` directory each time; it doesn't resume online history. Weights,
datasets and raw Inspect logs are not uploaded as W&B artifacts.

### Supabase Postgres

1. Apply [the migration](supabase/migrations/20261213000000_eval_lab.sql)
   once as database owner in the intended project. Keep the `eval_lab` schema
   outside the exposed Data API schemas.
2. Create a dedicated, non-owner login and grant it `eval_lab_writer`. The
   migration creates this role without a login. Do not use the project owner's
   credentials or a service-role API key in the harness.
3. Supply the login's [Postgres connection URI](https://supabase.com/docs/guides/database/connecting-to-postgres)
   as `SUPABASE_DB_URL`. Set `PGSSLROOTCERT` to the trusted CA file for that
   endpoint. Connections use `verify-full` and disable prepared statements for
   transaction pooler compatibility.

`eval_lab.runs` records settings, status, progress timestamps and the R2 bucket
when present. `eval_lab.cases` stores each verified log checksum and its metrics
once per run and case. A hard kill can leave status `running` until resume.
This registry does not store tensor data, schedule jobs or enforce budgets.

## What counts as a speedup?

The fixture trains a bias-free `64 → 512 → 512 → 10` ReLU classifier on the
digits dataset bundled with scikit-learn. It uses a seeded, stratified 75/25 split
and ten epochs of CPU training. Each case starts from the same unpruned weights.
We remove the smallest absolute weights independently in each layer at 70%, 80%
and 90%, without fine-tuning. We time batches of 1 and 64.

- **Dense**: original weights, dense multiplication.
- **Masked**: pruned weights, still using dense multiplication.
- **CSR**: identical pruned weights in compressed sparse row format, using
  `torch.sparse.mm`. Logits must match masked execution on the test set and timed batch.

`speedup` is dense latency divided by CSR latency; `speedup_vs_masked` isolates
the change of implementation. Values above 1 mean CSR won. Read individual cases,
not an average across batch sizes. Compare held-out accuracy before accepting a win.

Times are median FP32 forward-pass wall times over 30 interleaved trials after
six warmups, with one CPU thread and CUDA synchronization after each GPU pass.
They include activations and dispatch, but exclude training, pruning, conversion,
input transfer and data loading. This is a small network, not evidence of LLM
or production serving performance.

## GPU runs

All providers execute the same locked package with `--device cuda`; there is no
CPU or paid-provider fallback. NeoCompute schedules Modal jobs through Modal's
Python SDK. Kaggle, Lightning AI and Colab use their own submission tools.
`CREDITS_CONFIRMED=yes` is a manual check, not a spending cap.

`make bundle` packages **committed** source and dependency files, excluding
credentials, `.git`, logs and the virtual environment. `make gpu-script` embeds
that archive in `dist/gpu.py` for hosts that accept a single Python file.
These scripts need Internet access to install dependencies, not GitHub access.
For `dist/gpu.py` and the packaged Kaggle script, set `EVAL_LAB_STORE` in the
**remote runtime** to an absolute shared path or R2 URI. Set `EVAL_LAB_RESTORE`
to the manifest digest only on the replacement worker. Shared runs stream output
so you can record the run ID before completion. These scripts do not forward
local credentials. For the Colab notebook, pass `--store` and optionally
`--restore` to the `python -m eval_lab` command directly.

### Colab

Google's [official CLI](https://github.com/googlecolab/google-colab-cli) can
request a T4 and run the script without manually uploading a notebook.
[Free GPU availability](https://research.google.com/colaboratory/faq.html) varies.
Check your account first: a T4 can consume paid units if you have them.

```sh
make gpu-script
uvx --from google-colab-cli==0.8.1 colab usage
uvx --from google-colab-cli==0.8.1 colab run --gpu T4 --timeout 1100 dist/gpu.py
```

`colab run` releases the VM on completion. This is for console results; logs
on the VM disappear at teardown. To keep per-sample checkpoints on Drive:

1. Run `make colab` locally.
2. In [Colab](https://colab.research.google.com/), upload `compute/colab.ipynb`,
   select a free GPU runtime and run the first code cell. Upload `dist/eval-lab.zip`
   when prompted. No GitHub token is needed.
3. Run the second cell and authorize Drive for checkpoint storage in
   `MyDrive/eval-lab/logs`. Disconnect the runtime when finished.

### Kaggle

Check your account's GPU quota and Internet access first. The
[Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md)
creates or updates a **private** script named `eval-lab-pruning`. Each push
requests `NvidiaTeslaT4` and sets a 20-minute runtime limit. Only one GPU
is used even if the allocation contains two.

```sh
uvx --python 3.12 --with six kaggle@2.2.5 auth login
export KAGGLE_USER=your_kaggle_slug
make kaggle CREDITS_CONFIRMED=yes
uvx --python 3.12 --with six kaggle@2.2.5 kernels status "$KAGGLE_USER/eval-lab-pruning"
uvx --python 3.12 --with six kaggle@2.2.5 kernels output "$KAGGLE_USER/eval-lab-pruning" -p logs/kaggle
```

Download after the run completes. Inspect flushes each sample under
`/kaggle/working/logs`, but Kaggle may not publish interrupted-run outputs.

### Lightning AI

The [free plan](https://lightning.ai/pricing) includes a CPU Studio, **not**
guaranteed GPU credits. Check any promotional credits and billing settings
before submitting. Use an existing, running Studio with Python and pip.

```sh
brew install lightning-ai/tap/lightning  # macOS, if not installed
lightning login
make lightning TEAMSPACE=owner/teamspace STUDIO=studio-name CREDITS_CONFIRMED=yes
```

This uploads a uniquely named copy of `dist/gpu.py` to the Studio, then submits
a fresh snapshot as a single-attempt T4 job with a 1,100-second command limit.
Follow the printed job link. The Studio itself is not stopped. Inspect writes
to [job artifacts](https://lightning.ai/docs/platform/inference/batch-jobs/job-outputs);
replace `JOB_NAME` with the printed name to retrieve them:

```sh
lightning cp lit://owner/teamspace/jobs/JOB_NAME/logs logs/lightning
```

### Modal via NeoCompute

Use `make secrets` to add `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` and the three
R2 credentials to this checkout's `.env`. The Modal client ignores shell tokens
and the CLI profile. Only R2 and explicitly enabled tracking credentials go to
the worker as ephemeral Modal secrets. A local `PGSSLROOTCERT` file is sent as
parsed CA certificates, not as a path.

```sh
make modal-check  # Read-only workspace, billing and T4 eligibility check.
```

**Check the credit balance and set a workspace spend limit before launching.**
NeoCompute uses live rates and usage against an assumed
[Starter allowance](https://modal.com/pricing) of $30/month. It rejects missing
billing data and jobs whose 15-minute estimate exceeds remaining credits.
Launch also accounts for local reservations under `logs/.neocompute-modal/`.
These estimates cannot enforce zero spend: billing can lag, other machines
can submit jobs, and builds, startup and preemptions can add cost.

```sh
make modal CREDITS_CONFIRMED=yes
# Or enable both trackers for a new run:
make modal CREDITS_CONFIRMED=yes EVAL_LAB_WANDB=1 EVAL_LAB_SUPABASE=1

# After interruption, use the digest from "Run:" and the same tracking flags:
make modal CREDITS_CONFIRMED=yes EVAL_LAB_RESTORE="<manifest-sha256>"
```

Each launch uses one T4, one NeoCompute attempt and a non-detached Modal app.
Keep the command running. There is no persistent app, results volume or cluster
to manage. The worker publishes inputs and each verified case to `r2://eval-lab`
(override with `EVAL_LAB_STORE=r2://your-private-bucket`). Record the digest
printed during execution. Restore uses a fresh worker and the same bucket,
source, Python version and GPU model; it skips verified cases. No automatic
provider failover occurs. The merged Inspect log comes back to
`logs/modal/<manifest-sha256>/pruning.eval`; that directory is not a full
`--resume` checkpoint.

## Extending the harness

`src/eval_lab/benchmark.py` contains the experiment. `pruning.py` defines
Inspect samples, solver and scorer. Register another task by exporting it from
`src/eval_lab/__init__.py`, following the package pattern from the
[Inspect evals template](https://github.com/Generality-Labs/inspect-evals-template).
