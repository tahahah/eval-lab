# eval-lab

An [Inspect AI](https://inspect.aisi.org.uk/) harness for comparing inference
implementations. The first task asks whether unstructured weight pruning improves
latency without sacrificing accuracy. It runs offline after dependency installation;
`mockllm/model` is an Inspect placeholder, not a model call.

## Local

Install [uv](https://docs.astral.sh/uv/) and run from the repository root:

```sh
make local
make test
uv run inspect view
```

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
let it finish before resuming. There is no automatic cloud failover or shared
remote store. See the [scheduler comparison](experiments/schedulers/README.md)
for the budget and recovery tests.

For an exploratory case **without** a locked run, use Inspect directly:

```sh
uv run inspect eval eval_lab/pruning --model mockllm/model --sample-id p80-b64 \
  --max-samples 1 --log-buffer 1
```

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
CPU or paid-provider fallback. Modal uses SkyPilot. Kaggle, Lightning AI and
Colab use their own submission tools. `CREDITS_CONFIRMED=yes` is a manual check,
not an account balance lookup or a spending cap.

`make bundle` packages **committed** source and dependency files, excluding
credentials, `.git`, logs and the virtual environment. `make gpu-script` embeds
that archive in `dist/gpu.py` for hosts that accept a single Python file.
These scripts need Internet access to install dependencies, not GitHub access.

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

### Modal via SkyPilot

[Modal Starter](https://modal.com/pricing) lists $30/month of compute credit.
Overages can be billed. **Check your remaining credit and set a workspace spend
limit before launching.** The Make target requires confirmation but does not
query your balance or guarantee zero spend.

One-time setup in the intended Modal workspace:

```sh
uv sync --locked --group sky
uv run --group sky modal token new
uv run --group sky sky check modal
uv run --group sky modal volume create eval-lab-results
uv run --group sky sky volumes apply --name eval-lab-results --infra modal --type modal-volume --use-existing
```

The `sky` group pins a [SkyPilot build with Modal support](https://docs.skypilot.co/en/latest/getting-started/installation.html#modal).
The task requests one preemptible T4, caps the package sync and eval command at
15 minutes, and uses `--down` after the job. The timeout is not a billing cap.
If provisioning or file sync fails, check `uv run --group sky sky status`
and tear down any remaining cluster with `uv run --group sky sky down eval-lab-modal`.

```sh
make modal CREDITS_CONFIRMED=yes
uv run --group sky modal volume get eval-lab-results / logs/modal
```

The volume is mounted at `/results` and synced on job exit. An abrupt preemption
can lose recently buffered volume writes. The launchers start a fresh run;
`--resume` requires the saved directory and matching runtime.

## Extending the harness

`src/eval_lab/benchmark.py` contains the experiment. `pruning.py` defines
Inspect samples, solver and scorer. Register another task by exporting it from
`src/eval_lab/__init__.py`, following the package pattern from the
[Inspect evals template](https://github.com/Generality-Labs/inspect-evals-template).
