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

Inspect writes a `.eval` log under `logs/`, flushing after each sample. The runner
serializes cases to avoid timing concurrent workloads. To repeat one case:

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

Both paths execute the same locked package with `--device cuda` and fail if no
GPU is available. `make bundle` packages **committed** source and dependency
files, not local credentials, `.git`, logs or the virtual environment.

### Interactive Colab

1. Run `make colab` locally.
2. In [Colab](https://colab.research.google.com/), upload `compute/colab.ipynb`,
   select a free GPU runtime and run the first code cell. Upload `dist/eval-lab.zip`
   when prompted. No GitHub token is needed.
3. Run the second cell and authorize Drive for checkpoint storage in
   `MyDrive/eval-lab/logs`. Disconnect the runtime when finished.

[Free Colab](https://research.google.com/colaboratory/faq.html) has variable GPU
availability and no guaranteed monthly quota. It requires interactive use; it is
not an unattended SkyPilot worker.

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
can lose recently buffered volume writes. Rerun missing sample IDs as needed.

## Extending the harness

`src/eval_lab/benchmark.py` contains the experiment. `pruning.py` defines
Inspect samples, solver and scorer. Register another task by exporting it from
`src/eval_lab/__init__.py`, following the package pattern from the
[Inspect evals template](https://github.com/Generality-Labs/inspect-evals-template).
