# Scheduler bake-off

**Decision: trial NeoCompute as an executor, not as the spending authority.**
Keep Inspect's shard format and merge command. Do not enable unattended cloud
failover on the strength of either scheduler's free-tier estimates.

Run from the repository root with `gh`, `git`, `uv` and Bash:

```sh
bash experiments/schedulers/run.sh
```

The first run downloads the pinned repositories and Python dependencies. Jobs
run on local CPUs with an isolated home and no inherited cloud credentials.
The runner prints a new `dist/bakeoff-…` directory each time. It retains the
per-sample Inspect logs, merged `neo.eval` and `free.eval`, scheduler state and
checkpoint. The harness pins NeoCompute 0.1.0 for local parallel runs.
The comparison uses the source revisions below for both schedulers.

## What we observed

Tested [NeoCompute at 8ffa598](https://github.com/MannanB/NeoCompute/tree/8ffa59859fec724b67731bd1225b6e9ee3f84a5b)
and [Freesky at ebce971](https://github.com/christianderrico/Freesky/tree/ebce971d98cf40ce10acf29ae5369f2f4545f261).
The script checks the experiment, not whether an engine is safe to deploy.

- **Parallel evals:** both ran two overlapping dispatches, each with three
  pruning cases. Inspect merged all six IDs once per engine. Pruned accuracies
  matched. NeoCompute used `map`; Freesky needed a thread pool. Concurrent CPU
  timings are not benchmark results.
- **Lost worker:** NeoCompute restored step 2 on a second local provider after
  the first process exited abruptly. This required a shared storage directory.
  Freesky restarted at 0 when we simulated losing the result archive after the
  worker wrote step 2. Its planned segment handoff worked in upstream tests.
  These are different failure injections testing each native recovery path.
- **Runtime estimate:** with $0.50 of simulated credit at $1/hour, both admitted
  a 10-minute job and rejected a 60-minute one. Freesky also admitted a job
  estimated at 10 minutes but allowed to run for 60. NeoCompute used the timeout.
- **Concurrent reservations:** two simultaneous 20-minute requests could use
  $0.67 against $0.50. Both were admitted in the observed run. NeoCompute's
  second request was blocked when the first reservation was visible before
  planning the second. The race is timing-dependent; run output shows the
  observed exposure, not an actual charge.
- **Accounting:** NeoCompute fell back to local usage and still offered compute
  after a simulated billing timeout. Freesky's concurrent completion writes
  collided on `state.json.tmp`; the probe serializes ledger writes only.

## Local mitigation

`reservations.py` repeats the contention test with two SQLite connections
against one simulated pool. A single conditional insert admits just one
34-cent request, rejects a duplicate attempt, and leaves 16 cents usable.
An unknown budget admits nothing. This is a standalone proof; it does not
yet guard the launchers, discover credits or reconcile actual charges.

## Before live use

1. Admit work through one transactional check per shared budget. Reserve the
   worst-case cost before dispatch, including retries and overhead. Refuse
   unknown balances or prices. Require a provider-enforced cap for zero spend.
2. Let workers run concurrently **after** admission. Reconcile interrupted
   jobs before releasing their reservations. Require a new budget decision
   for failover, not an invisible library retry.
3. Test live recovery with a small, bounded workload and verified storage.
   The [provider documentation](https://github.com/MannanB/NeoCompute/blob/8ffa59859fec724b67731bd1225b6e9ee3f84a5b/docs/providers.md)
   excludes writable checkpoints on Kaggle and requires paid units on Colab.
   Keep Kaggle work independently repeatable and free Colab user-initiated.

This does not verify GPU execution, checkpoint portability through R2, actual
provider balances or live cloud interruption handling.
