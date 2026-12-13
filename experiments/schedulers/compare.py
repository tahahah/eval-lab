"""Opt-in, local-only comparison. Run from the repo root; see README.md."""

import asyncio
import os
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp
from threading import Barrier, Lock

import neocompute as nc
from freesky.ledger import Ledger
from freesky.providers.base import ProviderError, Quota
from freesky.providers.local import LocalProvider as FreeLocal
from freesky.router import Router
from freesky.spec import Resources, Task
from inspect_ai.log import read_eval_log
from neocompute.core.quota import QuotaPolicy
from neocompute.core.resources import ComputeOffer
from neocompute.providers import register_provider
from neocompute.providers.local import LocalProvider as NeoLocal
from reservations import check_admission

ROOT = Path(__file__).resolve().parents[2]
INSPECT = str(ROOT / ".venv/bin/inspect")
TASK = "eval_lab/pruning"
MODEL = "mockllm/model"
SHARDS = ("p70-b1,p80-b1,p90-b1", "p70-b64,p80-b64,p90-b64")


class MeteredCPU(NeoLocal):
    """Simulate a $1/hour offer with $0.50 left; all execution stays local."""

    name = "metered-cpu"

    async def offers(self):
        return [
            ComputeOffer(
                provider=self.name,
                name="cpu",
                cpu=2,
                memory_gb=4,
                price_per_hour=1,
                quota="credits",
            )
        ]

    def quota_policies(self):
        return [QuotaPolicy(name="credits", unit="usd", period="monthly", limit=0.5)]


class MissingUsage(MeteredCPU):
    name = "billing-offline"

    async def live_usage(self):
        raise TimeoutError("simulated billing outage")


class SingleWriterLedger(Ledger):
    # Concurrent Freesky writers share state.json.tmp. Serialize only completion
    # writes so an unrelated rename race doesn't obscure admission behavior.
    lock = Lock()

    def record(self, attempt):
        with self.lock:
            super().record(attempt)


def compare_budget(work: Path):
    register_provider(MeteredCPU.name, MeteredCPU)
    local = FreeLocal()
    local.quota = Quota("usd", 0.5, "month", {"none": 1})
    router = Router([local], Ledger(str(work / "budget")))
    for estimate, timeout in ((600, 600), (600, 3600), (3600, 3600)):
        resources = Resources(
            accelerator="none", max_runtime=timeout, estimated_runtime=estimate
        )
        (offer,) = router.plan(Task("budget", "true", resources=resources))
        neo = nc.plan(provider=MeteredCPU.name, timeout=timeout)
        print(
            f"estimate={estimate}s timeout={timeout}s: "
            f"Freesky eligible={offer.usable}, NeoCompute eligible={bool(neo.candidates)}",
            flush=True,
        )
        assert offer.usable == (estimate <= 1800)
        assert bool(neo.candidates) == (timeout <= 1800)

    register_provider(MissingUsage.name, MissingUsage)
    unknown = nc.plan(provider=MissingUsage.name, timeout=600)
    print(
        f"NeoCompute eligible without live usage: {bool(unknown.candidates)}",
        flush=True,
    )
    assert unknown.quotas[0].source == "local"

    compare_reservations(work, local.quota)


def compare_reservations(work: Path, quota: Quota):
    # Two 20-minute reservations need $0.67 in total. Only one fits.
    @nc.App("credit").function(provider=MeteredCPU.name, timeout=1200)
    def noop():
        return True

    async def submit_pair():
        return await asyncio.gather(
            noop.spawn_async(), noop.spawn_async(), return_exceptions=True
        )

    calls = asyncio.run(asyncio.wait_for(submit_pair(), timeout=20))
    (balance,) = nc.quotas(MeteredCPU.name)
    print(f"NeoCompute reserved ${balance.reserved:.2f} / $0.50", flush=True)
    for call in calls:
        if isinstance(call, nc.NoEligibleOfferError):
            continue
        if isinstance(call, BaseException):
            raise call
        assert call.get(timeout=30)

    # Serial admission, not serial execution: plan the second job after the
    # first reservation is visible but before collecting its result.
    first = noop.spawn()
    second = nc.plan(provider=MeteredCPU.name, timeout=1200)
    assert first.get(timeout=30)
    assert not second.candidates
    print("NeoCompute serialized admission: second job blocked", flush=True)

    # Hold the first dispatch open until the second has also been admitted.
    gate = Barrier(2, timeout=10)

    class ConcurrentCPU(FreeLocal):
        def launch(self, task, gpu, workdir, deadline_s=0, segment=1):
            gate.wait()
            return super().launch(task, gpu, workdir, deadline_s, segment)

    concurrent = ConcurrentCPU()
    concurrent.quota = quota
    source = work / "budget-source"
    source.mkdir()
    router = Router([concurrent], SingleWriterLedger(str(work / "pair")))

    def launch(index):
        task = Task(
            f"credit-{index}",
            "true",
            base_dir=str(source),
            resources=Resources(accelerator="none", max_runtime=1200),
        )
        return router.run(task, out_dir=str(work / "runs")).ok

    with ThreadPoolExecutor(max_workers=2) as pool:
        accepted = sum(pool.map(launch, (0, 1)))
    print(f"Freesky concurrent exposure ${accepted / 3:.2f} / $0.50", flush=True)


class LostHost(FreeLocal):
    name = "lost-host"

    def launch(self, task, gpu, workdir, deadline_s=0, segment=1):
        result = super().launch(task, gpu, workdir, deadline_s, segment)
        assert result.exit_code == 0
        # Simulate losing the VM before its output archive reaches the controller.
        raise ProviderError("transient", "lost before artifact retrieval")


def compare_recovery(work: Path):
    source = work / "source"
    source.mkdir()
    task = Task(
        "lost",
        base_dir=str(source),
        checkpoint="ckpt",
        max_segments=2,
        resources=Resources(accelerator="none", max_runtime=120),
        run="mkdir -p ckpt; if test -f ckpt/step; then cat ckpt/step; "
        "else echo 0; fi > ckpt/resumed; echo 2 > ckpt/step",
    )
    router = Router(
        [LostHost(), FreeLocal()], Ledger(str(work / "loss")), policy="order"
    )
    outcome = router.run(task, out_dir=str(work / "runs"))
    assert outcome.ok and outcome.tried == ["lost-host", "local"]
    resumed = Path(outcome.outputs_dir, "outputs/ckpt/resumed").read_text().strip()
    print(f"Freesky resumed from step {resumed} after archive loss", flush=True)
    assert resumed == "0"

    @nc.App("loss").function(timeout=60, max_attempts=2)
    def resume():
        step = nc.checkpoint.load(default=0)
        if nc.checkpoint.attempt() == 1:
            saved = nc.checkpoint.save(2)
            assert saved
            os._exit(9)  # Kill just the first worker after the durable save.
        return step, nc.checkpoint.attempt()

    class FirstCPU(NeoLocal):
        name = "first-cpu"

    register_provider(FirstCPU.name, FirstCPU)
    nc.configure(provider="auto", auto_providers=[FirstCPU.name, "local"])
    result = resume.spawn().get(timeout=90)
    print(
        f"NeoCompute resumed from step {result[0]} on attempt {result[1]}", flush=True
    )
    assert result == (2, 2)


def parallel_eval(work: Path, engine: str):
    logs = work / f"{engine}.shards"
    command_base = [INSPECT, "eval", TASK, "--model", MODEL, "--display", "none"]
    command_base += ["--max-samples", "1", "--log-buffer", "1"]
    commands = [
        command_base + ["--sample-id", ids, "--log-dir", str(logs / str(i))]
        for i, ids in enumerate(SHARDS)
    ]
    if engine == "neo":
        cwd = str(ROOT)

        @nc.App("shards").function(provider="local", timeout=120)
        def dispatch(command):
            start = time.monotonic()
            subprocess.run(command, cwd=cwd, check=True, timeout=90)
            return start, time.monotonic()

        windows = dispatch.map(commands, max_concurrency=2)
    else:
        assert engine == "free"
        router = Router([FreeLocal()], SingleWriterLedger(str(work / "shards-ledger")))

        def launch(index):
            task = Task(
                f"shard-{index}",
                base_dir=str(work / "source"),
                resources=Resources(accelerator="none", max_runtime=120),
                run=f"cd {shlex.quote(str(ROOT))} && {shlex.join(commands[index])}",
            )
            start = time.monotonic()
            outcome = router.run(task, out_dir=str(work / "runs"))
            assert outcome.ok, outcome.message
            return start, time.monotonic()

        with ThreadPoolExecutor(max_workers=2) as pool:
            windows = list(pool.map(launch, (0, 1)))

    (a, b), (c, d) = windows
    assert max(a, c) < min(b, d), "dispatch windows did not overlap"
    merge = [
        INSPECT,
        "log",
        "merge-shards",
        str(logs),
        "--task",
        TASK,
        "--model",
        MODEL,
    ]
    merge += ["--sample-id", ",".join(SHARDS), "--json"]
    subprocess.run(merge, cwd=ROOT, check=True, timeout=90)
    log = read_eval_log(str(work / f"{engine}.eval"))
    assert log.status == "success"
    assert sorted(s.id for s in log.samples) == sorted(",".join(SHARDS).split(","))
    return {s.id: s.scores["performance"].value["pruned_accuracy"] for s in log.samples}


if __name__ == "__main__":
    work = Path(mkdtemp(prefix="bakeoff-", dir=ROOT / "dist"))
    print(f"Run directory: {work}", flush=True)
    nc.configure(
        state_dir=work / "state",
        home=str(work / "home"),
        free_only=True,
        auto_providers=["local"],
        poll_interval=0.1,
        keep_checkpoints=True,
    )
    compare_budget(work)
    check_admission(work)
    compare_recovery(work)
    neo_scores = parallel_eval(work, "neo")
    free_scores = parallel_eval(work, "free")
    assert neo_scores == free_scores
    print("Six distinct cases, identical pruned accuracies:", neo_scores)
