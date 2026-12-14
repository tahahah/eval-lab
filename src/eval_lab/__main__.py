import argparse
from pathlib import Path

from .manifest import create_run, read_manifest
from .runner import execute
from .shared import restore
from .store import open_store
from .tracking import Tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark unstructured pruning")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument(
        "--workers", type=int, choices=[1, 2], help="2: CPU smoke test only"
    )
    parser.add_argument("--store", help="Shared directory or r2://bucket (opt-in)")
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Track verified case metrics in Weights & Biases",
    )
    parser.add_argument(
        "--supabase",
        action="store_true",
        help="Record run status and case checkpoints in Supabase Postgres",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path, help="Existing locked run directory")
    source.add_argument("--restore", help="Manifest SHA-256 from the shared store")
    args = parser.parse_args()

    root = args.log_dir or Path("logs")
    if (args.resume or args.restore is not None) and args.workers:
        parser.error("Recovery uses the original worker count")
    if args.restore is not None:
        if not args.store:
            parser.error("--restore requires --store")
        run = restore(root, args.restore, open_store(args.store))
        if args.device and read_manifest(run)["settings"]["device"] != args.device:
            parser.error("Device does not match the shared run")
    elif args.resume:
        if args.log_dir or args.device:
            parser.error("--resume uses the original directory and device")
        run = args.resume.resolve()
    else:
        run = create_run(root, args.device or "cpu", args.workers or 1)

    log = execute(run, args.store, Tracking(wandb=args.wandb, supabase=args.supabase))
    print(f"Inspect log: {log.location}")

    for sample in log.samples:
        values = sample.scores["performance"].value
        print(
            f"{sample.id:8}  dense {values['dense_ms']:.4f} ms  "
            f"masked {values['masked_ms']:.4f} ms  CSR {values['csr_ms']:.4f} ms  "
            f"speedup {values['speedup']:.3f}x  "
            f"accuracy {values['dense_accuracy']:.1%} → {values['pruned_accuracy']:.1%}"
        )


if __name__ == "__main__":
    main()
