import argparse
from pathlib import Path

from .manifest import create_run
from .runner import execute


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark unstructured pruning")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--log-dir", type=Path)
    parser.add_argument(
        "--workers", type=int, choices=[1, 2], help="2: CPU smoke test only"
    )
    parser.add_argument("--resume", type=Path, help="Existing locked run directory")
    args = parser.parse_args()

    if args.resume:
        if args.device or args.log_dir or args.workers:
            parser.error("--resume uses the original settings; do not pass overrides")
        run = args.resume.resolve()
    else:
        run = create_run(
            args.log_dir or Path("logs"), args.device or "cpu", args.workers or 1
        )

    log = execute(run)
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
