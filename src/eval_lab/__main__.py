import argparse
from pathlib import Path

from inspect_ai import eval

from .pruning import pruning


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark unstructured pruning")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    args = parser.parse_args()

    (log,) = eval(
        pruning(args.device),
        model="mockllm/model",
        max_samples=1,
        log_dir=str(args.log_dir),
        log_buffer=1,
        display="none",
    )
    print(f"Inspect log: {log.location}")
    if log.status != "success":
        raise SystemExit(log.error.message if log.error else log.status)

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
