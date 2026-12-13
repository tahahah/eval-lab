import argparse
import json
from base64 import b64encode
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle-user")
    args = parser.parse_args()

    # Kaggle accepts a single source file, not the sibling files in a project.
    worker = Path(__file__).with_name("gpu_worker.py").read_text()
    bundle = b64encode(Path("dist/eval-lab.zip").read_bytes())
    script = f"{worker}\nrun({bundle!r})\n"
    if not args.kaggle_user:
        Path("dist/gpu.py").write_text(script)
        return

    folder = Path("dist/kaggle")
    folder.mkdir(exist_ok=True)
    metadata = {
        "id": f"{args.kaggle_user}/eval-lab-pruning",
        "title": "Eval Lab Pruning",
        "code_file": "gpu.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "machine_shape": "NvidiaTeslaT4",
        "enable_internet": True,
    }
    (folder / "gpu.py").write_text(script)
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
