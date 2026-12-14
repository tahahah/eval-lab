import os
import subprocess
import sys
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def run(bundle: bytes) -> None:
    # Only checkpoints belong in the provider's persistent working directory.
    logs = Path.cwd() / "logs"
    store = os.environ.get("EVAL_LAB_STORE")
    restore = os.environ.get("EVAL_LAB_RESTORE")
    options = []
    if store is not None:
        if not store.startswith("r2://") and not Path(store).is_absolute():
            raise ValueError("EVAL_LAB_STORE requires r2://bucket or an absolute path")
        options.extend(["--store", store])
    if restore is not None:
        if not store:
            raise ValueError("EVAL_LAB_RESTORE requires EVAL_LAB_STORE")
        options.extend(["--restore", restore])
    if os.environ.get("EVAL_LAB_WANDB") == "1":
        options.append("--wandb")
    if os.environ.get("EVAL_LAB_SUPABASE") == "1":
        options.append("--supabase")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with ZipFile(BytesIO(b64decode(bundle))) as archive:
            archive.extractall(root)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--target", tmp, "uv==0.13.6"],
            check=True,
            timeout=120,
        )
        result = subprocess.run(
            [
                root / "bin/uv",
                "run",
                "--no-cache",
                "--locked",
                "--no-dev",
                "python",
                "-m",
                "eval_lab",
                "--device",
                "cuda",
                "--log-dir",
                logs,
                *options,
            ],
            cwd=root,
            check=False,
            stdout=None if options else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=900,
        )
        # Notebook kernels don't always forward subprocess output to the CLI.
        if result.stdout:
            print(result.stdout, end="")
        result.check_returncode()
