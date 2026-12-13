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
            ],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=900,
        )
        # Notebook kernels don't always forward subprocess output to the CLI.
        print(result.stdout, end="")
        result.check_returncode()
