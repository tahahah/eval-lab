import json
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import Mock, patch
from zipfile import ZipFile

COMPUTE = Path(__file__).resolve().parents[1] / "compute"


def test_kaggle_script_runs_embedded_bundle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("dist").mkdir()
    with ZipFile("dist/eval-lab.zip", "w") as archive:
        archive.writestr("uv.lock", "test lock")
    subprocess.run(
        [sys.executable, COMPUTE / "package_gpu.py", "--kaggle-user", "example"],
        check=True,
    )
    folder = Path("dist/kaggle")
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    assert metadata["id"] == "example/eval-lab-pruning"
    assert metadata["is_private"] and metadata["enable_gpu"]
    assert metadata["machine_shape"] == "NvidiaTeslaT4"

    def check_command(command, **kwargs):
        if "eval_lab" in command:
            assert (kwargs["cwd"] / "uv.lock").read_text() == "test lock"
            assert "--locked" in command
            assert command[-4:] == ["--device", "cuda", "--log-dir", tmp_path / "logs"]
        return subprocess.CompletedProcess(command, 0, stdout="ok")

    with patch("subprocess.run", side_effect=check_command) as run:
        run_path(str(folder / metadata["code_file"]))
    assert run.call_count == 2
    assert "eval_lab" in run.call_args.args[0]


def test_lightning_uses_uploaded_script_and_fresh_snapshot(monkeypatch):
    sdk = Mock()
    monkeypatch.setitem(sys.modules, "lightning_sdk", sdk)
    monkeypatch.setattr(sys, "argv", ["submit_lightning.py", "owner/team", "bench"])
    run_path(str(COMPUTE / "submit_lightning.py"), run_name="__main__")
    sdk.Studio.assert_called_once_with("bench", teamspace="owner/team")
    job = sdk.Job.run.call_args.kwargs
    assert job["machine"] == sdk.Machine.T4
    assert job["max_run_attempts"] == 1
    assert job["reuse_snapshot"] is False
    assert job["studio"] is sdk.Studio.return_value
    filename = f"{job['name']}.py"
    job["studio"].upload_file.assert_called_once_with("dist/gpu.py", filename)
    assert job["command"] == f"timeout 1100 python {filename}"
