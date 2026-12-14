import json
import os
import subprocess
import sys
from pathlib import Path
from runpy import run_path
from shutil import copy
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pytest

COMPUTE = Path(__file__).resolve().parents[1] / "compute"

TOKENS = {"MODAL_TOKEN_ID": "repo-id", "MODAL_TOKEN_SECRET": "${MODAL_TOKEN_ID}"}
R2 = {
    "R2_ACCOUNT_ID": "repo-account",
    "R2_ACCESS_KEY_ID": "repo-key",
    "R2_SECRET_ACCESS_KEY": "repo-secret",
}
WANDB = {"WANDB_API_KEY": "repo-api-key", "WANDB_ENTITY": "repo-team"}
SUPABASE = {"SUPABASE_DB_URL": "repo-db", "PGSSLROOTCERT": "/fake/root.crt"}
REPO = {
    **TOKENS,
    **R2,
    **WANDB,
    **SUPABASE,
    "CREDITS_CONFIRMED": "yes",
    "EVAL_LAB_WANDB": "1",
    "EVAL_LAB_SUPABASE": "1",
    "EVAL_LAB_STORE": "repo-store",
    "UNRELATED_SECRET": "private",
}


@pytest.fixture
def modal_script(tmp_path):
    folder = tmp_path / "compute"
    folder.mkdir()
    script = copy(COMPUTE / "with_modal.py", folder)
    shell = {key: "shell-value" for key in TOKENS | R2 | WANDB | SUPABASE}
    shell.update(
        HOME="/fake/home",
        MODAL_PROFILE="other",
        MODAL_CONFIG_PATH="/other/profile",
        NEOCOMPUTE_CONFIG="/other/config",
        PYTHONPATH="/other/python",
    )

    def run(action, values):
        if values:
            lines = [f'{key}="{value}"' for key, value in values.items()]
            (tmp_path / ".env").write_text("\n".join(lines))
        with patch.object(sys, "argv", [script, action]):
            run_path(script, run_name="__main__")

    with patch.dict(os.environ, shell, clear=True), patch("os.execve") as execute:
        yield run, execute


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"MODAL_TOKEN_ID": "repo"},
        {"MODAL_TOKEN_SECRET": "x"},
        {**TOKENS, "MODAL_TOKEN_SECRET": " "},
    ],
)
def test_modal_requires_repo_tokens(modal_script, values):
    run, execute = modal_script
    with pytest.raises(SystemExit, match="Missing MODAL"):
        run("check", values)
    execute.assert_not_called()


@pytest.mark.parametrize("confirmation", [None, "no", "YES"])
def test_modal_requires_explicit_confirmation(modal_script, confirmation):
    run, execute = modal_script
    if confirmation:
        os.environ["CREDITS_CONFIRMED"] = confirmation
    with pytest.raises(SystemExit, match="CREDITS_CONFIRMED=yes"):
        run("launch", REPO)
    execute.assert_not_called()


@pytest.mark.parametrize("key", [*R2, *WANDB, *SUPABASE])
def test_modal_requires_enabled_service_keys(modal_script, key):
    run, execute = modal_script
    os.environ.update(
        CREDITS_CONFIRMED="yes", EVAL_LAB_WANDB="1", EVAL_LAB_SUPABASE="1"
    )
    values = REPO.copy()
    del values[key]
    with pytest.raises(SystemExit, match=f"Missing {key}"):
        run("launch", values)
    execute.assert_not_called()


@pytest.mark.parametrize(
    "action, options, services",
    [
        ("check", {"EVAL_LAB_WANDB": "1", "EVAL_LAB_SUPABASE": "1"}, {}),
        ("launch", {}, {}),
        ("launch", {"EVAL_LAB_WANDB": "1"}, WANDB),
        ("launch", {"EVAL_LAB_SUPABASE": "1"}, SUPABASE),
        (
            "launch",
            {
                "EVAL_LAB_WANDB": "1",
                "EVAL_LAB_STORE": "r2://test",
                "EVAL_LAB_RESTORE": "abc",
            },
            {**WANDB, "WANDB_PROJECT": "repo-project"},
        ),
        (
            "check",
            {"EVAL_LAB_PROFILE": "sana-cpu"},
            {},
        ),
        (
            "launch",
            {"EVAL_LAB_PROFILE": "sana-cpu", "EVAL_LAB_VARIANT": "v1-opt"},
            {},
        ),
    ],
)
def test_modal_isolated_environment(modal_script, tmp_path, action, options, services):
    run, execute = modal_script
    os.environ.update(CREDITS_CONFIRMED="yes", **options)
    run(action, REPO | services)
    expected = {
        **TOKENS,
        "HOME": "/fake/home",
        "MODAL_CONFIG_PATH": os.devnull,
        "NEOCOMPUTE_CONFIG": os.devnull,
    }
    if "EVAL_LAB_PROFILE" in options:
        expected["EVAL_LAB_PROFILE"] = options["EVAL_LAB_PROFILE"]
    if action == "launch":
        expected.update(CREDITS_CONFIRMED="yes", **options, **R2, **services)
    script = tmp_path / "compute/submit_modal.py"
    execute.assert_called_once_with(
        sys.executable, [sys.executable, "-I", str(script), action], expected
    )


@pytest.mark.parametrize("shared", [False, True])
def test_kaggle_script_runs_embedded_bundle(tmp_path, monkeypatch, shared):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EVAL_LAB_STORE", raising=False)
    monkeypatch.delenv("EVAL_LAB_RESTORE", raising=False)
    monkeypatch.delenv("EVAL_LAB_WANDB", raising=False)
    monkeypatch.delenv("EVAL_LAB_SUPABASE", raising=False)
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
    expected = ["--device", "cuda", "--log-dir", tmp_path / "logs"]
    if shared:
        monkeypatch.setenv("EVAL_LAB_STORE", "r2://example")
        monkeypatch.setenv("EVAL_LAB_RESTORE", "a" * 64)
        expected.extend(["--store", "r2://example", "--restore", "a" * 64])
        monkeypatch.setenv("EVAL_LAB_WANDB", "1")
        monkeypatch.setenv("EVAL_LAB_SUPABASE", "1")
        expected.extend(["--wandb", "--supabase"])

    def check_command(command, **kwargs):
        if "eval_lab" in command:
            assert (kwargs["cwd"] / "uv.lock").read_text() == "test lock"
            assert "--locked" in command
            assert command[command.index("eval_lab") + 1 :] == expected
            assert (kwargs["stdout"] is None) == shared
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
