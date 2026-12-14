import json
import os
import ssl
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import modal
import pytest
from neocompute.config import reset_config
from neocompute.providers import register_provider
from neocompute.providers.modal import ModalProvider
from neocompute.runtime import modal_entry

from compute import submit_modal as launcher

DIGEST = "a" * 64
R2 = {
    "R2_ACCOUNT_ID": "account-example",
    "R2_ACCESS_KEY_ID": "access-example",
    "R2_SECRET_ACCESS_KEY": "secret-example",
}
TOKENS = {"MODAL_TOKEN_ID": "test-token", "MODAL_TOKEN_SECRET": "control-only"}
RATES = {"gpu_hour_cost_t4": 0.6, "cpu_hour_cost": 0.02, "mem_gib_hour_cost": 0.01}


@pytest.fixture
def sdk(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    env = {
        **R2,
        **TOKENS,
        "CREDITS_CONFIRMED": "yes",
        "NEOCOMPUTE_CONFIG": os.devnull,
        "MODAL_CONFIG_PATH": os.devnull,
    }
    with (
        patch.dict(os.environ, env, clear=True),
        patch.object(modal.Workspace, "from_context") as workspace,
        patch.object(modal.Secret, "from_dict") as secret,
        patch.object(modal, "App") as app,
        patch.object(modal.FunctionCall, "from_id") as call,
        patch.object(modal, "enable_output"),
    ):
        reset_config()
        billing = workspace.return_value.billing
        billing.rates.aio = AsyncMock(return_value=RATES)
        billing.summary.aio = AsyncMock(
            return_value=SimpleNamespace(adjustments={}, metered_cost=1, billed_cost=0)
        )
        function = app.return_value.function.return_value.return_value
        function.spawn.aio = AsyncMock(
            return_value=SimpleNamespace(object_id="fc-test")
        )
        call.return_value.get.aio = AsyncMock()
        yield SimpleNamespace(
            app=app.return_value, billing=billing, secret=secret, call=call.return_value
        )
        register_provider("modal", ModalProvider)
        reset_config()


def test_modal_restore_through_neocompute(sdk, tmp_path, monkeypatch):
    # Exercise the real scheduling, job serialization, worker subprocess and log
    # retrieval. Only the Modal transport and the CUDA benchmark are stand-ins.
    project = tmp_path / "project"
    monkeypatch.setattr(launcher, "PROJECT", project)
    python = project / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist/eval-lab.zip").touch()
    (project / "eval_lab.py").write_text(
        """import os
import sys
from pathlib import Path

assert sys.argv[1:4] == ["--device", "cuda", "--log-dir"]
assert sys.argv[5:] == ["--store", "r2://test", "--restore", "a" * 64, "--wandb", "--supabase"]
assert "MODAL_TOKEN_SECRET" not in os.environ
assert os.environ["R2_SECRET_ACCESS_KEY"] == "secret-example"
assert os.environ["WANDB_API_KEY"] == "metrics-only"
assert Path(os.environ["PGSSLROOTCERT"]).read_text().startswith("-----BEGIN CERTIFICATE-----")
run = Path(sys.argv[4]) / sys.argv[8]
run.mkdir(parents=True)
(run / "pruning.eval").write_bytes(b"merged")
"""
    )
    ca = tmp_path / "ca.pem"
    cert = ssl.create_default_context().get_ca_certs(binary_form=True)[0]
    ca.write_text(ssl.DER_cert_to_PEM_cert(cert))
    os.environ.update(
        EVAL_LAB_STORE="r2://test",
        EVAL_LAB_RESTORE=DIGEST,
        EVAL_LAB_WANDB="1",
        EVAL_LAB_SUPABASE="1",
        WANDB_API_KEY="metrics-only",
        WANDB_ENTITY="example",
        SUPABASE_DB_URL="registry-only",
        PGSSLROOTCERT=str(ca),
    )

    def deliver(timeout):
        spawn = sdk.app.function.return_value.return_value.spawn.aio
        files, outputs = spawn.await_args.args
        context = json.loads(files["context.json"])
        assert context["volumes"] == [] and context["checkpoint"] is None
        assert context["attempt"] == 1
        assert json.loads(files["manifest.json"])["env"] == {}
        (secrets,) = sdk.secret.call_args.args
        assert not set(TOKENS).intersection(secrets)
        assert "PGSSLROOTCERT" not in secrets
        payload = b"".join(files.values())
        for value in (TOKENS | secrets).values():
            assert value.encode() not in payload
        with patch.dict(os.environ, secrets, clear=True):
            return modal_entry.run(files, outputs)

    sdk.call.get.aio.side_effect = deliver
    launcher.launch()
    options = sdk.app.function.call_args.kwargs
    assert options["gpu"] == "T4"
    assert options["max_containers"] == 1
    assert options["timeout"] == 900 and options["retries"] == 0
    assert options["include_source"] is False and "volumes" not in options
    sdk.app.deploy.assert_not_called()
    sdk.app.run.assert_called_once_with()
    output = tmp_path / "logs/modal" / DIGEST / "pruning.eval"
    assert output.read_bytes() == b"merged"


@pytest.mark.parametrize("failure", ["billing", "credits", "rates", "gpu"])
def test_modal_rejects_ineligible_launch(sdk, failure):
    if failure == "billing":
        sdk.billing.summary.aio.side_effect = TimeoutError
    elif failure == "credits":
        sdk.billing.summary.aio.return_value.metered_cost = 29.99
    elif failure == "rates":
        sdk.billing.rates.aio.return_value = {"gpu_hour_cost_t4": 0.6}
    else:
        sdk.billing.rates.aio.return_value = {**RATES, "gpu_hour_cost_t4": 0}
    with pytest.raises(SystemExit, match="billing|credit-backed"):
        launcher.launch()
    sdk.app.run.assert_not_called()
    sdk.secret.assert_not_called()


def test_modal_defaults_and_invalid_restore(sdk):
    assert launcher.job_inputs() == (["--store", "r2://eval-lab"], R2)
    os.environ["EVAL_LAB_RESTORE"] = "../invalid"
    with pytest.raises(SystemExit, match="SHA-256"):
        launcher.launch()
    os.environ["EVAL_LAB_STORE"] = "/tmp/local"
    with pytest.raises(SystemExit, match="r2://bucket"):
        launcher.launch()
    sdk.billing.summary.aio.assert_not_called()


@pytest.mark.parametrize(
    "profile_name, expected_gpu, expected_cpu, expected_mem, expected_backend",
    [
        ("sana-cpu", None, (0.125, 0.125), (2048, 2048), "wasm"),
        ("sana-t4", "T4", (2, 2), (8192, 8192), "webgpu-vulkan"),
    ],
)
def test_modal_sana_profiles_launch(
    sdk,
    tmp_path,
    monkeypatch,
    profile_name,
    expected_gpu,
    expected_cpu,
    expected_mem,
    expected_backend,
):
    project = tmp_path / "project"
    monkeypatch.setattr(launcher, "PROJECT", project)
    python = project / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist/eval-lab.zip").touch()
    pkg = project / "eval_lab"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "sana.py").write_text(
        f"""import os
import sys
from pathlib import Path

assert sys.argv[1:4] == ["--backend", {expected_backend!r}, "--log-dir"]
assert sys.argv[5:] == ["--store", "r2://eval-lab", "--variant", "v1-opt"]
assert os.environ["EVAL_LAB_NODE_MODULES"] == "/opt/sana-runtime/node_modules"
run = Path(sys.argv[4]) / ("b" * 64)
run.mkdir(parents=True)
(run / "sana.eval").write_bytes(b"sana-merged")
"""
    )
    os.environ.update(
        EVAL_LAB_PROFILE=profile_name,
        EVAL_LAB_VARIANT="v1-opt",
    )

    def deliver(timeout):
        spawn = sdk.app.function.return_value.return_value.spawn.aio
        files, outputs = spawn.await_args.args
        (secrets,) = sdk.secret.call_args.args
        with patch.dict(os.environ, secrets, clear=True):
            return modal_entry.run(files, outputs)

    sdk.call.get.aio.side_effect = deliver
    launcher.launch()
    options = sdk.app.function.call_args.kwargs
    assert options["gpu"] == expected_gpu
    assert options["cpu"] == expected_cpu
    assert options["memory"] == expected_mem
    output = tmp_path / "logs/modal" / ("b" * 64) / "sana.eval"
    assert output.read_bytes() == b"sana-merged"


def test_modal_rejects_unknown_profile_and_variant(sdk):
    os.environ["EVAL_LAB_PROFILE"] = "unknown"
    with pytest.raises(SystemExit, match="Unknown EVAL_LAB_PROFILE"):
        launcher.launch()
    os.environ["EVAL_LAB_PROFILE"] = "sana-cpu"
    os.environ["EVAL_LAB_VARIANT"] = "v99-nope"
    with pytest.raises(SystemExit, match="Unknown EVAL_LAB_VARIANT"):
        launcher.launch()
