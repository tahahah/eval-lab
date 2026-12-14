import hashlib
import importlib
import json
import re
from unittest.mock import patch

import pytest

from eval_lab.manifest import LOCK
from eval_lab.store import LocalStore
from eval_lab.tracking import Tracking

sana = importlib.import_module("eval_lab.sana")


@pytest.fixture
def fake_node_modules(tmp_path):
    nm = tmp_path / "node_modules"
    pkg = nm / "onnxruntime-web"
    pkg.mkdir(parents=True)
    (pkg / "package.json").write_text(json.dumps({"version": "1.31.1"}))
    return nm


@pytest.fixture
def fake_assets(tmp_path, monkeypatch):
    store_dir = tmp_path / "store"
    store = LocalStore(store_dir)
    manifest = {}
    for name, body in (
        ("step.onnx", b"step-bytes"),
        ("decoder_ps.onnx", b"dec-bytes"),
        ("seed.bin", b"seed-bytes"),
    ):
        sha = hashlib.sha256(body).hexdigest()
        store.put(f"inputs/{sha}", body)
        manifest[name] = {"sha256": sha, "bytes": len(body)}
    assets_file = tmp_path / "sana_assets.json"
    assets_file.write_text(json.dumps(manifest))
    monkeypatch.setattr(sana, "ASSETS_FILE", assets_file)
    return store_dir, store, manifest


def test_pinned_assets_manifest_is_valid():
    assets = sana.pinned_assets()
    expected = {
        "step.onnx",
        "step-fp16.onnx",
        "decoder_ps.onnx",
        "decoder_ps_fp16.onnx",
        "seed.bin",
        "noise.bin",
        "ref_latent.bin",
        "ref_viewer_rgb.bin",
        "ref_ps_rgb.bin",
    }
    assert set(assets) == expected
    for meta in assets.values():
        assert re.fullmatch("[0-9a-f]{64}", str(meta["sha256"]))
        assert int(meta["bytes"]) > 0


def test_ensure_assets_hydrates_and_verifies_checksum(fake_assets, tmp_path):
    _, store, manifest = fake_assets
    cache = tmp_path / "cache"
    sana.ensure_assets(cache, store)
    for name, meta in manifest.items():
        assert (cache / name).is_file()
        assert hashlib.sha256((cache / name).read_bytes()).hexdigest() == meta["sha256"]

    # Corrupt blob in store should be caught on fresh cache
    first_sha = next(iter(manifest.values()))["sha256"]
    (store.root / "inputs" / first_sha).write_bytes(b"corrupted!")
    with pytest.raises(AssertionError, match="Size mismatch|SHA-256 mismatch"):
        sana.ensure_assets(tmp_path / "cache2", store)


def test_sana_execute_checkpoints_and_restores(
    fake_assets, fake_node_modules, tmp_path, monkeypatch
):
    store_dir, _, _ = fake_assets
    calls: list[tuple[str, str, str]] = []

    def fake_node(case, backend, variant, assets, node_modules):
        calls.append((case, backend, variant))
        assert (assets / "step.onnx").is_file()
        assert node_modules == fake_node_modules
        if case == "parity":
            return {
                "latent_max_err": 1e-5,
                "rgb_psnr_vs_viewer_db": 37.4,
                "quality_pass": 1.0,
            }
        return {"e2e_fps": 2.5, "e2e_median_ms": 400.0}

    monkeypatch.setattr(sana, "run_node_case", fake_node)
    monkeypatch.setattr(sana, "node_version", lambda: "v22.14.0")

    logs = tmp_path / "logs"
    cache = tmp_path / "cache"
    run = sana.create_run(logs, "wasm", "v1-opt", fake_node_modules)
    assert re.fullmatch("[0-9a-f]{64}", run.name)
    assert (run / LOCK).is_file()

    merged = sana.execute(run, str(store_dir), Tracking(), cache, fake_node_modules)
    assert {sample.id for sample in merged.samples} == {"parity", "fps"}
    assert calls == [("parity", "wasm", "v1-opt"), ("fps", "wasm", "v1-opt")]
    assert (run / "sana.eval").is_file()

    # Restore into a fresh log dir should pull both shards from store without rerunning Node
    restored_root = tmp_path / "restored"
    restored = sana.restore_run(
        restored_root, run.name, LocalStore(store_dir), fake_node_modules
    )
    with patch.object(
        sana, "run_node_case", side_effect=AssertionError("should not run")
    ):
        merged2 = sana.execute(
            restored, str(store_dir), Tracking(), cache, fake_node_modules
        )
    by_id = {sample.id: sample for sample in merged2.samples}
    assert set(by_id) == {"parity", "fps"}
    assert by_id["fps"].scores["performance"].value["e2e_fps"] == 2.5


def test_sana_manifest_rejects_tampering(fake_node_modules, tmp_path, monkeypatch):
    monkeypatch.setattr(sana, "node_version", lambda: "v22.14.0")
    run = sana.create_run(tmp_path / "logs", "wasm", "v0-baseline", fake_node_modules)
    monkeypatch.setattr(sana, "node_version", lambda: "v22.15.0")
    with pytest.raises(ValueError, match="changed"):
        sana.read_manifest(run, fake_node_modules)
