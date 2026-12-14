"""Publish pinned Sana + PixelShuffle benchmark artifacts to R2 and record SHA-256 digests."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from dotenv import dotenv_values

from eval_lab.store import open_store

ROOT = Path(__file__).resolve().parents[1]
SANA = ROOT.parent / "sana-fork"
MANIFEST_OUT = ROOT / "src/eval_lab/sana_assets.json"
DEFAULT_DECODER = ROOT / "logs/pacman_decoder/ps_m_20261213_142614/decoder_ps.onnx"
DEFAULT_DECODER_FP16 = (
    ROOT / "logs/pacman_decoder/ps_m_20261213_142614/decoder_ps_fp16.onnx"
)

ASSETS = {
    "step.onnx": SANA / "web/dist/step.onnx",
    "step-fp16.onnx": SANA / "web/dist/step-fp16.onnx",
    "decoder_ps.onnx": DEFAULT_DECODER,
    "decoder_ps_fp16.onnx": DEFAULT_DECODER_FP16,
    "seed.bin": SANA / "web/dist/seed.bin",
    "noise.bin": SANA / "datasets/web-test/noise.bin",
    "ref_latent.bin": SANA / "datasets/web-test/latent.bin",
    "ref_viewer_rgb.bin": SANA / "datasets/web-test/rgb.bin",
}

REF_PS_SCRIPT = """
import { readFileSync, writeFileSync } from "node:fs";
const [ortPath, wasmPath, decPath, latentPath, outPath] = process.argv.slice(1);
const ort = await import(ortPath);
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmBinary = readFileSync(wasmPath);
const dec = await ort.InferenceSession.create(readFileSync(decPath), { executionProviders: ["wasm"] });
const buf = readFileSync(latentPath);
const latent = new ort.Tensor("float32", new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4), [1, 4, 32, 32]);
const { rgb } = await dec.run({ latent });
if (!(rgb.data instanceof Float32Array) || rgb.data.length !== 3 * 256 * 256) {
  throw new Error("Unexpected decoder output shape");
}
writeFileSync(outPath, Buffer.from(rgb.data.buffer, rgb.data.byteOffset, rgb.data.byteLength));
await dec.release();
"""


def main() -> None:
    location = sys.argv[1] if len(sys.argv) == 2 else "r2://eval-lab"
    env = dotenv_values(ROOT / ".env", interpolate=False)
    for key in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"):
        value = env.get(key)
        assert value and value.strip(), f"Missing {key} in .env"
        os.environ[key] = value.strip()

    store = open_store(location)
    pinned: dict[str, dict[str, int | str]] = {}

    with TemporaryDirectory() as tmp:
        ref_ps = Path(tmp) / "ref_ps_rgb.bin"
        subprocess.run(
            [
                "node",
                "--input-type=module",
                "-e",
                REF_PS_SCRIPT,
                "--",
                str(
                    SANA
                    / "web/node_modules/onnxruntime-web/dist/ort.webgpu.bundle.min.mjs"
                ),
                str(
                    SANA
                    / "web/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.asyncify.wasm"
                ),
                str(ASSETS["decoder_ps.onnx"]),
                str(ASSETS["ref_latent.bin"]),
                str(ref_ps),
            ],
            check=True,
            timeout=60,
        )
        all_assets = {**ASSETS, "ref_ps_rgb.bin": ref_ps}
        for name, path in all_assets.items():
            assert path.is_file(), f"Missing asset: {path}"
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            key = f"inputs/{sha}"
            if store.get(key) is None:
                store.put(key, data)
                print(f"Uploaded {name} -> {key} ({len(data)} bytes)")
            else:
                print(f"Verified {name} -> {key} ({len(data)} bytes)")
            pinned[name] = {"sha256": sha, "bytes": len(data)}

    MANIFEST_OUT.write_text(json.dumps(pinned, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
