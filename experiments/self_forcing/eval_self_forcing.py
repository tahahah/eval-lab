"""Evaluate Self-Forcing ONNX models vs Teacher-Forced baseline on FPS & 64-frame rollout quality."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

SANA_REPO = Path("/Users/taha/Repos/sana-fork")
EVAL_REPO = Path("/Users/taha/Repos/eval-lab")
BENCH_MJS = EVAL_REPO / "src/eval_lab/sana_bench.mjs"
NODE_MODULES = SANA_REPO / "web/node_modules"
DECODER_PS_ONNX = EVAL_REPO / "logs/pacman_decoder/ps_m_20261213_142614/decoder_ps.onnx"
BASELINE_STEP_ONNX = SANA_REPO / "web/dist/step.onnx"
SEED_BIN = SANA_REPO / "web/dist/seed.bin"
NOISE_BIN = SANA_REPO / "datasets/web-test/noise.bin"
REF_LATENT_BIN = SANA_REPO / "datasets/web-test/latent.bin"
REF_VIEWER_BIN = SANA_REPO / "datasets/web-test/rgb.bin"
POOL_PATH = EVAL_REPO / "logs/self_forcing/_cache/seed_and_ode_pool.pt"

ACTION_COUNT = 5
ONE_HOT = np.eye(ACTION_COUNT, dtype=np.float32)


def run_node_fps(
    step_onnx: Path, backend: str, variant: str, warmup: int, frames: int
) -> dict[str, float]:
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        shutil.copy(step_onnx, d / "step.onnx")
        shutil.copy(DECODER_PS_ONNX, d / "decoder_ps.onnx")
        shutil.copy(SEED_BIN, d / "seed.bin")
        shutil.copy(NOISE_BIN, d / "noise.bin")
        shutil.copy(REF_LATENT_BIN, d / "ref_latent.bin")
        shutil.copy(REF_VIEWER_BIN, d / "ref_viewer_rgb.bin")
        shutil.copy(REF_VIEWER_BIN, d / "ref_ps_rgb.bin")

        env = os.environ.copy()
        env["EVAL_LAB_NODE_MODULES"] = str(NODE_MODULES)
        proc = subprocess.run(
            [
                "node",
                str(BENCH_MJS),
                "fps",
                backend,
                variant,
                str(d),
                str(warmup),
                str(frames),
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
        lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        assert lines, f"Empty stdout from sana_bench.mjs: {proc.stderr}"
        return json.loads(lines[-1])


def laplacian_variance(rgb_chw: np.ndarray) -> float:
    gray = 0.299 * rgb_chw[0] + 0.587 * rgb_chw[1] + 0.114 * rgb_chw[2]
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(lap))


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float(-10.0 * math.log10(max(mse, 1e-12)))


def rollout_onnx(
    step_onnx: Path,
    dec_sess: ort.InferenceSession,
    init_histories: np.ndarray,
    actions: np.ndarray,
    noises: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run deterministic autoregressive ONNX rollout: returns (latents, rgbs)."""
    sess = ort.InferenceSession(str(step_onnx), providers=["CPUExecutionProvider"])
    n_traj, length = actions.shape
    latents = np.empty((n_traj, length, 4, 32, 32), dtype=np.float32)
    rgbs = np.empty((n_traj, length, 3, 256, 256), dtype=np.float32)
    for b in range(n_traj):
        hist = init_histories[b : b + 1].copy()
        for t in range(length):
            act = ONE_HOT[int(actions[b, t]) : int(actions[b, t]) + 1]
            z = noises[b : b + 1, t]
            (lat,) = sess.run(["latent"], {"history": hist, "action": act, "noise": z})
            (rgb,) = dec_sess.run(["rgb"], {"latent": lat})
            latents[b, t] = lat[0]
            rgbs[b, t] = np.clip(rgb[0], 0.0, 1.0)
            hist = np.concatenate([hist[:, 4:], lat], axis=1)
    return latents, rgbs


def action_controllability(
    step_onnx: Path, init_hist: np.ndarray, noise: np.ndarray
) -> dict[str, float]:
    sess = ort.InferenceSession(str(step_onnx), providers=["CPUExecutionProvider"])
    outs = []
    sigs = set()
    for a in range(ACTION_COUNT):
        (lat,) = sess.run(
            ["latent"],
            {"history": init_hist, "action": ONE_HOT[a : a + 1], "noise": noise},
        )
        outs.append(lat[0])
        sigs.add(round(float(lat.reshape(-1)[::37].sum()), 4))
    arr = np.stack(outs, axis=0)
    diffs = []
    for i in range(ACTION_COUNT):
        for j in range(i + 1, ACTION_COUNT):
            diffs.append(float(np.mean(np.abs(arr[i] - arr[j]))))
    return {
        "distinct_actions": len(sigs),
        "pairwise_latent_l1": round(float(np.mean(diffs)), 5),
    }


def make_filmstrip(
    rows: list[tuple[str, np.ndarray]],
    frame_indices: list[int],
    out_path: Path,
) -> None:
    """Create a labeled side-by-side PNG grid of decoded RGB frames."""
    tile = 256
    pad = 8
    header_h = 34
    label_w = 210
    cols = len(frame_indices)
    n_rows = len(rows)
    width = label_w + cols * (tile + pad) + pad
    height = header_h + n_rows * (tile + pad) + pad

    canvas = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    for c, f_idx in enumerate(frame_indices):
        x = label_w + pad + c * (tile + pad)
        draw.text((x + 8, 10), f"Frame t={f_idx + 1}", fill=(225, 230, 240))

    for r, (label, seq_rgb) in enumerate(rows):
        y = header_h + pad + r * (tile + pad)
        draw.text((12, y + tile // 2 - 14), label, fill=(235, 240, 248))
        for c, f_idx in enumerate(frame_indices):
            x = label_w + pad + c * (tile + pad)
            arr = (np.clip(seq_rgb[f_idx], 0.0, 1.0).transpose(1, 2, 0) * 255.0).astype(
                np.uint8
            )
            canvas.paste(Image.fromarray(arr), (x, y))

    canvas.save(out_path)
    print(f"[Filmstrip] Saved {out_path}", flush=True)


def main() -> None:
    out_dir = EVAL_REPO / "logs/self_forcing"
    pool = torch.load(POOL_PATH, map_location="cpu", weights_only=False)
    real_std = float(pool["real_latent_std"])
    real_mean = float(pool["real_latent_mean"])

    # Extend eval actions/noises to 64 frames deterministically for long-rollout testing
    eval_init = pool["eval_init"].numpy().astype(np.float32)  # [6, 12, 32, 32]
    eval_actions_32 = pool["eval_actions"].numpy()
    eval_noises_32 = pool["eval_noises"].numpy().astype(np.float32)
    eval_oracle_32 = pool["eval_oracle"].numpy().astype(np.float32)

    rng = np.random.default_rng(2026)
    extra_actions = np.empty((eval_init.shape[0], 32), dtype=np.int64)
    for b in range(eval_init.shape[0]):
        pos = 0
        for _ in range(32):
            if pos >= 32:
                break
            act = int(rng.integers(0, ACTION_COUNT))
            hold = int(rng.integers(2, 6))
            end = min(32, pos + hold)
            extra_actions[b, pos:end] = act
            pos = end
    extra_noises = rng.standard_normal((eval_init.shape[0], 32, 4, 32, 32)).astype(
        np.float32
    )
    actions_64 = np.concatenate([eval_actions_32, extra_actions], axis=1)
    noises_64 = np.concatenate([eval_noises_32, extra_noises], axis=1)

    dec_sess = ort.InferenceSession(
        str(DECODER_PS_ONNX), providers=["CPUExecutionProvider"]
    )
    oracle_rgbs_32 = np.empty((eval_init.shape[0], 32, 3, 256, 256), dtype=np.float32)
    for b in range(eval_init.shape[0]):
        for t in range(32):
            (rgb,) = dec_sess.run(["rgb"], {"latent": eval_oracle_32[b : b + 1, t]})
            oracle_rgbs_32[b, t] = np.clip(rgb[0], 0.0, 1.0)

    models = [
        ("baseline_2step_cfg", "Baseline (2-step CFG=4.5)", BASELINE_STEP_ONNX, 4),
        (
            "sf_2step",
            "SF 2-step (ODE + early DMD)",
            out_dir / "sf_2step/step_sf_2step.onnx",
            2,
        ),
        (
            "sf_2step_dmd",
            "SF 2-step (full 200-step DMD)",
            out_dir / "sf_2step/step_sf_2step_dmd200.onnx",
            2,
        ),
        (
            "sf_1step",
            "SF 1-step (ODE + early DMD)",
            out_dir / "sf_1step/step_sf_1step.onnx",
            1,
        ),
        (
            "sf_1step_dmd",
            "SF 1-step (full 250-step DMD)",
            out_dir / "sf_1step/step_sf_1step_dmd250.onnx",
            1,
        ),
    ]

    results: dict[str, dict] = {
        "real_seed": {"mean": round(real_mean, 4), "std": round(real_std, 4)},
        "models": {},
    }
    filmstrip_rows_64: list[tuple[str, np.ndarray]] = []
    filmstrip_rows_32: list[tuple[str, np.ndarray]] = [
        ("8-step CFG Oracle\n(16 DiT passes)", oracle_rgbs_32[0])
    ]
    checkpoints = [0, 3, 7, 15, 31, 63]

    for key, label, path, dit_passes in models:
        if not path.is_file():
            print(f"[Skip] Missing {path}", flush=True)
            continue
        print(f"\n=== Evaluating {key} ({path.name}) ===", flush=True)
        fps_metal = run_node_fps(path, "webgpu-metal", "v1-opt", warmup=5, frames=30)
        fps_wasm = run_node_fps(path, "wasm", "v1-opt", warmup=2, frames=8)
        if key == "baseline_2step_cfg":
            fps_metal_v0 = run_node_fps(
                path, "webgpu-metal", "v0-baseline", warmup=5, frames=30
            )
            fps_wasm_v0 = run_node_fps(path, "wasm", "v0-baseline", warmup=2, frames=8)
        else:
            fps_metal_v0 = None
            fps_wasm_v0 = None

        lat64, rgb64 = rollout_onnx(path, dec_sess, eval_init, actions_64, noises_64)
        ctrl = action_controllability(path, eval_init[:1], noises_64[:1, 0])

        horizon = {}
        for idx in checkpoints:
            std_t = float(np.std(lat64[:, idx]))
            mean_t = float(np.mean(lat64[:, idx]))
            sharp_t = float(
                np.mean(
                    [
                        laplacian_variance(rgb64[b, idx])
                        for b in range(eval_init.shape[0])
                    ]
                )
            )
            entry = {
                "frame": idx + 1,
                "latent_std": round(std_t, 4),
                "std_drift": round(abs(std_t - real_std), 4),
                "mean_drift": round(abs(mean_t - real_mean), 4),
                "sharpness": round(sharp_t, 5),
            }
            if idx < 32:
                entry["psnr_vs_oracle_db"] = round(
                    psnr_db(rgb64[:, idx], oracle_rgbs_32[:, idx]), 2
                )
                entry["latent_l1_vs_oracle"] = round(
                    float(np.mean(np.abs(lat64[:, idx] - eval_oracle_32[:, idx]))), 4
                )
            horizon[f"t{idx + 1}"] = entry

        entry_res = {
            "label": label,
            "onnx_path": str(path),
            "onnx_mb": round(path.stat().st_size / 1e6, 2),
            "dit_passes_per_frame": dit_passes,
            "metal_v1": fps_metal,
            "wasm_v1": fps_wasm,
            "metal_v0": fps_metal_v0,
            "wasm_v0": fps_wasm_v0,
            "controllability": ctrl,
            "psnr_f1_db": horizon["t1"]["psnr_vs_oracle_db"],
            "psnr_1_16_db": round(psnr_db(rgb64[:, :16], oracle_rgbs_32[:, :16]), 2),
            "psnr_1_32_db": round(psnr_db(rgb64[:, :32], oracle_rgbs_32[:, :32]), 2),
            "std_drift_t64": horizon["t64"]["std_drift"],
            "sharpness_t64": horizon["t64"]["sharpness"],
            "horizon": horizon,
        }
        results["models"][key] = entry_res
        print(
            f"  Metal WebGPU: {fps_metal['e2e_fps']:.1f} FPS ({fps_metal['e2e_median_ms']:.2f} ms, "
            f"step={fps_metal['step_median_ms']:.2f} ms, dec={fps_metal['decoder_median_ms']:.2f} ms)",
            flush=True,
        )
        print(
            f"  WASM CPU:     {fps_wasm['e2e_fps']:.2f} FPS ({fps_wasm['e2e_median_ms']:.1f} ms)",
            flush=True,
        )
        print(
            f"  Quality:      f1_PSNR={entry_res['psnr_f1_db']:.2f} dB, "
            f"1-16_PSNR={entry_res['psnr_1_16_db']:.2f} dB, "
            f"t64_std_drift={entry_res['std_drift_t64']:.4f}, "
            f"t64_sharp={entry_res['sharpness_t64']:.5f}, ctrl={ctrl}",
            flush=True,
        )

        short_label = f"{label}\n{fps_metal['e2e_fps']:.1f} FPS Metal\n({dit_passes} DiT pass{'es' if dit_passes > 1 else ''})"
        filmstrip_rows_64.append((short_label, rgb64[0]))
        filmstrip_rows_32.append((short_label, rgb64[0]))

    res_path = out_dir / "eval_results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[Saved] {res_path}", flush=True)

    make_filmstrip(
        filmstrip_rows_64, [0, 3, 7, 15, 31, 63], out_dir / "filmstrip_64f.png"
    )
    make_filmstrip(
        filmstrip_rows_32, [0, 3, 7, 15, 31], out_dir / "filmstrip_vs_oracle.png"
    )


if __name__ == "__main__":
    main()
