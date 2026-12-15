"""Head-to-head evaluation on held-out REAL PacmanDataset_3 episodes (32f PSNR + 96f/200f survival).

Compares:
  1. Baseline (`step.onnx`, 2-step CFG=4.5)
  2. Teacher-SF 2-step (`step_sf_2step.onnx`)
  3. Teacher-SF 1-step (`step_sf_1step.onnx`)
  4. Real-Data SF v3 (`sf_real_1step_v3/step_sf_real_1step.onnx`, MSE-only ablation)
  5. Real-Data SF 1-step (`sf_real_1step/step_sf_real_1step.onnx`, DMD + sprite conservation)

Outputs:
  - `logs/self_forcing/sf_real_1step/real_eval_results.json`
  - `logs/self_forcing/sf_real_1step/filmstrip_vs_real_gt.png`
  - `logs/self_forcing/sf_real_1step/filmstrip_long_horizon_200f.png`
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw, ImageFont

EVAL_LAB_ROOT = Path(__file__).resolve().parents[2]
SANA_ROOT = Path("/Users/taha/Repos/sana-fork")
SF_LOGS = EVAL_LAB_ROOT / "logs/self_forcing"
REAL_DIR = SF_LOGS / "sf_real_1step"
DECODER_ONNX = (
    EVAL_LAB_ROOT / "logs/pacman_decoder/ps_m_20261213_142614/decoder_ps.onnx"
)
ACTIVE_PATTERN = [3] * 12 + [1] * 10 + [4] * 12 + [2] * 10

MODELS = [
    ("baseline", "Baseline (2-step CFG=4.5)", SANA_ROOT / "web/dist/step.onnx"),
    ("sf_teacher_2step", "Teacher-SF 2-step", SF_LOGS / "sf_2step/step_sf_2step.onnx"),
    ("sf_teacher_1step", "Teacher-SF 1-step", SF_LOGS / "sf_1step/step_sf_1step.onnx"),
    (
        "sf_real_v3_mse",
        "Real-SF v3 (MSE only)",
        SF_LOGS / "sf_real_1step_v3/step_sf_real_1step.onnx",
    ),
    ("sf_real_1step", "Real-Data SF 1-step", REAL_DIR / "step_sf_real_1step.onnx"),
]


def psnr(mse: float, peak: float) -> float:
    return 10.0 * math.log10((peak * peak) / max(mse, 1e-10))


def decode_rgb(dec: ort.InferenceSession, latent: np.ndarray) -> np.ndarray:
    (rgb,) = dec.run(["rgb"], {"latent": latent.astype(np.float32)})
    return np.clip(rgb, 0.0, 1.0)


def count_yellow_px(rgb: np.ndarray) -> int:
    maze = rgb[:, :236, :]
    yellow = (maze[0] > 0.70) & (maze[1] > 0.65) & (maze[2] < 0.25)
    return int(yellow.sum())


def eval_model_on_real(
    step_path: Path,
    dec: ort.InferenceSession,
    eval_lats: np.ndarray,
    eval_acts: np.ndarray,
    eval_noises: np.ndarray,
    ext_noises: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    assert step_path.is_file(), f"Missing ONNX model: {step_path}"
    sess = ort.InferenceSession(str(step_path), providers=["CPUExecutionProvider"])
    n_clips, total_len = eval_lats.shape[0], eval_lats.shape[1]
    rollout_len = total_len - 3
    eye5 = np.eye(5, dtype=np.float32)

    preds = np.zeros((n_clips, rollout_len, 4, 32, 32), dtype=np.float32)
    y32_list: list[int] = []
    y96_list: list[int] = []
    for c in range(n_clips):
        hist = eval_lats[c, :3].reshape(1, 12, 32, 32).astype(np.float32).copy()
        for k in range(rollout_len):
            act = eye5[int(eval_acts[c, 2 + k]) : int(eval_acts[c, 2 + k]) + 1]
            z = eval_noises[c, k : k + 1].astype(np.float32)
            (lat,) = sess.run(["latent"], {"history": hist, "action": act, "noise": z})
            preds[c, k] = lat[0]
            hist[:, :8] = hist[:, 4:]
            hist[:, 8:] = lat
        y32_list.append(count_yellow_px(decode_rgb(dec, preds[c, -1:])[0]))

        z_last = preds[c, -1:]
        for k in range(64):
            a_val = ACTIVE_PATTERN[k % len(ACTIVE_PATTERN)]
            (z_last,) = sess.run(
                ["latent"],
                {
                    "history": hist,
                    "action": eye5[a_val : a_val + 1],
                    "noise": ext_noises[c, k : k + 1],
                },
            )
            hist[:, :8] = hist[:, 4:]
            hist[:, 8:] = z_last
        y96_list.append(count_yellow_px(decode_rgb(dec, z_last)[0]))

    gt = eval_lats[:, 3:].astype(np.float32)
    lat_f1 = psnr(float(np.mean((preds[:, 0] - gt[:, 0]) ** 2)), 6.0)
    lat_16 = psnr(float(np.mean((preds[:, :16] - gt[:, :16]) ** 2)), 6.0)
    lat_32 = psnr(float(np.mean((preds - gt) ** 2)), 6.0)

    rgb_mses_f1, rgb_mses_f8, rgb_mses_f16, rgb_mses_f32 = [], [], [], []
    for c in range(n_clips):
        for idx, bucket in (
            (0, rgb_mses_f1),
            (7, rgb_mses_f8),
            (15, rgb_mses_f16),
            (31, rgb_mses_f32),
        ):
            p_rgb = decode_rgb(dec, preds[c, idx : idx + 1])
            g_rgb = decode_rgb(dec, gt[c, idx : idx + 1])
            bucket.append(float(np.mean((p_rgb - g_rgb) ** 2)))

    gt_std = float(gt[:, -1].std())
    pred_std = float(preds[:, -1].std())
    metrics = {
        "lat_f1_psnr": round(lat_f1, 2),
        "lat_16f_psnr": round(lat_16, 2),
        "lat_32f_psnr": round(lat_32, 2),
        "rgb_f1_psnr": round(psnr(float(np.mean(rgb_mses_f1)), 1.0), 2),
        "rgb_f8_psnr": round(psnr(float(np.mean(rgb_mses_f8)), 1.0), 2),
        "rgb_f16_psnr": round(psnr(float(np.mean(rgb_mses_f16)), 1.0), 2),
        "rgb_f32_psnr": round(psnr(float(np.mean(rgb_mses_f32)), 1.0), 2),
        "f32_std_drift": round(abs(pred_std - gt_std), 4),
        "pac_alive_32": round(sum(y >= 20 for y in y32_list) / n_clips, 3),
        "pac_y32": round(float(np.median(y32_list)), 1),
        "pac_alive_96": round(sum(y >= 20 for y in y96_list) / n_clips, 3),
        "pac_y96": round(float(np.median(y96_list)), 1),
    }
    return metrics, preds


def render_grid(
    dec: ort.InferenceSession,
    rows: list[tuple[str, np.ndarray]],
    steps: list[int],
    out_path: Path,
    highlight_rows: set[int],
) -> None:
    tile = 216
    pad = 10
    label_w = 215
    header_h = 44

    width = label_w + len(steps) * (tile + pad) + pad
    height = header_h + len(rows) * (tile + pad) + pad
    canvas = Image.new("RGB", (width, height), (15, 17, 23))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for col, s in enumerate(steps):
        x = label_w + col * (tile + pad) + pad + 8
        draw.text((x, 14), f"t = {s + 1}", fill=(225, 230, 240), font=font)

    for r_idx, (label, seq) in enumerate(rows):
        y = header_h + r_idx * (tile + pad)
        color = (110, 231, 183) if r_idx in highlight_rows else (200, 206, 218)
        draw.text((14, y + tile // 2 - 8), label, fill=color, font=font)
        for col, s in enumerate(steps):
            rgb = decode_rgb(dec, seq[s : s + 1])[0]
            arr = (np.transpose(rgb, (1, 2, 0)) * 255.0).round().astype(np.uint8)
            img = Image.fromarray(arr).resize((tile, tile), Image.Resampling.NEAREST)
            x = label_w + col * (tile + pad) + pad
            canvas.paste(img, (x, y))

    canvas.save(out_path)
    print(f"[Filmstrip] Saved {out_path}", flush=True)


def run_200f_seed_filmstrip(dec: ort.InferenceSession, out_path: Path) -> None:
    seed = torch.load(
        SANA_ROOT / "datasets/pacman_seed.pt", map_location="cpu", weights_only=False
    )
    init_lats = seed["latents"][:3].numpy().astype(np.float32)
    rng = np.random.default_rng(42)
    noises = rng.standard_normal((200, 1, 4, 32, 32)).astype(np.float32)
    eye5 = np.eye(5, dtype=np.float32)

    rows: list[tuple[str, np.ndarray]] = []
    for _, label, onnx_path in MODELS:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        hist = init_lats.reshape(1, 12, 32, 32).copy()
        seq = np.zeros((200, 4, 32, 32), dtype=np.float32)
        for t in range(200):
            a = ACTIVE_PATTERN[t % len(ACTIVE_PATTERN)]
            (lat,) = sess.run(
                ["latent"],
                {"history": hist, "action": eye5[a : a + 1], "noise": noises[t]},
            )
            seq[t] = lat[0]
            hist[:, :8] = hist[:, 4:]
            hist[:, 8:] = lat
        rows.append((label, seq))

    render_grid(
        dec=dec,
        rows=rows,
        steps=[0, 31, 63, 99, 149, 199],
        out_path=out_path,
        highlight_rows={len(rows) - 1},
    )


def main() -> None:
    eval_path = REAL_DIR / "eval_real_clips.pt"
    assert eval_path.is_file(), f"Missing {eval_path}"
    assert DECODER_ONNX.is_file(), f"Missing {DECODER_ONNX}"

    ev = torch.load(eval_path, map_location="cpu", weights_only=False)
    eval_lats = ev["lats"].numpy().astype(np.float32)
    eval_acts = ev["acts"].numpy().astype(np.int64)
    eval_noises = ev["noises"].numpy().astype(np.float32)
    ext_noises = (
        torch.randn(
            len(eval_lats),
            64,
            4,
            32,
            32,
            generator=torch.Generator().manual_seed(77777),
        )
        .numpy()
        .astype(np.float32)
    )

    dec = ort.InferenceSession(str(DECODER_ONNX), providers=["CPUExecutionProvider"])
    results: dict[str, dict[str, float]] = {}
    pred_rows: list[tuple[str, np.ndarray]] = []
    for slug, label, onnx_path in MODELS:
        print(
            f"[Eval] Running {label} on {len(eval_lats)} held-out real episodes (32f+96f)...",
            flush=True,
        )
        metrics, preds = eval_model_on_real(
            onnx_path, dec, eval_lats, eval_acts, eval_noises, ext_noises
        )
        results[slug] = metrics
        pred_rows.append((label, preds))
        print(f"  {slug}: {json.dumps(metrics)}", flush=True)

    out_json = REAL_DIR / "real_eval_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    clip_idx = min(6, len(eval_lats) - 1)
    render_grid(
        dec=dec,
        rows=[("Real Pac-Man GT", eval_lats[clip_idx, 3:])]
        + [(label, preds[clip_idx]) for label, preds in pred_rows],
        steps=[0, 3, 7, 15, 31],
        out_path=REAL_DIR / "filmstrip_vs_real_gt.png",
        highlight_rows={0, len(pred_rows)},
    )
    run_200f_seed_filmstrip(dec, REAL_DIR / "filmstrip_long_horizon_200f.png")


if __name__ == "__main__":
    main()
