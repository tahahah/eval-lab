"""Evaluate TinyPixelShuffleDecoder vs Ground Truth and FT-TAESD (viewer baseline)."""

import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from model import (
    DecoderSpec,
    TinyPixelShuffleDecoder,
    count_macs_by_resolution,
    crispness_loss,
    transform_frame,
)
from PIL import Image, ImageDraw

SANA_ROOT = Path("/Users/taha/Repos/sana-fork")
HELD_OUT_PARQUET = (
    SANA_ROOT
    / "datasets/realtime/data/episode_0_episode_19/train-00000-of-00001.parquet"
)
FT_TAESD_PATH = SANA_ROOT / "datasets/realtime/vae/taesd_finetuned.pth"
STEP_ONNX_PATH = SANA_ROOT / "web/dist/step.onnx"


def gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel.repeat(3, 1, 1, 1)


def batch_ssim(x: torch.Tensor, y: torch.Tensor) -> float:
    win = gaussian_window().to(x.device)
    pad = 5
    mu_x = F.conv2d(x, win, padding=pad, groups=3)
    mu_y = F.conv2d(y, win, padding=pad, groups=3)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = F.conv2d(x * x, win, padding=pad, groups=3) - mu_x2
    sig_y2 = F.conv2d(y * y, win, padding=pad, groups=3) - mu_y2
    sig_xy = F.conv2d(x * y, win, padding=pad, groups=3) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    return (num / den).mean().item()


def pair_metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    """Compute image quality metrics for pred [N,3,H,W] vs ref [N,3,H,W] in [0,1]."""
    diff = (pred - ref).abs()
    mse = diff.pow(2).mean().item()
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    l1 = diff.mean().item()
    bright = (ref.amax(dim=1, keepdim=True) > 0.15).float()
    bright_l1 = ((diff * bright).sum() / (bright.sum() * 3.0 + 1e-8)).item()
    loss, _, edge_l1 = crispness_loss(pred, ref)
    ssim_vals = [
        batch_ssim(pred[i : i + 32], ref[i : i + 32]) for i in range(0, len(pred), 32)
    ]
    p99 = float(np.quantile(diff.cpu().numpy(), 0.99))
    return {
        "psnr_db": round(psnr, 3),
        "ssim": round(float(np.mean(ssim_vals)), 5),
        "l1": round(l1, 5),
        "bright_l1": round(bright_l1, 5),
        "edge_l1": round(edge_l1, 5),
        "crispness_loss": round(loss.item(), 5),
        "p99_abs_err": round(p99, 5),
    }


def tensor_to_u8(img: torch.Tensor) -> np.ndarray:
    return (
        (img.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0)
        .round()
        .astype(np.uint8)
    )


def diff_heatmap_u8(a: torch.Tensor, b: torch.Tensor, gain: float = 5.0) -> np.ndarray:
    return tensor_to_u8(((a - b).abs() * gain).clamp(0.0, 1.0))


def add_header(
    grid: np.ndarray, labels: list[str], col_w: int, gap: int
) -> Image.Image:
    header_h = 28
    canvas = Image.new("RGB", (grid.shape[1], grid.shape[0] + header_h), (24, 24, 28))
    canvas.paste(Image.fromarray(grid), (0, header_h))
    draw = ImageDraw.Draw(canvas)
    for idx, text in enumerate(labels):
        x = idx * (col_w + gap) + 8
        draw.text((x, 7), text, fill=(240, 240, 245))
    return canvas


def save_grid(
    rows_imgs: list[list[np.ndarray]],
    col_labels: list[str],
    out_path: Path,
    gap: int = 4,
) -> None:
    h, w, _ = rows_imgs[0][0].shape
    vsep = np.full((h, gap, 3), 45, dtype=np.uint8)
    row_strips: list[np.ndarray] = []
    for imgs in rows_imgs:
        parts: list[np.ndarray] = []
        for idx, im in enumerate(imgs):
            if idx > 0:
                parts.append(vsep)
            parts.append(im)
        row_strips.append(np.concatenate(parts, axis=1))
    hsep = np.full((gap, row_strips[0].shape[1], 3), 45, dtype=np.uint8)
    body_parts: list[np.ndarray] = []
    for idx, strip in enumerate(row_strips):
        if idx > 0:
            body_parts.append(hsep)
        body_parts.append(strip)
    body = np.concatenate(body_parts, axis=0)
    add_header(body, col_labels, w, gap).save(out_path)


def load_held_out_episodes() -> tuple[list[int], list[bytes]]:
    table = pq.read_table(HELD_OUT_PARQUET, columns=["episode", "frame_image"])
    episodes = table["episode"].to_pylist()
    raw_imgs = [item["bytes"] for item in table["frame_image"].to_pylist()]
    return episodes, raw_imgs


@torch.no_grad()
def decode_batched(
    decoder: torch.nn.Module, latents: torch.Tensor, device: torch.device
) -> torch.Tensor:
    outs: list[torch.Tensor] = []
    for start in range(0, len(latents), 32):
        end = min(start + 32, len(latents))
        zb = latents[start:end].to(device)
        outs.append(decoder(zb).clamp(0.0, 1.0).cpu())
    return torch.cat(outs, dim=0)


def run_rollouts(
    step_sess: ort.InferenceSession,
    seed_histories: list[torch.Tensor],
    rollout_len: int,
) -> list[torch.Tensor]:
    """Run autoregressive 2-step Sana rollouts; returns list of [rollout_len, 4, 32, 32]."""
    rng = np.random.default_rng(1234)
    action_cycle = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 0, 0]
    all_rollouts: list[torch.Tensor] = []
    for hist0 in seed_histories:
        buf = [hist0[i : i + 1].numpy().astype(np.float32) for i in range(3)]
        gen_latents: list[torch.Tensor] = []
        for t in range(rollout_len):
            act_idx = action_cycle[t % len(action_cycle)]
            action = np.zeros((1, 5), dtype=np.float32)
            action[0, act_idx] = 1.0
            noise = rng.standard_normal((1, 4, 32, 32), dtype=np.float32)
            history = np.concatenate(buf[-3:], axis=1)
            (next_z,) = step_sess.run(
                ["latent"], {"history": history, "action": action, "noise": noise}
            )
            buf.append(next_z)
            gen_latents.append(torch.from_numpy(next_z[0]))
        all_rollouts.append(torch.stack(gen_latents, dim=0))
    return all_rollouts


def export_onnx(model: TinyPixelShuffleDecoder, out_path: Path) -> float:
    model_cpu = model.eval().cpu()
    sample = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(7))
    torch.onnx.export(
        model_cpu,
        (sample,),
        str(out_path),
        input_names=["latent"],
        output_names=["rgb"],
        opset_version=18,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    (onnx_out,) = sess.run(["rgb"], {"latent": sample.numpy()})
    with torch.no_grad():
        pt_out = model_cpu(sample).numpy()
    max_err = float(np.abs(onnx_out - pt_out).max())
    assert max_err < 1e-4, f"ONNX parity mismatch: {max_err}"
    return max_err


def main() -> None:
    assert len(sys.argv) == 2, "Usage: eval_decoder.py <checkpoint_dir>"
    run_dir = Path(sys.argv[1]).resolve()
    ckpt_path = run_dir / "best.pt"
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = DecoderSpec(**ckpt["spec"])
    ps_dec = TinyPixelShuffleDecoder(spec)
    ps_dec.load_state_dict(ckpt["state_dict"])
    ps_dec = ps_dec.to(device).eval()

    stock_vae = (
        AutoencoderTiny.from_pretrained("madebyollin/taesd", local_files_only=True)
        .to(device)
        .eval()
    )
    ft_vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", local_files_only=True)
    ft_sd = torch.load(FT_TAESD_PATH, map_location="cpu", weights_only=False)[
        "vae_state_dict"
    ]
    ft_vae.load_state_dict(ft_sd)
    ft_vae = ft_vae.to(device).eval()

    # Model complexity & ONNX export
    ps_params = sum(p.numel() for p in ps_dec.parameters())
    taesd_params = sum(p.numel() for p in ft_vae.decoder.parameters())
    ps_macs = count_macs_by_resolution(TinyPixelShuffleDecoder(spec).eval())
    taesd_macs = count_macs_by_resolution(
        AutoencoderTiny.from_pretrained(
            "madebyollin/taesd", local_files_only=True
        ).decoder.eval()
    )
    onnx_path = run_dir / "decoder_ps.onnx"
    trained_cpu = TinyPixelShuffleDecoder(spec)
    trained_cpu.load_state_dict(ckpt["state_dict"])
    onnx_max_err = export_onnx(trained_cpu, onnx_path)

    # Load strictly held-out shard (episodes 0..19)
    episodes, raw_imgs = load_held_out_episodes()
    n_total = len(raw_imgs)
    sample_indices = np.linspace(15, n_total - 5, 300, dtype=int).tolist()
    gt_frames = torch.stack(
        [
            transform_frame(Image.open(io.BytesIO(raw_imgs[i])), 256)
            for i in sample_indices
        ],
        dim=0,
    )
    with torch.no_grad():
        clean_latents_parts: list[torch.Tensor] = []
        for start in range(0, len(gt_frames), 32):
            xb = gt_frames[start : start + 32].to(device)
            clean_latents_parts.append(stock_vae.encoder(xb).cpu())
        clean_latents = torch.cat(clean_latents_parts, dim=0)

    stock_clean = decode_batched(stock_vae.decoder, clean_latents, device)
    viewer_clean = decode_batched(ft_vae.decoder, clean_latents, device)
    ps_clean = decode_batched(ps_dec, clean_latents, device)

    clean_results = {
        "stock_taesd_vs_gt": pair_metrics(stock_clean, gt_frames),
        "ft_taesd_viewer_vs_gt": pair_metrics(viewer_clean, gt_frames),
        "tiny_ps_vs_gt": pair_metrics(ps_clean, gt_frames),
        "tiny_ps_vs_ft_taesd_viewer": pair_metrics(ps_clean, viewer_clean),
    }

    # Save clean visual comparison (6 diverse gameplay frames)
    vis_ids = [10, 60, 120, 180, 230, 280]
    clean_rows = [
        [
            tensor_to_u8(gt_frames[i]),
            tensor_to_u8(viewer_clean[i]),
            tensor_to_u8(ps_clean[i]),
            diff_heatmap_u8(ps_clean[i], viewer_clean[i], gain=5.0),
        ]
        for i in vis_ids
    ]
    save_grid(
        clean_rows,
        [
            "Ground Truth",
            "FT-TAESD (Viewer)",
            "Tiny PixelShuffle(2)",
            "5x Diff vs Viewer",
        ],
        run_dir / "clean_comparison.png",
    )

    # Eval B: Diffusion-generated latents (30-frame rollouts across 5 held-out episodes)
    ep_starts: dict[int, int] = {}
    for idx, ep in enumerate(episodes):
        if ep not in ep_starts:
            ep_starts[ep] = idx
    chosen_eps = [ep for ep in (0, 4, 8, 12, 16) if ep in ep_starts]
    seed_histories: list[torch.Tensor] = []
    with torch.no_grad():
        for ep in chosen_eps:
            base = ep_starts[ep] + 10  # skip initial black frames into live maze
            imgs = torch.stack(
                [
                    transform_frame(Image.open(io.BytesIO(raw_imgs[base + k])), 256)
                    for k in range(3)
                ],
                dim=0,
            ).to(device)
            seed_histories.append(stock_vae.encoder(imgs).cpu())

    step_sess = ort.InferenceSession(
        str(STEP_ONNX_PATH), providers=["CPUExecutionProvider"]
    )
    rollouts = run_rollouts(step_sess, seed_histories, rollout_len=30)
    all_gen_z = torch.cat(rollouts, dim=0)  # [150, 4, 32, 32]
    viewer_gen = decode_batched(ft_vae.decoder, all_gen_z, device)
    ps_gen = decode_batched(ps_dec, all_gen_z, device)
    stock_gen = decode_batched(stock_vae.decoder, all_gen_z, device)

    # Temporal continuity & "last perceived viewer image" checks per rollout
    viewer_self_delta: list[float] = []
    ps_self_delta: list[float] = []
    ps_to_last_viewer_delta: list[float] = []
    viewer_to_last_viewer_delta: list[float] = []
    per_t_psnr: list[float] = []

    offset = 0
    rollout_len = 30
    ps_rollout_frames: list[torch.Tensor] = []
    viewer_rollout_frames: list[torch.Tensor] = []
    for _ in chosen_eps:
        v_seq = viewer_gen[offset : offset + rollout_len]
        p_seq = ps_gen[offset : offset + rollout_len]
        viewer_rollout_frames.append(v_seq)
        ps_rollout_frames.append(p_seq)
        viewer_self_delta.append((v_seq[1:] - v_seq[:-1]).abs().mean().item())
        ps_self_delta.append((p_seq[1:] - p_seq[:-1]).abs().mean().item())
        # Continuity from the literal last perceived viewer image v_seq[t-1] -> next frame
        ps_to_last_viewer_delta.append((p_seq[1:] - v_seq[:-1]).abs().mean().item())
        viewer_to_last_viewer_delta.append((v_seq[1:] - v_seq[:-1]).abs().mean().item())
        offset += rollout_len

    for t in range(rollout_len):
        v_t = torch.stack([seq[t] for seq in viewer_rollout_frames], dim=0)
        p_t = torch.stack([seq[t] for seq in ps_rollout_frames], dim=0)
        mse_t = (p_t - v_t).pow(2).mean().item()
        per_t_psnr.append(round(-10.0 * math.log10(max(mse_t, 1e-12)), 2))

    rollout_results = {
        "n_episodes": len(chosen_eps),
        "rollout_len": rollout_len,
        "total_generated_frames": int(all_gen_z.shape[0]),
        "tiny_ps_vs_ft_taesd_viewer": pair_metrics(ps_gen, viewer_gen),
        "stock_taesd_vs_ft_taesd_viewer": pair_metrics(stock_gen, viewer_gen),
        "temporal_l1_viewer_to_viewer": round(float(np.mean(viewer_self_delta)), 5),
        "temporal_l1_ps_to_ps": round(float(np.mean(ps_self_delta)), 5),
        "temporal_l1_ps_from_last_viewer": round(
            float(np.mean(ps_to_last_viewer_delta)), 5
        ),
        "psnr_step_1_10_20_30": {
            "t1": per_t_psnr[0],
            "t10": per_t_psnr[9],
            "t20": per_t_psnr[19],
            "t30": per_t_psnr[29],
        },
    }

    # Save generated rollout comparison visual (episode 0 rollout at t=1,5,10,15,20,25,30)
    pick_steps = [0, 4, 9, 14, 19, 24, 29]
    v0 = viewer_rollout_frames[0]
    p0 = ps_rollout_frames[0]
    rollout_rows = [
        [tensor_to_u8(v0[t]) for t in pick_steps],
        [tensor_to_u8(p0[t]) for t in pick_steps],
        [diff_heatmap_u8(p0[t], v0[t], gain=5.0) for t in pick_steps],
    ]
    save_grid(
        rollout_rows,
        [f"t={t + 1}" for t in pick_steps],
        run_dir / "rollout_vs_viewer.png",
    )

    # Save 4x zoomed crispness crops (walls, pellets, Pac-Man, ghosts)
    def zoom_crop(img: torch.Tensor, y0: int, x0: int, sz: int = 64) -> np.ndarray:
        crop = tensor_to_u8(img[:, y0 : y0 + sz, x0 : x0 + sz])
        return np.array(
            Image.fromarray(crop).resize((256, 256), Image.Resampling.NEAREST)
        )

    zoom_rows = [
        [
            zoom_crop(gt_frames[60], 96, 96),
            zoom_crop(viewer_clean[60], 96, 96),
            zoom_crop(ps_clean[60], 96, 96),
            diff_heatmap_u8(
                F.interpolate(
                    ps_clean[60:61, :, 96:160, 96:160], scale_factor=4, mode="nearest"
                )[0],
                F.interpolate(
                    viewer_clean[60:61, :, 96:160, 96:160],
                    scale_factor=4,
                    mode="nearest",
                )[0],
                gain=5.0,
            ),
        ],
        [
            zoom_crop(v0[9], 96, 96),
            zoom_crop(v0[9], 96, 96),
            zoom_crop(p0[9], 96, 96),
            diff_heatmap_u8(
                F.interpolate(
                    p0[9:10, :, 96:160, 96:160], scale_factor=4, mode="nearest"
                )[0],
                F.interpolate(
                    v0[9:10, :, 96:160, 96:160], scale_factor=4, mode="nearest"
                )[0],
                gain=5.0,
            ),
        ],
    ]
    save_grid(
        zoom_rows,
        [
            "Ref (GT top / Viewer bot)",
            "FT-TAESD (Viewer)",
            "Tiny PixelShuffle(2)",
            "5x Diff vs Viewer",
        ],
        run_dir / "zoom_crispness.png",
    )

    summary = {
        "checkpoint_step": int(ckpt["step"]),
        "spec": spec.to_dict(),
        "params": {"tiny_ps": ps_params, "ft_taesd": taesd_params},
        "macs_by_res": {
            "tiny_ps": {str(k): v for k, v in sorted(ps_macs.items())},
            "tiny_ps_total": sum(ps_macs.values()),
            "ft_taesd": {str(k): v for k, v in sorted(taesd_macs.items())},
            "ft_taesd_total": sum(taesd_macs.values()),
            "mac_reduction_x": round(
                sum(taesd_macs.values()) / sum(ps_macs.values()), 2
            ),
        },
        "onnx": {
            "path": str(onnx_path),
            "size_mb": round(onnx_path.stat().st_size / 1e6, 3),
            "max_parity_err": onnx_max_err,
        },
        "clean_heldout": clean_results,
        "generated_rollout_vs_viewer": rollout_results,
    }
    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
