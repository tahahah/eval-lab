"""Real-data streaming Self Forcing (arXiv:2506.08009) for 1-step CFG-free Sana Pac-Man.

Streams contiguous real episodes from `Tahahah/PacmanDataset_3` through a bounded
ring buffer with background HTTP prefetch (never downloads the full dataset), encodes
frames on GPU with frozen TAESD, and trains a 1-step CFG-free autoregressive generator:
  1. Short-horizon (k=0..2) foreground/motion-weighted latent + RGB supervision
     (25x-30x weight on yellow Pac-Man + ghosts; ZERO pixel regression on k >= 3
     to eliminate long-horizon regression-to-the-mean sprite erasure)
  2. Online Real-Data DMD (s_real - s_fake) across 12-frame autoregressive self-rollouts
     with `real_score` fine-tuned online on the streaming real Pac-Man buffer
  3. Dual Latent Temporal + RGB Global/PatchGAN discriminator (with max-pool sprite
     presence head) enforcing crisp sprites at every horizon
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("DPM_TQDM", "True")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from datasets import load_dataset
from diffusers import AutoencoderTiny
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval, spectral_norm
from torchvision import transforms

SANA_ROOT = Path(os.environ.get("SANA_ROOT", "/opt/sana"))
sys.path.insert(0, str(SANA_ROOT))

from app.webui_pacman import (
    ACTION_TO_IDX,
    build_inference_model,
    load_checkpoint_into_model,
    load_config,
)
from scripts.export_web import FastGLUMBConv, FastLiteLA, temporal_conv

NUM_ACTIONS = 5
CTX_FRAMES = 3
REG_HORIZON = 1
CFG_REAL_SCORE = 4.5
GT_PACMAN_PX = 89.0
ACTIVE_PATTERN = [3] * 12 + [1] * 10 + [4] * 12 + [2] * 10

MAX_STREAM_RETRIES = 5
MAX_PREFILL_ITERS = 400
MAX_EVAL_FETCH_ITERS = 400
MAX_PRODUCER_CHUNKS = 2000


def make_square(image):
    w, h = image.size
    m = max(w, h)
    pad = [(m - w) // 2, (m - h) // 2, (m - w + 1) // 2, (m - h + 1) // 2]
    return transforms.functional.pad(image, pad, fill=0, padding_mode="constant")


FRAME_TRANSFORM = transforms.Compose(
    [
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Lambda(make_square),
        transforms.Resize(256),
        transforms.functional.hflip,
        transforms.Lambda(lambda img: img.rotate(90, expand=True)),
        transforms.ToTensor(),
    ]
)


def build_base_model(
    ckpt_path: Path, ft_decoder_path: Path, work_dir: Path, device: torch.device
) -> tuple[nn.Module, AutoencoderTiny]:
    assert ckpt_path.is_file(), f"Missing Sana checkpoint: {ckpt_path}"
    assert ft_decoder_path.is_file(), f"Missing TAESD decoder: {ft_decoder_path}"
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(SANA_ROOT / "configs/sana_config/512ms/Sana_pacman.yaml"))
    cfg.work_dir = str(work_dir)
    cfg.vae.finetuned_decoder = str(ft_decoder_path)
    model, vae = build_inference_model(cfg, str(device))
    load_checkpoint_into_model(model, str(ckpt_path), cfg, str(device))
    model.sana.y_embedder.uncond_prob = 0.0
    with torch.no_grad():
        h = torch.zeros(1, 12, 32, 32, device=device)
        z = torch.zeros(1, 4, 32, 32, device=device)
        t = torch.full((1,), 1000.0, device=device)
        y = torch.zeros(1, 1, 3, NUM_ACTIONS, device=device)
        model(z, t, y, obs_latent=model.encode_obs(h))
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return model, vae


def set_train_frozen_bn(model: nn.Module) -> None:
    model.train()
    for mod in model.modules():
        if isinstance(mod, nn.modules.batchnorm._BatchNorm):
            mod.eval()


def action_to_cond(action_ids: torch.Tensor) -> torch.Tensor:
    one_hot = F.one_hot(action_ids.long(), NUM_ACTIONS).float()
    return (
        one_hot.view(-1, 1, 1, NUM_ACTIONS).expand(-1, 1, 3, NUM_ACTIONS).contiguous()
    )


def predict_1step(
    model: nn.Module,
    history: torch.Tensor,
    action_ids: torch.Tensor,
    noise: torch.Tensor,
) -> torch.Tensor:
    bsz = history.shape[0]
    obs = model.encode_obs(history)
    y = action_to_cond(action_ids)
    t = torch.full((bsz,), 1000.0, device=history.device, dtype=history.dtype)
    v = model(noise, t, y, obs_latent=obs)
    return noise - v


@torch.no_grad()
def velocity_cfg(
    score_net: nn.Module,
    x_noisy: torch.Tensor,
    t: torch.Tensor,
    action_ids: torch.Tensor,
    history: torch.Tensor,
    cfg_scale: float = CFG_REAL_SCORE,
) -> torch.Tensor:
    obs = score_net.encode_obs(history)
    cond = action_to_cond(action_ids)
    uncond = torch.zeros_like(cond)
    v_u, v_c = score_net(
        torch.cat([x_noisy, x_noisy], dim=0),
        torch.cat([t, t], dim=0),
        torch.cat([uncond, cond], dim=0),
        obs_latent=torch.cat([obs, obs], dim=0),
    ).chunk(2, dim=0)
    return v_u + cfg_scale * (v_c - v_u)


def extract_sprite_masks(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(pacman_mask, ghost_mask)` as float tensors `(B, 1, 256, 256)` in maze region."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    in_maze = torch.zeros_like(r)
    in_maze[:, :, :236, :] = 1.0
    pac = ((r > 0.65) & (g > 0.60) & (b < 0.30)).float() * in_maze
    blue_wall = (b > 0.45) & (r < 0.35) & (g < 0.35)
    bright_non_wall = ((r > 0.55) | (g > 0.55)) & (~blue_wall)
    ghost = (bright_non_wall.float() * in_maze - pac).clamp(0.0, 1.0)
    return pac, ghost


def count_pacman_yellow(rgb: torch.Tensor) -> torch.Tensor:
    """Count bright yellow Pac-Man pixels inside the maze per batch element `(B,)`."""
    maze = rgb[:, :, :236, :]
    yellow = (maze[:, 0] > 0.70) & (maze[:, 1] > 0.65) & (maze[:, 2] < 0.25)
    return yellow.flatten(1).sum(dim=1).float()


def sprite_mass_loss(rgb_hat: torch.Tensor, rgb_gt: torch.Tensor) -> torch.Tensor:
    """Translation-invariant soft Pac-Man + ghost mass conservation (zero blur bias)."""

    def _masses(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = rgb[:, :, :236, :]
        r, g, b = m[:, 0], m[:, 1], m[:, 2]
        pac = (
            torch.sigmoid((r - 0.65) * 15.0)
            * torch.sigmoid((g - 0.60) * 15.0)
            * torch.sigmoid((0.30 - b) * 15.0)
        )
        not_blue = torch.sigmoid((0.45 - b) * 12.0) + torch.sigmoid((r - 0.55) * 12.0)
        bright = torch.sigmoid((torch.maximum(r, g) - 0.55) * 12.0)
        ghost = (bright * not_blue.clamp(0.0, 1.0) - pac).clamp(0.0, 1.0)
        return pac.flatten(1).sum(dim=1), ghost.flatten(1).sum(dim=1)

    p_pac, p_ghost = _masses(rgb_hat)
    with torch.no_grad():
        g_pac, g_ghost = _masses(rgb_gt)
    l_pac = F.smooth_l1_loss(p_pac / GT_PACMAN_PX, g_pac / GT_PACMAN_PX, beta=0.1)
    l_ghost = F.smooth_l1_loss(p_ghost / 600.0, g_ghost / 600.0, beta=0.1)
    return l_pac + 0.3 * l_ghost


class StreamingPacmanBuffer:
    """Streams contiguous Pac-Man clips into a bounded ring buffer with async prefetch."""

    def __init__(
        self,
        vae: AutoencoderTiny,
        device: torch.device,
        clip_len: int,
        capacity: int,
        stride: int,
        chunk_frames: int = 64,
        dataset_name: str = "Tahahah/PacmanDataset_3",
    ) -> None:
        self.vae = vae
        self.device = device
        self.clip_len = clip_len
        self.stride = stride
        self.chunk_frames = chunk_frames
        self.dataset_name = dataset_name
        self.buffer: deque[tuple[torch.Tensor, torch.Tensor]] = deque(maxlen=capacity)
        self.ep_latents: list[torch.Tensor] = []
        self.ep_actions: list[int] = []
        self.current_ep: int | None = None
        self.frames_streamed = 0
        self.clips_produced = 0
        self.stream_iter = self._open_stream()
        self._prefetch_q: queue.Queue[
            tuple[torch.Tensor, list[tuple[int, int, bool]]]
        ] = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _open_stream(self):
        for attempt in range(MAX_STREAM_RETRIES):
            try:
                ds = load_dataset(self.dataset_name, split="train", streaming=True)
                return iter(ds)
            except Exception:
                if attempt == MAX_STREAM_RETRIES - 1:
                    raise
                time.sleep(min(2**attempt, 16))
        raise RuntimeError("Unreachable")

    def _fetch_chunk_cpu(
        self, count: int
    ) -> tuple[torch.Tensor, list[tuple[int, int, bool]]]:
        imgs = []
        meta: list[tuple[int, int, bool]] = []
        for _ in range(count):
            row = None
            for attempt in range(MAX_STREAM_RETRIES):
                try:
                    row = next(self.stream_iter)
                    break
                except StopIteration:
                    self.stream_iter = self._open_stream()
                except Exception:
                    if attempt == MAX_STREAM_RETRIES - 1:
                        raise
                    time.sleep(min(2**attempt, 16))
                    self.stream_iter = self._open_stream()
            assert row is not None
            imgs.append(FRAME_TRANSFORM(row["frame_image"]))
            meta.append((int(row["episode"]), int(row["action"]), bool(row["done"])))
        return torch.stack(imgs, dim=0), meta

    @torch.no_grad()
    def _encode_chunk(self, imgs_cpu: torch.Tensor) -> torch.Tensor:
        imgs = imgs_cpu.to(self.device, non_blocking=True)
        lats = self.vae.encode(imgs).latents
        return lats.to(dtype=torch.float16, device="cpu")

    def _append_chunk(
        self,
        meta: list[tuple[int, int, bool]],
        lats: torch.Tensor,
        target_len: int,
        stride: int,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, (ep, act, done) in enumerate(meta):
            assert 0 <= act < NUM_ACTIONS, f"Unexpected action id: {act}"
            if self.current_ep is not None and ep != self.current_ep:
                self.ep_latents.clear()
                self.ep_actions.clear()
            self.current_ep = ep
            self.ep_latents.append(lats[i])
            self.ep_actions.append(act)
            self.frames_streamed += 1

            n = len(self.ep_latents)
            if n >= target_len and (n - target_len) % stride == 0:
                clip_l = torch.stack(self.ep_latents[-target_len:], dim=0)
                clip_a = torch.tensor(self.ep_actions[-target_len:], dtype=torch.int64)
                out.append((clip_l, clip_a))
                self.clips_produced += 1

            if done:
                self.ep_latents.clear()
                self.ep_actions.clear()
                self.current_ep = None
        return out

    def skip_frames(self, count: int) -> None:
        for _ in range(count):
            for attempt in range(MAX_STREAM_RETRIES):
                try:
                    next(self.stream_iter)
                    break
                except StopIteration:
                    self.stream_iter = self._open_stream()
                except Exception:
                    if attempt == MAX_STREAM_RETRIES - 1:
                        raise
                    time.sleep(min(2**attempt, 16))
                    self.stream_iter = self._open_stream()

    def collect_eval_clips(
        self, num_clips: int, eval_clip_len: int, min_gap: int = 24
    ) -> tuple[torch.Tensor, torch.Tensor]:
        clips: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(MAX_EVAL_FETCH_ITERS):
            if len(clips) >= num_clips:
                break
            imgs_cpu, meta = self._fetch_chunk_cpu(self.chunk_frames)
            lats = self._encode_chunk(imgs_cpu)
            clips.extend(self._append_chunk(meta, lats, eval_clip_len, min_gap))
        assert len(clips) >= num_clips, (
            f"Only collected {len(clips)}/{num_clips} eval clips"
        )
        self.ep_latents.clear()
        self.ep_actions.clear()
        self.current_ep = None
        chosen = clips[:num_clips]
        return (
            torch.stack([c[0] for c in chosen], dim=0),
            torch.stack([c[1] for c in chosen], dim=0),
        )

    def _producer_loop(self) -> None:
        for _ in range(MAX_PRODUCER_CHUNKS):
            if self._stop.is_set():
                return
            chunk = self._fetch_chunk_cpu(self.chunk_frames)
            for _ in range(600):
                if self._stop.is_set():
                    return
                try:
                    self._prefetch_q.put(chunk, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def start_prefetch(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._producer_loop, daemon=True)
        self._thread.start()

    def stop_prefetch(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def drain_prefetched(self, max_chunks: int = 2) -> int:
        added = 0
        for _ in range(max_chunks):
            try:
                imgs_cpu, meta = self._prefetch_q.get_nowait()
            except queue.Empty:
                break
            lats = self._encode_chunk(imgs_cpu)
            for clip in self._append_chunk(meta, lats, self.clip_len, self.stride):
                self.buffer.append(clip)
                added += 1
        return added

    def prefill(self, min_clips: int) -> None:
        self.start_prefetch()
        for _ in range(MAX_PREFILL_ITERS):
            if len(self.buffer) >= min_clips:
                return
            imgs_cpu, meta = self._prefetch_q.get(timeout=120.0)
            lats = self._encode_chunk(imgs_cpu)
            for clip in self._append_chunk(meta, lats, self.clip_len, self.stride):
                self.buffer.append(clip)
        assert len(self.buffer) >= min_clips, (
            f"Prefill reached bound with {len(self.buffer)}/{min_clips} clips"
        )

    def sample_batch(
        self, batch_size: int, rng: np.random.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert len(self.buffer) > 0, "Streaming buffer is empty"
        idx = rng.integers(0, len(self.buffer), size=batch_size)
        lats = torch.stack([self.buffer[int(i)][0] for i in idx], dim=0).to(
            self.device, dtype=torch.float32, non_blocking=True
        )
        acts = torch.stack([self.buffer[int(i)][1] for i in idx], dim=0).to(
            self.device, non_blocking=True
        )
        return lats, acts


class TemporalPatchDiscriminator(nn.Module):
    """PatchGAN on 4-frame latent windows [history, next_frame]."""

    def __init__(self, in_ch: int = 16, base: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(in_ch, base, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, base * 4, 3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, 1, 3, stride=1, padding=1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RgbSpriteDiscriminator(nn.Module):
    """RGB PatchGAN + max-pool global sprite-presence head on 256x256 decoded frames."""

    def __init__(self, base: int = 32) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            spectral_norm(nn.Conv2d(3, base, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base, base * 2, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 2, base * 4, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(base * 4, base * 8, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.patch_head = spectral_norm(nn.Conv2d(base * 8, 1, 3, stride=1, padding=1))
        self.global_head = nn.Sequential(
            spectral_norm(nn.Linear(base * 16, base * 4)),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Linear(base * 4, 1)),
        )

    def forward(self, rgb_01: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(2.0 * rgb_01 - 1.0)
        patch_logits = self.patch_head(feat)
        pooled = torch.cat(
            [feat.amax(dim=(2, 3)), feat.mean(dim=(2, 3))],
            dim=1,
        )
        global_logit = self.global_head(pooled)
        return patch_logits, global_logit


def spatial_grad_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[..., :, 1:] - pred[..., :, :-1]
    dx_t = target[..., :, 1:] - target[..., :, :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)


def psnr_from_mse(mse: float, peak: float = 1.0) -> float:
    return 10.0 * math.log10((peak * peak) / max(mse, 1e-10))


def lr_multiplier(step: int, warmup: int, total: int, min_ratio: float = 0.1) -> float:
    if step <= warmup:
        return step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def checkpoint_score(m: dict[str, float]) -> float:
    """Select models with high real PSNR AND 100% long-horizon Pac-Man survival."""
    size_pen = abs(m["pac_y96"] - GT_PACMAN_PX) / GT_PACMAN_PX
    return (
        m["rgb_f16_psnr"]
        + 4.0 * m["pac_alive_32"]
        + 6.0 * m["pac_alive_96"]
        - 1.5 * size_pen
    )


@torch.no_grad()
def evaluate_real(
    model: nn.Module,
    vae: AutoencoderTiny,
    eval_lats: torch.Tensor,
    eval_acts: torch.Tensor,
    eval_noises: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    lats = eval_lats.to(device=device, dtype=torch.float32)
    acts = eval_acts.to(device=device)
    noises = eval_noises.to(device=device, dtype=torch.float32)
    bsz = lats.shape[0]
    gt_len = lats.shape[1] - CTX_FRAMES  # 32

    # Deterministic noises for extended frames 32..95 (total 96 frames)
    ext_gen = torch.Generator().manual_seed(77777)
    ext_noises = torch.randn(bsz, 64, 4, 32, 32, generator=ext_gen).to(device)

    hist = lats[:, :CTX_FRAMES].reshape(bsz, CTX_FRAMES * 4, 32, 32)
    preds_32 = []
    for k in range(gt_len):
        act_k = acts[:, CTX_FRAMES - 1 + k]
        z_hat = predict_1step(model, hist, act_k, noises[:, k])
        preds_32.append(z_hat)
        hist = torch.cat([hist[:, 4:], z_hat], dim=1)

    pred_seq = torch.stack(preds_32, dim=1)
    gt_seq = lats[:, CTX_FRAMES:]

    # Extend rollout to t=96 with active scripted movement to measure Pac-Man survival.
    z_96 = pred_seq[:, -1]
    for k in range(64):
        act_val = ACTIVE_PATTERN[k % len(ACTIVE_PATTERN)]
        act_k = torch.full((bsz,), act_val, device=device, dtype=torch.int64)
        z_96 = predict_1step(model, hist, act_k, ext_noises[:, k])
        hist = torch.cat([hist[:, 4:], z_96], dim=1)

    mse_f1 = F.mse_loss(pred_seq[:, 0], gt_seq[:, 0]).item()
    mse_16 = F.mse_loss(pred_seq[:, :16], gt_seq[:, :16]).item()
    mse_32 = F.mse_loss(pred_seq, gt_seq).item()

    rgb_f1_p = vae.decoder(pred_seq[:, 0]).clamp(0, 1)
    rgb_f1_g = vae.decoder(gt_seq[:, 0]).clamp(0, 1)
    rgb_16_p = vae.decoder(pred_seq[:, 15]).clamp(0, 1)
    rgb_16_g = vae.decoder(gt_seq[:, 15]).clamp(0, 1)
    rgb_32_p = vae.decoder(pred_seq[:, -1]).clamp(0, 1)
    rgb_32_g = vae.decoder(gt_seq[:, -1]).clamp(0, 1)
    rgb_96_p = vae.decoder(z_96).clamp(0, 1)

    y32 = count_pacman_yellow(rgb_32_p)
    y96 = count_pacman_yellow(rgb_96_p)
    gt_std = float(gt_seq[:, -1].std().item())
    pred_std = float(pred_seq[:, -1].std().item())

    return {
        "lat_f1_psnr": psnr_from_mse(mse_f1, peak=6.0),
        "lat_16f_psnr": psnr_from_mse(mse_16, peak=6.0),
        "lat_32f_psnr": psnr_from_mse(mse_32, peak=6.0),
        "rgb_f1_psnr": psnr_from_mse(F.mse_loss(rgb_f1_p, rgb_f1_g).item(), peak=1.0),
        "rgb_f16_psnr": psnr_from_mse(F.mse_loss(rgb_16_p, rgb_16_g).item(), peak=1.0),
        "rgb_f32_psnr": psnr_from_mse(F.mse_loss(rgb_32_p, rgb_32_g).item(), peak=1.0),
        "f32_std_drift": abs(pred_std - gt_std),
        "pac_alive_32": float((y32 >= 20.0).float().mean().item()),
        "pac_y32": float(y32.median().item()),
        "pac_alive_96": float((y96 >= 20.0).float().mean().item()),
        "pac_y96": float(y96.median().item()),
    }


class StepSelfForcing1StepONNX(nn.Module):
    """Drop-in 1-step CFG-free replacement for step.onnx (batch=1, 1 DiT pass)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        sana = model.sana
        encoder = model.history_encoder
        first, bn1, relu1, second, bn2, relu2 = encoder.conv3d
        self.history = nn.Sequential(
            temporal_conv(fuse_conv_bn_eval(first, bn1)),
            relu1,
            temporal_conv(fuse_conv_bn_eval(second, bn2)),
            relu2,
        )
        self.skip = temporal_conv(encoder.skip_conv)
        self.project = encoder.conv2d
        self.residual = model.obs_residual

        self.embed = sana.x_embedder
        self.register_buffer("position", sana.pos_embed_ms.clone())
        self.attns = nn.ModuleList(FastLiteLA(b.attn) for b in sana.blocks)
        self.mlps = nn.ModuleList(FastGLUMBConv(b.mlp) for b in sana.blocks)
        self.norm_eps = [b.norm1.eps for b in sana.blocks]
        self.final_eps = sana.final_layer.norm_final.eps
        self.final_linear = sana.final_layer.linear

        t = torch.tensor([1000.0], device=sana.pos_embed_ms.device)
        time_emb = sana.t_embedder(t)
        modulation = sana.t_block(time_emb).unflatten(1, (6, 128))

        s1, sc1, g1, s2, sc2, g2 = [], [], [], [], [], []
        for block in sana.blocks:
            sh, sc, ga, shf, scf, gaf = (
                block.scale_shift_table + modulation[0]
            ).unbind(0)
            s1.append(sh.squeeze(0))
            sc1.append((1 + sc).squeeze(0))
            g1.append(ga.squeeze(0))
            s2.append(shf.squeeze(0))
            sc2.append((1 + scf).squeeze(0))
            g2.append(gaf.squeeze(0))
        self.register_buffer("shifts", torch.stack(s1))
        self.register_buffer("scales", torch.stack(sc1))
        self.register_buffer("gates", torch.stack(g1))
        self.register_buffer("shifts_ff", torch.stack(s2))
        self.register_buffer("scales_ff", torch.stack(sc2))
        self.register_buffer("gates_ff", torch.stack(g2))
        fsh, fsc = (sana.final_layer.scale_shift_table + time_emb[0]).unbind(0)
        self.register_buffer("final_shift", fsh)
        self.register_buffer("final_scale", 1 + fsc)

        actions = torch.eye(NUM_ACTIONS, device=sana.pos_embed_ms.device)
        tokens = sana.attention_y_norm(sana.y_embedder(actions, train=False))
        projections = []
        for block in sana.blocks:
            _, value = block.cross_attn.kv_linear(tokens).chunk(2, dim=-1)
            projections.append(block.cross_attn.proj(value))
        self.register_buffer("action_bias", torch.cat(projections, dim=-1))

    def forward(
        self, history: torch.Tensor, action: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        dtype = self.position.dtype
        h = history.to(dtype)
        a = action.to(dtype)
        latent = noise.to(dtype)
        obs = self.project(self.history(h) + self.skip(h))
        residual = self.residual(obs)
        packed = (a @ self.action_bias).unsqueeze(1)
        biases = tuple(packed[..., i * 128 : (i + 1) * 128] for i in range(12))
        x = self.embed(torch.cat([latent, obs], dim=1)) + self.position
        for j in range(12):
            norm = F.layer_norm(
                x, (128,), self.scales[j], self.shifts[j], self.norm_eps[j]
            )
            x = x + self.gates[j] * self.attns[j](norm, 1) + biases[j]
            norm = F.layer_norm(
                x, (128,), self.scales_ff[j], self.shifts_ff[j], self.norm_eps[j]
            )
            x = x + self.gates_ff[j] * self.mlps[j](norm, 1)
        x = F.layer_norm(x, (128,), self.final_scale, self.final_shift, self.final_eps)
        velocity = self.final_linear(x).transpose(1, 2).reshape(1, 4, 32, 32)
        return (latent - (velocity + residual)).float()


@torch.no_grad()
def export_dropin_onnx(
    ema_state: dict[str, torch.Tensor],
    ckpt_path: Path,
    ft_decoder_path: Path,
    eval_lats: torch.Tensor,
    out_dir: Path,
) -> dict[str, float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    model, _ = build_base_model(ckpt_path, ft_decoder_path, out_dir / "_work", cpu)
    model.load_state_dict(ema_state)
    model.eval()

    h = eval_lats[:1, :CTX_FRAMES].float().reshape(1, 12, 32, 32)
    a = F.one_hot(torch.tensor([ACTION_TO_IDX["LEFT"]]), NUM_ACTIONS).float()
    z = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(1))
    ref = predict_1step(model, h, torch.tensor([ACTION_TO_IDX["LEFT"]]), z).numpy()

    wrapper = StepSelfForcing1StepONNX(model).cpu().eval()
    wrap_err = float(np.abs(wrapper(h, a, z).numpy() - ref).max())
    assert wrap_err < 1e-4, f"Wrapper mismatch: {wrap_err}"

    fp32_path = out_dir / "step_sf_real_1step.onnx"
    torch.onnx.export(
        wrapper,
        (h, a, z),
        str(fp32_path),
        input_names=["history", "action", "noise"],
        output_names=["latent"],
        opset_version=18,
        dynamo=False,
    )
    graph = onnx.load(str(fp32_path)).graph
    assert [i.name for i in graph.input] == ["history", "action", "noise"]
    assert [o.name for o in graph.output] == ["latent"]
    assert all(len(n.output) <= 6 for n in graph.node)

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    (ort_out,) = sess.run(
        ["latent"], {"history": h.numpy(), "action": a.numpy(), "noise": z.numpy()}
    )
    ort_err = float(np.abs(ort_out - ref).max())
    assert ort_err < 1e-4, f"FP32 ONNX mismatch: {ort_err}"

    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wrapper_fp16 = StepSelfForcing1StepONNX(model).to(gpu).half().eval()
    actual16 = wrapper_fp16(h.to(gpu), a.to(gpu), z.to(gpu)).cpu().numpy()
    fp16_err = float(np.abs(actual16 - ref).max())
    assert fp16_err < 0.05, f"FP16 parity error too high: {fp16_err}"

    fp16_path = out_dir / "step_sf_real_1step_fp16.onnx"
    torch.onnx.export(
        wrapper_fp16,
        (h.to(gpu), a.to(gpu), z.to(gpu)),
        str(fp16_path),
        input_names=["history", "action", "noise"],
        output_names=["latent"],
        opset_version=18,
        dynamo=False,
    )
    graph16 = onnx.load(str(fp16_path)).graph
    assert [i.name for i in graph16.input] == ["history", "action", "noise"]
    assert [o.name for o in graph16.output] == ["latent"]
    assert all(len(n.output) <= 6 for n in graph16.node)

    print(
        f"[Export] FP32={fp32_path.stat().st_size / 1e6:.2f} MB (err={ort_err:.2e}), "
        f"FP16={fp16_path.stat().st_size / 1e6:.2f} MB (err={fp16_err:.4f})",
        flush=True,
    )
    return {
        "fp32_mb": fp32_path.stat().st_size / 1e6,
        "fp32_err": ort_err,
        "fp16_mb": fp16_path.stat().st_size / 1e6,
        "fp16_err": fp16_err,
    }


def flow_matching_loss(
    score_net: nn.Module,
    x0: torch.Tensor,
    hist: torch.Tensor,
    action_ids: torch.Tensor,
    cond_drop_prob: float,
) -> torch.Tensor:
    bsz = x0.shape[0]
    sigma = torch.rand((bsz, 1, 1, 1), device=x0.device) * 0.90 + 0.05
    eps = torch.randn_like(x0)
    x_noisy = (1.0 - sigma) * x0 + sigma * eps
    t = sigma.view(-1) * 1000.0
    y = action_to_cond(action_ids)
    if cond_drop_prob > 0.0:
        drop = (torch.rand((bsz, 1, 1, 1), device=x0.device) < cond_drop_prob).float()
        y = y * (1.0 - drop)
    v_pred = score_net(x_noisy, t, y, obs_latent=score_net.encode_obs(hist))
    return F.mse_loss(v_pred, eps - x0)


def compute_dmd_loss(
    z_hat: torch.Tensor,
    hist: torch.Tensor,
    act_ids: torch.Tensor,
    real_score: nn.Module,
    fake_score: nn.Module,
) -> tuple[torch.Tensor, float]:
    bsz = z_hat.shape[0]
    z_det = z_hat.detach()
    sigma = torch.rand((bsz, 1, 1, 1), device=z_hat.device) * 0.86 + 0.06
    eps = torch.randn_like(z_det)
    x_noisy = (1.0 - sigma) * z_det + sigma * eps
    t = sigma.view(-1) * 1000.0
    with torch.no_grad():
        v_real = velocity_cfg(real_score, x_noisy, t, act_ids, hist)
        v_fake = fake_score(
            x_noisy,
            t,
            action_to_cond(act_ids),
            obs_latent=fake_score.encode_obs(hist),
        )
        mu_real = x_noisy - sigma * v_real
        mu_fake = x_noisy - sigma * v_fake
        scale = (
            (mu_real - z_det).abs().mean(dim=(1, 2, 3), keepdim=True).clamp(min=0.05)
        )
        dmd_grad = ((mu_fake - mu_real) / scale).clamp(-5.0, 5.0)
    loss = 0.5 * F.mse_loss(z_hat, (z_det - dmd_grad).detach())
    return loss, float(dmd_grad.abs().mean().item())


def train_real_self_forcing(
    ckpt_path: Path,
    ft_decoder_path: Path,
    out_dir: Path,
    total_steps: int,
    batch_size: int,
    rollout_len: int,
    buffer_capacity: int,
    lr_g: float,
    lr_d: float,
    dmd_weight: float,
    gan_weight: float,
    rgb_weight: float,
    dmd_warmup: int,
    gan_warmup: int,
    eval_every: int,
) -> dict:
    assert torch.cuda.is_available(), "Real-data Self Forcing must run on CUDA GPU"
    assert rollout_len >= 6, f"rollout_len must be >= 6, got {rollout_len}"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    print(
        "[Init] Loading generator, EMA, online real/fake score nets + TAESD...",
        flush=True,
    )
    work = out_dir / "_work"
    gen, vae = build_base_model(ckpt_path, ft_decoder_path, work, device)
    ema, _ = build_base_model(ckpt_path, ft_decoder_path, work, device)
    real_score, _ = build_base_model(ckpt_path, ft_decoder_path, work, device)
    fake_score, _ = build_base_model(ckpt_path, ft_decoder_path, work, device)
    ema.load_state_dict(gen.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    disc_lat = TemporalPatchDiscriminator().to(device)
    disc_rgb = RgbSpriteDiscriminator().to(device)

    opt_g = torch.optim.AdamW(
        gen.parameters(), lr=lr_g, betas=(0.0, 0.99), weight_decay=1e-4
    )
    opt_real = torch.optim.AdamW(
        real_score.parameters(), lr=5e-6, betas=(0.0, 0.999), weight_decay=0.0
    )
    opt_fake = torch.optim.AdamW(
        fake_score.parameters(), lr=5e-5, betas=(0.0, 0.999), weight_decay=0.0
    )
    opt_d = torch.optim.AdamW(
        list(disc_lat.parameters()) + list(disc_rgb.parameters()),
        lr=lr_d,
        betas=(0.0, 0.99),
        weight_decay=1e-4,
    )

    eval_cache = out_dir / "eval_real_clips.pt"
    shared_eval = out_dir.parent / "run_v1" / "eval_real_clips.pt"
    streamer = StreamingPacmanBuffer(
        vae=vae,
        device=device,
        clip_len=CTX_FRAMES + rollout_len,
        capacity=buffer_capacity,
        stride=3,
        chunk_frames=64,
    )
    if not eval_cache.is_file() and shared_eval.is_file():
        eval_cache.write_bytes(shared_eval.read_bytes())

    if eval_cache.is_file():
        ev = torch.load(eval_cache, map_location="cpu", weights_only=False)
        eval_lats, eval_acts, eval_noises = ev["lats"], ev["acts"], ev["noises"]
        skip_n = int(ev.get("frames_streamed", 512))
        streamer.skip_frames(skip_n)
        print(
            f"[Eval] Loaded cached held-out real clips: {tuple(eval_lats.shape)} "
            f"(skipped {skip_n} eval frames)",
            flush=True,
        )
    else:
        print(
            "[Stream] Collecting 16 held-out real 35-frame Pac-Man eval clips...",
            flush=True,
        )
        eval_lats, eval_acts = streamer.collect_eval_clips(
            num_clips=16, eval_clip_len=CTX_FRAMES + 32
        )
        eval_noises = torch.randn(
            16, 32, 4, 32, 32, generator=torch.Generator().manual_seed(9999)
        )
        torch.save(
            {
                "lats": eval_lats,
                "acts": eval_acts,
                "noises": eval_noises,
                "frames_streamed": streamer.frames_streamed,
            },
            eval_cache,
        )

    print(
        f"[Stream] Prefilling async ring buffer (min 192 / cap {buffer_capacity} clips)...",
        flush=True,
    )
    streamer.prefill(min_clips=192)
    print(
        f"[Stream] Buffer ready: {len(streamer.buffer)} clips "
        f"({streamer.frames_streamed} real frames streamed)",
        flush=True,
    )

    start_step = 0
    best_score = -1e9
    latest_ckpt = out_dir / "latest.pt"
    if latest_ckpt.is_file():
        st = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        gen.load_state_dict(st["gen"])
        ema.load_state_dict(st["ema"])
        real_score.load_state_dict(st["real_score"])
        fake_score.load_state_dict(st["fake_score"])
        disc_lat.load_state_dict(st["disc_lat"])
        disc_rgb.load_state_dict(st["disc_rgb"])
        opt_g.load_state_dict(st["opt_g"])
        opt_real.load_state_dict(st["opt_real"])
        opt_fake.load_state_dict(st["opt_fake"])
        opt_d.load_state_dict(st["opt_d"])
        start_step = int(st["step"])
        best_score = float(st["best_score"])
        print(
            f"[Resume] Restored step {start_step} (best_score={best_score:.2f})",
            flush=True,
        )

    metrics_path = out_dir / "metrics.jsonl"
    if start_step == 0:
        init_m = evaluate_real(ema, vae, eval_lats, eval_acts, eval_noises, device)
        row = {"step": 0, "frames_streamed": streamer.frames_streamed, **init_m}
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(
            f"[Step 0000] REAL-EVAL rgb_f1={init_m['rgb_f1_psnr']:.2f} dB, "
            f"rgb_f16={init_m['rgb_f16_psnr']:.2f} dB, rgb_f32={init_m['rgb_f32_psnr']:.2f} dB, "
            f"alive32={init_m['pac_alive_32']:.2f}(Y={init_m['pac_y32']:.0f}), "
            f"alive96={init_m['pac_alive_96']:.2f}(Y={init_m['pac_y96']:.0f})",
            flush=True,
        )

    t0 = time.time()
    try:
        for step in range(start_step + 1, total_steps + 1):
            streamer.drain_prefetched(max_chunks=2)
            mult = lr_multiplier(step, warmup=80, total=total_steps, min_ratio=0.1)
            for pg in opt_g.param_groups:
                pg["lr"] = lr_g * mult

            clip_lats, clip_acts = streamer.sample_batch(batch_size, rng)
            use_dmd = step > dmd_warmup
            use_gan = step > gan_warmup

            # Pick 3 long-horizon frames covering k=3..rollout_len-1 for DMD + Dual GAN.
            k_mid1 = int(
                rng.integers(REG_HORIZON, min(REG_HORIZON + 3, rollout_len - 2))
            )
            k_mid2 = int(rng.integers(k_mid1 + 1, rollout_len - 1))
            k_end = rollout_len - 1
            long_steps = {k_mid1, k_mid2, k_end}
            rgb_gan_steps = {k_mid2, k_end}

            # ── 1. Self Forcing Generator Update (short fg-weighted reg + long DMD/GAN)
            set_train_frozen_bn(gen)
            real_score.eval()
            fake_score.eval()
            for mod in (disc_lat, disc_rgb):
                for p in mod.parameters():
                    p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)

            hist = clip_lats[:, :CTX_FRAMES].reshape(batch_size, CTX_FRAMES * 4, 32, 32)
            lat_sum, rgb_sum, dmd_sum, g_gan_sum = 0.0, 0.0, 0.0, 0.0
            rgb_n, dmd_n, gan_n = 0, 0, 0
            fake_lat_wins: list[torch.Tensor] = []
            real_lat_wins: list[torch.Tensor] = []
            fake_rgbs: list[torch.Tensor] = []
            real_rgbs: list[torch.Tensor] = []
            self_hists: list[torch.Tensor] = []
            self_acts: list[torch.Tensor] = []
            self_zs: list[torch.Tensor] = []

            for k in range(rollout_len):
                act_k = clip_acts[:, CTX_FRAMES - 1 + k]
                gt_k = clip_lats[:, CTX_FRAMES + k]
                gt_prev_k = clip_lats[:, CTX_FRAMES + k - 1]
                gt_hist_k = clip_lats[:, k : k + CTX_FRAMES].reshape(
                    batch_size, CTX_FRAMES * 4, 32, 32
                )
                eps_k = torch.randn_like(gt_k)
                needs_grad = (k < REG_HORIZON) or (k in long_steps)

                if not needs_grad:
                    with torch.no_grad():
                        z_hat_k = predict_1step(gen, hist, act_k, eps_k)
                    hist = torch.cat([hist[:, 4:], z_hat_k.detach()], dim=1)
                    continue

                with torch.set_grad_enabled(use_dmd):
                    z_hat_k = predict_1step(gen, hist, act_k, eps_k)
                step_loss = torch.zeros((), device=device)

                if k < REG_HORIZON:
                    # Light k=0 foreground-weighted anchor ONLY (zero multi-step MSE blur!)
                    with torch.no_grad():
                        rgb_gt = vae.decoder(gt_k).clamp(0, 1)
                        pac_256, ghost_256 = extract_sprite_masks(rgb_gt)
                        pac_32 = F.max_pool2d(pac_256, kernel_size=8, stride=8)
                        ghost_32 = F.max_pool2d(ghost_256, kernel_size=8, stride=8)
                        mot_32 = (
                            (gt_k - gt_prev_k).abs().mean(dim=1, keepdim=True) / 0.25
                        ).clamp(0.0, 1.0)
                        w_lat = (
                            1.0 + 25.0 * pac_32 + 10.0 * torch.maximum(ghost_32, mot_32)
                        )

                    per_el = (
                        F.smooth_l1_loss(z_hat_k, gt_k, beta=0.05, reduction="none")
                        + 0.5 * (z_hat_k - gt_k).square()
                    )
                    l_lat = (per_el * w_lat).mean() / w_lat.mean()
                    step_loss = step_loss + (0.20 / REG_HORIZON) * l_lat
                    lat_sum += float(l_lat.item())

                    rgb_hat = vae.decoder(z_hat_k).clamp(0, 1)
                    w_rgb = 1.0 + 30.0 * pac_256 + 12.0 * ghost_256
                    l_rgb = (
                        (rgb_hat - rgb_gt).abs() * w_rgb
                    ).mean() / w_rgb.mean() + 0.5 * spatial_grad_l1(rgb_hat, rgb_gt)
                    step_loss = step_loss + (rgb_weight / REG_HORIZON) * l_rgb
                    rgb_sum += float(l_rgb.item())
                    rgb_n += 1
                    fake_rgbs.append(rgb_hat.detach())
                    real_rgbs.append(rgb_gt.detach())

                    self_hists.append(hist.detach())
                    self_acts.append(act_k.detach())
                    self_zs.append(z_hat_k.detach())
                    if use_dmd:
                        l_dmd, d_norm = compute_dmd_loss(
                            z_hat_k, hist.detach(), act_k, real_score, fake_score
                        )
                        step_loss = (
                            step_loss + (dmd_weight / (len(long_steps) + 1)) * l_dmd
                        )
                        dmd_sum += d_norm
                        dmd_n += 1

                if k in long_steps:
                    # Pure distribution matching + translation-invariant sprite conservation:
                    # ZERO pixel regression to gt_k -> never averages away moving sprites!
                    self_hists.append(hist.detach())
                    self_acts.append(act_k.detach())
                    self_zs.append(z_hat_k.detach())

                    if use_dmd:
                        l_dmd, d_norm = compute_dmd_loss(
                            z_hat_k, hist.detach(), act_k, real_score, fake_score
                        )
                        step_loss = (
                            step_loss + (dmd_weight / (len(long_steps) + 1)) * l_dmd
                        )
                        dmd_sum += d_norm
                        dmd_n += 1

                    fake_win = torch.cat([hist.detach(), z_hat_k], dim=1)
                    fake_lat_wins.append(fake_win.detach())
                    real_lat_wins.append(torch.cat([gt_hist_k, gt_k], dim=1).detach())

                    if use_gan:
                        l_g_lat = -disc_lat(fake_win).mean()
                        step_loss = (
                            step_loss + (gan_weight * 0.5 / len(long_steps)) * l_g_lat
                        )
                        g_gan_sum += float(l_g_lat.item())
                        gan_n += 1

                    if k in rgb_gan_steps:
                        rgb_hat = vae.decoder(z_hat_k).clamp(0, 1)
                        with torch.no_grad():
                            rgb_gt_long = vae.decoder(gt_k).clamp(0, 1)
                        fake_rgbs.append(rgb_hat.detach())
                        real_rgbs.append(rgb_gt_long.detach())
                        # Translation-invariant Pac-Man + ghost mass conservation
                        l_mass = sprite_mass_loss(rgb_hat, rgb_gt_long)
                        step_loss = step_loss + (0.25 / len(rgb_gan_steps)) * l_mass
                        if use_gan:
                            p_log, g_log = disc_rgb(rgb_hat)
                            l_g_rgb = -(p_log.mean() + g_log.mean()) * 0.5
                            step_loss = (
                                step_loss
                                + (gan_weight * 0.5 / len(rgb_gan_steps)) * l_g_rgb
                            )
                            g_gan_sum += float(l_g_rgb.item())
                            gan_n += 1

                if use_dmd and step_loss.requires_grad:
                    step_loss.backward()
                hist = torch.cat([hist[:, 4:], z_hat_k.detach()], dim=1)

            if use_dmd:
                torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
                opt_g.step()

            # ── 2. Online Real-Score Update on Streaming Real Pac-Man Data ───
            set_train_frozen_bn(real_score)
            opt_real.zero_grad(set_to_none=True)
            r_k1 = int(rng.integers(0, rollout_len))
            r_k2 = (r_k1 + rollout_len // 2) % rollout_len
            real_x0 = torch.cat(
                [clip_lats[:, CTX_FRAMES + r_k1], clip_lats[:, CTX_FRAMES + r_k2]],
                dim=0,
            )
            real_h = torch.cat(
                [
                    clip_lats[:, r_k1 : r_k1 + CTX_FRAMES].reshape(
                        batch_size, CTX_FRAMES * 4, 32, 32
                    ),
                    clip_lats[:, r_k2 : r_k2 + CTX_FRAMES].reshape(
                        batch_size, CTX_FRAMES * 4, 32, 32
                    ),
                ],
                dim=0,
            )
            real_a = torch.cat(
                [
                    clip_acts[:, CTX_FRAMES - 1 + r_k1],
                    clip_acts[:, CTX_FRAMES - 1 + r_k2],
                ],
                dim=0,
            )
            loss_real_score = flow_matching_loss(
                real_score, real_x0, real_h, real_a, cond_drop_prob=0.10
            )
            loss_real_score.backward()
            torch.nn.utils.clip_grad_norm_(real_score.parameters(), 1.0)
            opt_real.step()

            # ── 3. Online Fake-Score Critic Update on Self-Rolled Frames ─────
            set_train_frozen_bn(fake_score)
            opt_fake.zero_grad(set_to_none=True)
            loss_fake_score = flow_matching_loss(
                fake_score,
                torch.cat(self_zs, dim=0),
                torch.cat(self_hists, dim=0),
                torch.cat(self_acts, dim=0),
                cond_drop_prob=0.0,
            )
            loss_fake_score.backward()
            torch.nn.utils.clip_grad_norm_(fake_score.parameters(), 1.0)
            opt_fake.step()

            # ── 4. Dual Latent + RGB Sprite Discriminator Update ─────────────
            d_loss_val = 0.0
            if step >= gan_warmup // 2:
                disc_lat.train()
                disc_rgb.train()
                for mod in (disc_lat, disc_rgb):
                    for p in mod.parameters():
                        p.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                d_lat_r = disc_lat(torch.cat(real_lat_wins, dim=0))
                d_lat_f = disc_lat(torch.cat(fake_lat_wins, dim=0))
                l_d_lat = F.relu(1.0 - d_lat_r).mean() + F.relu(1.0 + d_lat_f).mean()

                rp, rg = disc_rgb(torch.cat(real_rgbs, dim=0))
                fp, fg = disc_rgb(torch.cat(fake_rgbs, dim=0))
                l_d_rgb = 0.5 * (
                    F.relu(1.0 - rp).mean()
                    + F.relu(1.0 + fp).mean()
                    + F.relu(1.0 - rg).mean()
                    + F.relu(1.0 + fg).mean()
                )
                loss_d = l_d_lat + l_d_rgb
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(disc_lat.parameters()) + list(disc_rgb.parameters()), 1.0
                )
                opt_d.step()
                d_loss_val = float(loss_d.item())

            decay = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pg in zip(ema.parameters(), gen.parameters(), strict=True):
                    pe.mul_(decay).add_(pg, alpha=1.0 - decay)

            loss_lat_val = lat_sum / REG_HORIZON
            loss_rgb_val = rgb_sum / max(rgb_n, 1)
            dmd_val = dmd_sum / max(dmd_n, 1)
            g_gan_val = g_gan_sum / max(gan_n, 1)

            if step % 50 == 0:
                dt = time.time() - t0
                print(
                    f"[Step {step:04d}/{total_steps}] lr={lr_g * mult:.1e} "
                    f"lat={loss_lat_val:.4f} rgb={loss_rgb_val:.4f} "
                    f"dmd={dmd_val:.3f} r_fm={loss_real_score.item():.4f} "
                    f"f_fm={loss_fake_score.item():.4f} d={d_loss_val:.3f} "
                    f"g_gan={g_gan_val:+.3f} buf={len(streamer.buffer)} "
                    f"streamed={streamer.frames_streamed} ({dt:.0f}s)",
                    flush=True,
                )

            if step % eval_every == 0 or step == total_steps:
                ev_m = evaluate_real(
                    ema, vae, eval_lats, eval_acts, eval_noises, device
                )
                sc = checkpoint_score(ev_m)
                row = {
                    "step": step,
                    "score": sc,
                    "loss_lat": loss_lat_val,
                    "loss_rgb": loss_rgb_val,
                    "dmd_norm": dmd_val,
                    "loss_d": d_loss_val,
                    "frames_streamed": streamer.frames_streamed,
                    **ev_m,
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"[Eval {step:04d}] REAL-EVAL rgb_f1={ev_m['rgb_f1_psnr']:.2f} dB, "
                    f"rgb_f16={ev_m['rgb_f16_psnr']:.2f} dB, rgb_f32={ev_m['rgb_f32_psnr']:.2f} dB, "
                    f"alive32={ev_m['pac_alive_32']:.2f}(Y={ev_m['pac_y32']:.0f}), "
                    f"alive96={ev_m['pac_alive_96']:.2f}(Y={ev_m['pac_y96']:.0f}), "
                    f"score={sc:.2f}",
                    flush=True,
                )
                payload = {
                    "step": step,
                    "best_score": max(best_score, sc),
                    "gen": {k: v.cpu() for k, v in gen.state_dict().items()},
                    "ema": {k: v.cpu() for k, v in ema.state_dict().items()},
                    "real_score": {
                        k: v.cpu() for k, v in real_score.state_dict().items()
                    },
                    "fake_score": {
                        k: v.cpu() for k, v in fake_score.state_dict().items()
                    },
                    "disc_lat": {k: v.cpu() for k, v in disc_lat.state_dict().items()},
                    "disc_rgb": {k: v.cpu() for k, v in disc_rgb.state_dict().items()},
                    "opt_g": opt_g.state_dict(),
                    "opt_real": opt_real.state_dict(),
                    "opt_fake": opt_fake.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "metrics": ev_m,
                }
                torch.save(payload, latest_ckpt)
                torch.save(
                    {"step": step, "ema": payload["ema"], "metrics": ev_m},
                    out_dir / f"ckpt_step{step:05d}.pt",
                )
                if sc > best_score:
                    best_score = sc
                    torch.save(
                        {"step": step, "ema": payload["ema"], "metrics": ev_m},
                        out_dir / "best.pt",
                    )
    finally:
        streamer.stop_prefetch()

    best = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    export_info = export_dropin_onnx(
        ema_state=best["ema"],
        ckpt_path=ckpt_path,
        ft_decoder_path=ft_decoder_path,
        eval_lats=eval_lats,
        out_dir=out_dir / "exports",
    )
    return {
        "best_step": int(best["step"]),
        "best_score": checkpoint_score(best["metrics"]),
        "best_metrics": best["metrics"],
        "export": export_info,
        "frames_streamed": streamer.frames_streamed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--ft-decoder", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--rollout-len", type=int, default=12)
    parser.add_argument("--buffer-capacity", type=int, default=512)
    parser.add_argument("--lr-g", type=float, default=1.5e-5)
    parser.add_argument("--lr-d", type=float, default=1e-4)
    parser.add_argument("--dmd-weight", type=float, default=1.0)
    parser.add_argument("--gan-weight", type=float, default=0.05)
    parser.add_argument("--rgb-weight", type=float, default=0.15)
    parser.add_argument("--dmd-warmup", type=int, default=30)
    parser.add_argument("--gan-warmup", type=int, default=80)
    parser.add_argument("--eval-every", type=int, default=200)
    args = parser.parse_args()

    result = train_real_self_forcing(
        ckpt_path=args.ckpt,
        ft_decoder_path=args.ft_decoder,
        out_dir=args.out_dir,
        total_steps=args.steps,
        batch_size=args.batch_size,
        rollout_len=args.rollout_len,
        buffer_capacity=args.buffer_capacity,
        lr_g=args.lr_g,
        lr_d=args.lr_d,
        dmd_weight=args.dmd_weight,
        gan_weight=args.gan_weight,
        rgb_weight=args.rgb_weight,
        dmd_warmup=args.dmd_warmup,
        gan_warmup=args.gan_warmup,
        eval_every=args.eval_every,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
