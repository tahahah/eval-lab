"""Self Forcing (arXiv:2506.08009) post-training for Sana Pac-Man world model.

Converts the teacher-forced 2-step CFG=4.5 Sana world model (4 DiT passes/frame)
into a CFG-free 1-step or 2-step autoregressive generator (1 or 2 DiT passes/frame)
via:
  1. Seed trajectory pool + ODE pair initialization (Section 4 / CausVid init)
  2. Autoregressive self-rollout post-training with stochastic gradient truncation
     and DMD distribution matching (Algorithm 1 & Section 3.3)
  3. Drop-in ONNX export matching step.onnx I/O (history, action, noise -> latent)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

SANA_REPO = Path("/Users/taha/Repos/sana-fork")
sys.path.insert(0, str(SANA_REPO))
sys.path.insert(0, str(SANA_REPO / "scripts"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.setdefault("DPM_TQDM", "True")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from app.webui_pacman import (
    ACTION_TO_IDX,
    FlowEuler,
    build_inference_model,
    load_checkpoint_into_model,
    load_config,
)
from scripts.export_web import FastGLUMBConv, FastLiteLA, temporal_conv
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval

CFG_SCALE = 4.5
NUM_ACTIONS = 5
LATENT_SHAPE = (4, 32, 32)
SIGMA_SCHEDULES: dict[int, tuple[float, ...]] = {
    1: (1.0, 0.0),
    2: (1.0, 0.5, 0.0),
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_teacher(device: torch.device):
    cfg = load_config(str(SANA_REPO / "configs/sana_config/512ms/Sana_pacman.yaml"))
    cache_dir = Path(__file__).resolve().parents[2] / "logs" / "self_forcing" / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(cache_dir)
    cfg.vae.finetuned_decoder = str(
        SANA_REPO / "datasets/realtime/vae/taesd_finetuned.pth"
    )
    model, vae = build_inference_model(cfg, str(device))
    load_checkpoint_into_model(
        model,
        str(SANA_REPO / "datasets/realtime/diffusion/epoch_11_step_277500.pth"),
        cfg,
        str(device),
    )
    model.eval()
    model.sana.y_embedder.uncond_prob = 0.0
    # Populate sana.pos_embed_ms once so cloned models & ONNX exports have it ready.
    with torch.no_grad():
        h = torch.zeros(1, 12, 32, 32, device=device)
        z = torch.zeros(1, 4, 32, 32, device=device)
        t = torch.full((1,), 1000.0, device=device)
        y = torch.zeros(1, 1, 3, NUM_ACTIONS, device=device)
        model(z, t, y, obs_latent=model.encode_obs(h))
    for p in model.parameters():
        p.requires_grad_(False)
    return model, vae


def freeze_batchnorm(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)


def clone_model(src: nn.Module, device: torch.device, trainable: bool) -> nn.Module:
    model, _ = load_teacher(device)
    model.load_state_dict(src.state_dict())
    for p in model.parameters():
        p.requires_grad_(trainable)
    if trainable:
        model.train()
        freeze_batchnorm(model)
    else:
        model.eval()
    return model


def action_to_cond(action_idx: torch.Tensor) -> torch.Tensor:
    one_hot = F.one_hot(action_idx.long(), num_classes=NUM_ACTIONS).float()
    return (
        one_hot.view(-1, 1, 1, NUM_ACTIONS).expand(-1, 1, 3, NUM_ACTIONS).contiguous()
    )


def sample_coherent_actions(
    batch: int, length: int, rng: torch.Generator, device: torch.device
) -> torch.Tensor:
    actions = torch.empty((batch, length), dtype=torch.long)
    for b in range(batch):
        pos = 0
        for _ in range(length):
            if pos >= length:
                break
            act = int(torch.randint(0, NUM_ACTIONS, (1,), generator=rng).item())
            hold = int(torch.randint(2, 6, (1,), generator=rng).item())
            end = min(length, pos + hold)
            actions[b, pos:end] = act
            pos = end
    return actions.to(device)


@torch.no_grad()
def teacher_velocity_cfg(
    teacher: nn.Module,
    x_t: torch.Tensor,
    timestep: torch.Tensor,
    action_idx: torch.Tensor,
    history: torch.Tensor,
) -> torch.Tensor:
    obs = teacher.encode_obs(history)
    cond = action_to_cond(action_idx)
    uncond = torch.zeros_like(cond)
    x2 = torch.cat([x_t, x_t], dim=0)
    t2 = torch.cat([timestep, timestep], dim=0)
    y2 = torch.cat([uncond, cond], dim=0)
    obs2 = torch.cat([obs, obs], dim=0)
    v_uncond, v_cond = teacher(x2, t2, y2, obs_latent=obs2).chunk(2, dim=0)
    return v_uncond + CFG_SCALE * (v_cond - v_uncond)


@torch.no_grad()
def teacher_euler_sample(
    teacher: nn.Module,
    history: torch.Tensor,
    action_idx: torch.Tensor,
    noise: torch.Tensor,
    steps: int,
) -> torch.Tensor:
    cond = action_to_cond(action_idx)
    uncond = torch.zeros_like(cond)
    obs = teacher.encode_obs(history)
    sampler = FlowEuler(teacher, cond, uncond, CFG_SCALE, {"obs_latent": obs})
    return sampler.sample(noise.clone(), steps=steps)


def generator_step_denoise(
    model: nn.Module,
    x_t: torch.Tensor,
    sigma: float,
    action_idx: torch.Tensor,
    obs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.full((x_t.shape[0],), sigma * 1000.0, device=x_t.device, dtype=x_t.dtype)
    v = model(x_t, t, action_to_cond(action_idx), obs_latent=obs)
    x0_hat = x_t - sigma * v
    return x0_hat, v


def generator_sample_frame(
    model: nn.Module,
    history: torch.Tensor,
    action_idx: torch.Tensor,
    noise: torch.Tensor,
    num_steps: int,
    grad_step: int | None = None,
) -> torch.Tensor:
    """Run T-step CFG-free FlowEuler.

    If grad_step is set (1..T, where T is the final step to sigma=0), gradients are
    disabled before grad_step and enabled ONLY on grad_step (Self Forcing Alg. 1).
    """
    sigmas = SIGMA_SCHEDULES[num_steps]
    x = noise
    if grad_step is None:
        obs = model.encode_obs(history)
        for idx in range(num_steps):
            s_cur, s_next = sigmas[idx], sigmas[idx + 1]
            _, v = generator_step_denoise(model, x, s_cur, action_idx, obs)
            x = x + (s_next - s_cur) * v
        return x

    assert 1 <= grad_step <= num_steps
    for step_num in range(1, grad_step + 1):
        idx = step_num - 1
        s_cur, s_next = sigmas[idx], sigmas[idx + 1]
        if step_num < grad_step:
            with torch.no_grad():
                obs = model.encode_obs(history)
                _, v = generator_step_denoise(model, x, s_cur, action_idx, obs)
                x = x + (s_next - s_cur) * v
        else:
            obs = model.encode_obs(history)
            x0_hat, _ = generator_step_denoise(model, x, s_cur, action_idx, obs)
            return x0_hat
    raise AssertionError("Unreachable")


@torch.no_grad()
def build_or_load_pools(
    teacher: nn.Module, cache_dir: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    pool_path = cache_dir / "seed_and_ode_pool.pt"
    if pool_path.is_file():
        print(f"[Pool] Loaded cached pool from {pool_path}", flush=True)
        return torch.load(pool_path, map_location="cpu", weights_only=False)

    cache_dir.mkdir(parents=True, exist_ok=True)
    seed_blob = torch.load(
        SANA_REPO / "datasets/pacman_seed.pt", map_location=device, weights_only=False
    )
    seed_latents = seed_blob["latents"].float()  # [6, 4, 32, 32]
    real_windows = torch.stack(
        [seed_latents[i : i + 3].reshape(12, 32, 32) for i in range(4)], dim=0
    )  # [4, 12, 32, 32]

    # 1. Generate 128 diverse 10-frame teacher trajectories -> 1,024 diverse 3-frame histories
    print("[Pool] Generating 128 teacher trajectories (4-step CFG=4.5)...", flush=True)
    t0 = time.perf_counter()
    rng = torch.Generator().manual_seed(1234)
    n_traj = 128
    traj_len = 10
    batch_sz = 32
    histories_list = [real_windows.cpu()]

    for start in range(0, n_traj, batch_sz):
        cur_b = min(batch_sz, n_traj - start)
        idx = torch.randint(0, 4, (cur_b,), generator=rng)
        hist = real_windows[idx].to(device)
        actions = sample_coherent_actions(cur_b, traj_len, rng, device)
        for step_i in range(traj_len):
            noise = torch.randn((cur_b, *LATENT_SHAPE), generator=rng).to(device)
            nxt = teacher_euler_sample(
                teacher, hist, actions[:, step_i], noise, steps=4
            )
            hist = torch.cat([hist[:, 4:], nxt], dim=1)
            histories_list.append(hist.cpu())

    seed_histories = torch.cat(histories_list, dim=0)  # [1284, 12, 32, 32]

    # 2. Generate 1,536 ODE initialization pairs (history, action, noise -> 4-step CFG=4.5 target)
    print("[Pool] Generating 1,536 ODE init pairs (4-step CFG=4.5)...", flush=True)
    n_ode = 1536
    ode_h_idx = torch.randint(0, seed_histories.shape[0], (n_ode,), generator=rng)
    ode_actions = torch.randint(0, NUM_ACTIONS, (n_ode,), generator=rng)
    ode_noises = torch.randn((n_ode, *LATENT_SHAPE), generator=rng)
    ode_targets = torch.empty((n_ode, *LATENT_SHAPE), dtype=torch.float32)

    for start in range(0, n_ode, batch_sz):
        end = min(n_ode, start + batch_sz)
        h_b = seed_histories[ode_h_idx[start:end]].to(device)
        a_b = ode_actions[start:end].to(device)
        z_b = ode_noises[start:end].to(device)
        ode_targets[start:end] = teacher_euler_sample(
            teacher, h_b, a_b, z_b, steps=4
        ).cpu()

    # 3. Generate held-out eval suite: 6 trajectories x 32 frames from 8-step CFG=4.5 Oracle
    print(
        "[Pool] Generating 6 held-out 32-frame Oracle trajectories (8-step CFG=4.5)...",
        flush=True,
    )
    eval_rng = torch.Generator().manual_seed(9999)
    n_eval = 6
    eval_len = 32
    eval_init = torch.stack([real_windows[i % 4] for i in range(n_eval)], dim=0).to(
        device
    )
    eval_actions = sample_coherent_actions(n_eval, eval_len, eval_rng, device)
    eval_noises = torch.randn((n_eval, eval_len, *LATENT_SHAPE), generator=eval_rng).to(
        device
    )
    eval_oracle = torch.empty((n_eval, eval_len, *LATENT_SHAPE), dtype=torch.float32)
    hist = eval_init.clone()
    for f_i in range(eval_len):
        nxt = teacher_euler_sample(
            teacher, hist, eval_actions[:, f_i], eval_noises[:, f_i], steps=8
        )
        eval_oracle[:, f_i] = nxt.cpu()
        hist = torch.cat([hist[:, 4:], nxt], dim=1)

    payload = {
        "seed_histories": seed_histories,
        "ode_h_idx": ode_h_idx,
        "ode_actions": ode_actions,
        "ode_noises": ode_noises,
        "ode_targets": ode_targets,
        "eval_init": eval_init.cpu(),
        "eval_actions": eval_actions.cpu(),
        "eval_noises": eval_noises.cpu(),
        "eval_oracle": eval_oracle,
        "real_latent_mean": float(seed_latents.mean().item()),
        "real_latent_std": float(seed_latents.std().item()),
    }
    tmp = pool_path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(pool_path)
    print(
        f"[Pool] Saved {seed_histories.shape[0]} seed histories & {n_ode} ODE pairs "
        f"in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return payload


@torch.no_grad()
def quick_eval(
    model: nn.Module,
    pool: dict[str, torch.Tensor],
    num_steps: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    eval_init = pool["eval_init"].to(device)
    eval_actions = pool["eval_actions"].to(device)
    eval_noises = pool["eval_noises"].to(device)
    eval_oracle = pool["eval_oracle"].to(device)
    eval_len = eval_actions.shape[1]

    hist = eval_init.clone()
    frames = []
    for f_i in range(eval_len):
        nxt = generator_sample_frame(
            model, hist, eval_actions[:, f_i], eval_noises[:, f_i], num_steps
        )
        frames.append(nxt)
        hist = torch.cat([hist[:, 4:], nxt], dim=1)
    pred = torch.stack(frames, dim=1)  # [n_eval, 32, 4, 32, 32]

    f1_mse = F.mse_loss(pred[:, 0], eval_oracle[:, 0]).item()
    f1_l1 = F.l1_loss(pred[:, 0], eval_oracle[:, 0]).item()
    f8_l1 = F.l1_loss(pred[:, :8], eval_oracle[:, :8]).item()
    f16_l1 = F.l1_loss(pred[:, :16], eval_oracle[:, :16]).item()
    f32_std = pred[:, -1].std().item()
    oracle_std = eval_oracle[:, -1].std().item()
    std_drift = abs(f32_std - oracle_std)
    mean_drift = abs(pred[:, -1].mean().item() - eval_oracle[:, -1].mean().item())

    # Action sensitivity on first eval window
    h0 = eval_init[:1].expand(NUM_ACTIONS, -1, -1, -1)
    z0 = eval_noises[:1, 0].expand(NUM_ACTIONS, -1, -1, -1)
    a_all = torch.arange(NUM_ACTIONS, device=device)
    act_outs = generator_sample_frame(model, h0, a_all, z0, num_steps)
    pairwise = (act_outs.unsqueeze(0) - act_outs.unsqueeze(1)).abs().mean(dim=(2, 3, 4))
    mask = ~torch.eye(NUM_ACTIONS, dtype=torch.bool, device=device)
    act_sep = pairwise[mask].mean().item()

    if was_training:
        model.train()
        freeze_batchnorm(model)
    return {
        "f1_mse": round(f1_mse, 5),
        "f1_l1": round(f1_l1, 5),
        "f8_l1": round(f8_l1, 5),
        "f16_l1": round(f16_l1, 5),
        "f32_std": round(f32_std, 4),
        "std_drift": round(std_drift, 4),
        "mean_drift": round(mean_drift, 4),
        "act_sep": round(act_sep, 4),
    }


def update_ema(ema: nn.Module, src: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p_src in zip(ema.parameters(), src.parameters()):
            p_ema.mul_(decay).add_(p_src, alpha=1.0 - decay)


def save_checkpoint(
    out_dir: Path,
    tag: str,
    stage: str,
    step: int,
    gen: nn.Module,
    ema: nn.Module,
    fake: nn.Module | None,
    metrics: dict,
) -> Path:
    ckpt = {
        "stage": stage,
        "step": step,
        "gen": gen.state_dict(),
        "ema": ema.state_dict(),
        "fake": fake.state_dict() if fake is not None else None,
        "metrics": metrics,
    }
    path = out_dir / f"{tag}.pt"
    tmp = out_dir / f".{tag}.pt.tmp"
    torch.save(ckpt, tmp)
    tmp.replace(path)
    latest = out_dir / "latest.pt"
    latest_tmp = out_dir / ".latest.pt.tmp"
    torch.save(ckpt, latest_tmp)
    latest_tmp.replace(latest)
    return path


def append_metric(out_dir: Path, row: dict) -> None:
    with (out_dir / "metrics.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


class StepSelfForcingONNX(nn.Module):
    """Drop-in CFG-free batch=1 ONNX wrapper matching step.onnx I/O."""

    @torch.no_grad()
    def __init__(self, model: nn.Module, num_steps: int):
        super().__init__()
        self.num_steps = num_steps
        sigmas = SIGMA_SCHEDULES[num_steps]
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

        sana = model.sana
        assert sana.pos_embed_ms is not None
        self.embed = sana.x_embedder
        self.attns = nn.ModuleList([FastLiteLA(block.attn) for block in sana.blocks])
        self.mlps = nn.ModuleList([FastGLUMBConv(block.mlp) for block in sana.blocks])
        self.norm_eps = [block.norm1.eps for block in sana.blocks]
        self.final_linear = (
            sana.final_linear
            if hasattr(sana, "final_linear")
            else sana.final_layer.linear
        )
        self.final_eps = sana.final_layer.norm_final.eps

        t_tensor = torch.tensor(
            [sigmas[i] * 1000.0 for i in range(num_steps)],
            dtype=torch.float32,
            device=sana.pos_embed_ms.device,
        )
        time_emb = sana.t_embedder(t_tensor)
        modulation = sana.t_block(time_emb).reshape(num_steps, 6, 128)
        self.register_buffer("position", sana.pos_embed_ms.float())
        dts = [sigmas[i + 1] - sigmas[i] for i in range(num_steps)]
        self.register_buffer("dt", torch.tensor(dts, dtype=torch.float32))

        shifts, scales, gates, shifts_ff, scales_ff, gates_ff = [], [], [], [], [], []
        final_shifts, final_scales = [], []
        for i in range(num_steps):
            s1, sc1, g1, s2, sc2, g2 = [], [], [], [], [], []
            for block in sana.blocks:
                sh, sc, ga, shf, scf, gaf = (
                    block.scale_shift_table + modulation[i]
                ).unbind(0)
                s1.append(sh.squeeze(0))
                sc1.append((1 + sc).squeeze(0))
                g1.append(ga.squeeze(0))
                s2.append(shf.squeeze(0))
                sc2.append((1 + scf).squeeze(0))
                g2.append(gaf.squeeze(0))
            shifts.append(torch.stack(s1))
            scales.append(torch.stack(sc1))
            gates.append(torch.stack(g1))
            shifts_ff.append(torch.stack(s2))
            scales_ff.append(torch.stack(sc2))
            gates_ff.append(torch.stack(g2))
            fsh, fsc = (sana.final_layer.scale_shift_table + time_emb[i]).unbind(0)
            final_shifts.append(fsh)
            final_scales.append(1 + fsc)
        self.register_buffer("shifts", torch.stack(shifts))
        self.register_buffer("scales", torch.stack(scales))
        self.register_buffer("gates", torch.stack(gates))
        self.register_buffer("shifts_ff", torch.stack(shifts_ff))
        self.register_buffer("scales_ff", torch.stack(scales_ff))
        self.register_buffer("gates_ff", torch.stack(gates_ff))
        self.register_buffer("final_shifts", torch.stack(final_shifts))
        self.register_buffer("final_scales", torch.stack(final_scales))

        actions = torch.eye(NUM_ACTIONS, device=sana.pos_embed_ms.device)
        tokens = sana.attention_y_norm(sana.y_embedder(actions, train=False))
        projections = []
        for block in sana.blocks:
            _, value = block.cross_attn.kv_linear(tokens).chunk(2, dim=-1)
            projections.append(block.cross_attn.proj(value))
        self.register_buffer("action_bias", torch.cat(projections, dim=-1))

    def forward(self, history, action, noise):
        dtype = self.position.dtype
        h = history.to(dtype)
        a = action.to(dtype)
        latent = noise.to(dtype)
        obs = self.project(self.history(h) + self.skip(h))
        residual = self.residual(obs)
        packed = (a @ self.action_bias).unsqueeze(1)
        biases = tuple(packed[..., i * 128 : (i + 1) * 128] for i in range(12))
        for i in range(self.num_steps):
            x = self.embed(torch.cat([latent, obs], dim=1)) + self.position
            for j in range(12):
                norm = F.layer_norm(
                    x, (128,), self.scales[i, j], self.shifts[i, j], self.norm_eps[j]
                )
                x = x + self.gates[i, j] * self.attns[j](norm, 1) + biases[j]
                norm = F.layer_norm(
                    x,
                    (128,),
                    self.scales_ff[i, j],
                    self.shifts_ff[i, j],
                    self.norm_eps[j],
                )
                x = x + self.gates_ff[i, j] * self.mlps[j](norm, 1)
            x = F.layer_norm(
                x, (128,), self.final_scales[i], self.final_shifts[i], self.final_eps
            )
            velocity = self.final_linear(x).transpose(1, 2).reshape(1, 4, 32, 32)
            latent = latent + self.dt[i] * (velocity + residual)
        return latent.float()


@torch.no_grad()
def export_onnx_model(
    ema_model: nn.Module, num_steps: int, out_path: Path, pool: dict[str, torch.Tensor]
) -> float:
    cpu_model = clone_model(ema_model, torch.device("cpu"), trainable=False)
    wrapper = StepSelfForcingONNX(cpu_model, num_steps).cpu().eval()
    h = pool["eval_init"][:1].float()
    a = F.one_hot(torch.tensor([ACTION_TO_IDX["LEFT"]]), NUM_ACTIONS).float()
    z = pool["eval_noises"][:1, 0].float()

    ref = generator_sample_frame(
        cpu_model, h, torch.tensor([ACTION_TO_IDX["LEFT"]]), z, num_steps
    ).numpy()
    wrapped = wrapper(h, a, z).numpy()
    wrap_err = float(np.abs(wrapped - ref).max())
    assert wrap_err < 1e-4, f"Wrapper mismatch vs PyTorch: {wrap_err}"

    torch.onnx.export(
        wrapper,
        (h, a, z),
        str(out_path),
        input_names=["history", "action", "noise"],
        output_names=["latent"],
        opset_version=18,
        dynamo=False,
        external_data=False,
    )
    graph = onnx.load(str(out_path)).graph
    assert [i.name for i in graph.input] == ["history", "action", "noise"]
    assert [o.name for o in graph.output] == ["latent"]

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    (ort_out,) = sess.run(
        ["latent"],
        {"history": h.numpy(), "action": a.numpy(), "noise": z.numpy()},
    )
    ort_err = float(np.abs(ort_out - ref).max())
    assert ort_err < 1e-4, f"ONNX parity mismatch: {ort_err}"
    print(
        f"[Export] {out_path.name}: {out_path.stat().st_size / 1e6:.2f} MB, "
        f"max_err vs PyTorch = {ort_err:.2e}",
        flush=True,
    )
    return ort_err


def train(args: argparse.Namespace) -> None:
    device = pick_device()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir.parent / "_cache"

    print(
        f"[SelfForcing] device={device} steps={args.num_steps} "
        f"ode_steps={args.ode_steps} sf_steps={args.sf_steps} rollout={args.rollout_len}",
        flush=True,
    )

    teacher, _ = load_teacher(device)
    pool = build_or_load_pools(teacher, cache_dir, device)

    gen = clone_model(teacher, device, trainable=True)
    ema = clone_model(gen, device, trainable=False)

    # Step 0 baseline eval (before any post-training, CFG-free init)
    m0 = quick_eval(ema, pool, args.num_steps, device)
    print(f"[Init step 0] {m0}", flush=True)
    append_metric(out_dir, {"stage": "init", "step": 0, **m0})

    # ── Stage 1: ODE Initialization (CFG=4.5 -> CFG-free T-step) ──────────────
    seed_histories = pool["seed_histories"]
    ode_h_idx = pool["ode_h_idx"]
    ode_actions = pool["ode_actions"]
    ode_noises = pool["ode_noises"]
    ode_targets = pool["ode_targets"]
    n_ode = ode_targets.shape[0]
    sigmas = SIGMA_SCHEDULES[args.num_steps]

    opt_ode = torch.optim.AdamW(
        [p for p in gen.parameters() if p.requires_grad],
        lr=args.ode_lr,
        weight_decay=0.0,
        betas=(0.9, 0.999),
    )
    sched_ode = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ode, T_max=max(1, args.ode_steps), eta_min=args.ode_lr * 0.1
    )

    rng = torch.Generator().manual_seed(args.seed)
    t_stage1 = time.perf_counter()
    for step in range(1, args.ode_steps + 1):
        idx = torch.randint(0, n_ode, (args.ode_batch,), generator=rng)
        h = seed_histories[ode_h_idx[idx]].to(device)
        a = ode_actions[idx].to(device)
        z = ode_noises[idx].to(device)
        target = ode_targets[idx].to(device)

        opt_ode.zero_grad(set_to_none=True)
        obs = gen.encode_obs(h)
        # Step 1 (sigma=1.0): x_hat = z - v(z, 1000) -> target
        x0_1, v1 = generator_step_denoise(gen, z, sigmas[0], a, obs)
        loss = F.mse_loss(x0_1, target)
        if args.num_steps == 2:
            # Step 2 (sigma=0.5): align both exact Euler state & target-interpolated state
            x_mid = z + (sigmas[1] - sigmas[0]) * v1.detach()
            x0_2, _ = generator_step_denoise(gen, x_mid, sigmas[1], a, obs)
            loss = 0.4 * loss + 0.6 * F.mse_loss(x0_2, target)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
        opt_ode.step()
        sched_ode.step()
        update_ema(ema, gen, decay=0.98)

        if step % 50 == 0 or step == args.ode_steps:
            ev = quick_eval(ema, pool, args.num_steps, device)
            row = {
                "stage": "ode_init",
                "step": step,
                "loss": round(loss.item(), 5),
                "elapsed_s": round(time.perf_counter() - t_stage1, 1),
                **ev,
            }
            print(f"[ODE {step:4d}/{args.ode_steps}] {row}", flush=True)
            append_metric(out_dir, row)
        if step % 150 == 0 or step == args.ode_steps:
            save_checkpoint(
                out_dir, f"ode_step{step}", "ode_init", step, gen, ema, None, {}
            )

    # ── Stage 2: Self Forcing Post-Training with DMD (Algorithm 1) ────────────
    fake = clone_model(teacher, device, trainable=True)

    # Start generator from ODE-init EMA weights for smoother DMD takeoff
    gen.load_state_dict(ema.state_dict())
    gen.train()
    freeze_batchnorm(gen)

    opt_gen = torch.optim.AdamW(
        [p for p in gen.parameters() if p.requires_grad],
        lr=args.sf_lr,
        betas=(0.0, 0.999),
        weight_decay=0.0,
    )
    opt_fake = torch.optim.AdamW(
        [p for p in fake.parameters() if p.requires_grad],
        lr=args.fake_lr,
        betas=(0.0, 0.999),
        weight_decay=0.0,
    )

    n_hist = seed_histories.shape[0]
    t_stage2 = time.perf_counter()
    best_score = math.inf

    for step in range(1, args.sf_steps + 1):
        # Sample initial histories and coherent action rollout of length N
        h_idx = torch.randint(0, n_hist, (args.sf_batch,), generator=rng)
        hist = seed_histories[h_idx].to(device)
        actions = sample_coherent_actions(args.sf_batch, args.rollout_len, rng, device)

        # Stochastic gradient truncation step s ~ Uniform({1, ..., T}) (Algorithm 1)
        grad_step = int(
            torch.randint(1, args.num_steps + 1, (1,), generator=rng).item()
        )

        # Autoregressive self-rollout: condition frame i on generator's own detached outputs
        rollout_h: list[torch.Tensor] = []
        rollout_a: list[torch.Tensor] = []
        rollout_x: list[torch.Tensor] = []
        for frame_i in range(args.rollout_len):
            noise = torch.randn((args.sf_batch, *LATENT_SHAPE), generator=rng).to(
                device
            )
            a_i = actions[:, frame_i]
            x_hat = generator_sample_frame(
                gen, hist, a_i, noise, args.num_steps, grad_step=grad_step
            )
            rollout_h.append(hist)
            rollout_a.append(a_i)
            rollout_x.append(x_hat)
            # Detach self-generated frame before feeding into next step's history (Alg. 1)
            hist = torch.cat([hist[:, 4:], x_hat.detach()], dim=1)

        # Select 1 early frame + 2 late frames from self-rollout for DMD + critic
        early_i = int(
            torch.randint(0, max(1, args.rollout_len // 2), (1,), generator=rng).item()
        )
        late_1 = args.rollout_len - 2
        late_2 = args.rollout_len - 1
        chosen = (
            [early_i, late_1, late_2]
            if args.rollout_len >= 3
            else list(range(args.rollout_len))
        )

        h_sel = torch.cat([rollout_h[i] for i in chosen], dim=0)
        a_sel = torch.cat([rollout_a[i] for i in chosen], dim=0)
        x_sel = torch.cat([rollout_x[i] for i in chosen], dim=0)
        x_det = x_sel.detach()
        b_sel = x_det.shape[0]

        # 2a. Update Fake-Score Critic on detached self-rolled distribution p_theta
        fake_loss_val = 0.0
        for _ in range(args.critic_steps):
            sigma_f = (
                torch.rand((b_sel, 1, 1, 1), generator=rng).to(device) * 0.90 + 0.05
            )
            eps_f = torch.randn(x_det.shape, generator=rng).to(device)
            x_noisy_f = (1.0 - sigma_f) * x_det + sigma_f * eps_f
            t_f = sigma_f.view(-1) * 1000.0
            v_target = eps_f - x_det

            opt_fake.zero_grad(set_to_none=True)
            v_fake_pred = fake(
                x_noisy_f, t_f, action_to_cond(a_sel), obs_latent=fake.encode_obs(h_sel)
            )
            loss_fake = F.mse_loss(v_fake_pred, v_target)
            loss_fake.backward()
            torch.nn.utils.clip_grad_norm_(fake.parameters(), 1.0)
            opt_fake.step()
            fake_loss_val = loss_fake.item()

        # 2b. Generator DMD Update on Self-Rolled Frames (after critic warmup)
        dmd_norm = 0.0
        anchor_val = 0.0
        if step > args.critic_warmup:
            sigma_g = (
                torch.rand((b_sel, 1, 1, 1), generator=rng).to(device) * 0.86 + 0.06
            )
            eps_g = torch.randn(x_sel.shape, generator=rng).to(device)
            x_noisy_g = (1.0 - sigma_g) * x_det + sigma_g * eps_g
            t_g = sigma_g.view(-1) * 1000.0

            with torch.no_grad():
                v_real = teacher_velocity_cfg(teacher, x_noisy_g, t_g, a_sel, h_sel)
                v_fake = fake(
                    x_noisy_g,
                    t_g,
                    action_to_cond(a_sel),
                    obs_latent=fake.encode_obs(h_sel),
                )
                mu_real = x_noisy_g - sigma_g * v_real
                mu_fake = x_noisy_g - sigma_g * v_fake
                scale = (
                    (mu_real - x_det)
                    .abs()
                    .mean(dim=(1, 2, 3), keepdim=True)
                    .clamp(min=0.05)
                )
                dmd_grad = ((mu_fake - mu_real) / scale).clamp(-5.0, 5.0)
                dmd_norm = dmd_grad.abs().mean().item()

            loss_dmd = 0.5 * F.mse_loss(x_sel, (x_det - dmd_grad).detach())

            # Light ODE anchor prevents mode drift while DMD fixes multi-step exposure bias
            loss_total = loss_dmd
            if args.anchor_weight > 0.0:
                a_idx = torch.randint(0, n_ode, (args.sf_batch,), generator=rng)
                ah = seed_histories[ode_h_idx[a_idx]].to(device)
                aa = ode_actions[a_idx].to(device)
                az = ode_noises[a_idx].to(device)
                at = ode_targets[a_idx].to(device)
                ax = generator_sample_frame(
                    gen, ah, aa, az, args.num_steps, grad_step=grad_step
                )
                loss_anchor = F.mse_loss(ax, at)
                anchor_val = loss_anchor.item()
                loss_total = loss_total + args.anchor_weight * loss_anchor

            opt_gen.zero_grad(set_to_none=True)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0)
            opt_gen.step()
            update_ema(ema, gen, decay=0.985)

        if step % 25 == 0 or step == args.sf_steps:
            ev = quick_eval(ema, pool, args.num_steps, device)
            row = {
                "stage": "self_forcing_dmd",
                "step": step,
                "fake_loss": round(fake_loss_val, 5),
                "dmd_norm": round(dmd_norm, 4),
                "anchor_loss": round(anchor_val, 5),
                "elapsed_s": round(time.perf_counter() - t_stage2, 1),
                **ev,
            }
            print(f"[SF  {step:4d}/{args.sf_steps}] {row}", flush=True)
            append_metric(out_dir, row)
            # Track best checkpoint by rollout fidelity + low std drift
            score = ev["f16_l1"] + 0.5 * ev["std_drift"]
            if step > args.critic_warmup and score < best_score:
                best_score = score
                save_checkpoint(
                    out_dir, "best", "self_forcing_dmd", step, gen, ema, fake, row
                )

        if step % 100 == 0 or step == args.sf_steps:
            save_checkpoint(
                out_dir, f"sf_step{step}", "self_forcing_dmd", step, gen, ema, fake, {}
            )

    # Export best EMA checkpoint (fallback to final EMA)
    best_path = out_dir / "best.pt"
    if best_path.is_file():
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        ema.load_state_dict(best_ckpt["ema"])
        print(
            f"[Export] Using best checkpoint from step {best_ckpt['step']}", flush=True
        )

    onnx_path = out_dir / f"step_sf_{args.num_steps}step.onnx"
    export_onnx_model(ema, args.num_steps, onnx_path, pool)


def main() -> None:
    parser = argparse.ArgumentParser(description="Self Forcing + DMD for Sana Pac-Man")
    parser.add_argument("--num-steps", type=int, choices=(1, 2), default=1)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ode-steps", type=int, default=300)
    parser.add_argument("--ode-batch", type=int, default=16)
    parser.add_argument("--ode-lr", type=float, default=1.5e-4)
    parser.add_argument("--sf-steps", type=int, default=200)
    parser.add_argument("--sf-batch", type=int, default=4)
    parser.add_argument("--rollout-len", type=int, default=6)
    parser.add_argument("--critic-steps", type=int, default=2)
    parser.add_argument("--critic-warmup", type=int, default=20)
    parser.add_argument("--sf-lr", type=float, default=1.5e-5)
    parser.add_argument("--fake-lr", type=float, default=5e-5)
    parser.add_argument("--anchor-weight", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
