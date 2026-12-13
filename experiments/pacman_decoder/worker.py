"""Remote GPU training worker executed inside the Modal L4 container."""

import copy
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import AutoencoderTiny
from model import (
    DecoderSpec,
    TinyPixelShuffleDecoder,
    crispness_loss,
    transform_frame,
)
from PIL import Image

MAX_DOWNLOAD_RETRIES = 3


def download_shard(rel_path: str, hf_token: str) -> bytes:
    url = f"https://huggingface.co/datasets/Tahahah/PacmanDataset_3/resolve/main/{rel_path}"
    last_err: Exception | None = None
    for attempt in range(MAX_DOWNLOAD_RETRIES):
        try:
            req = urllib.request.Request(url)
            req.add_unredirected_header("Authorization", f"Bearer {hf_token}")
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_err = err
            time.sleep(min(2**attempt, 8))
    assert last_err is not None
    raise last_err


def decode_one_u8(raw_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(raw_bytes))
    return (transform_frame(img, 256) * 255.0).round().to(torch.uint8)


def load_and_encode(
    shard_paths: list[str],
    vae: AutoencoderTiny,
    device: torch.device,
    hf_token: str,
    t0: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_latents: list[torch.Tensor] = []
    all_rgbs: list[torch.Tensor] = []
    encode_bs = 256
    with ThreadPoolExecutor(max_workers=4) as pool:
        raw_shards = list(
            pool.map(lambda rel: download_shard(rel, hf_token), shard_paths)
        )
        for idx, (rel, raw) in enumerate(zip(shard_paths, raw_shards, strict=True)):
            table = pq.read_table(io.BytesIO(raw), columns=["frame_image"])
            byte_list = [item["bytes"] for item in table["frame_image"].to_pylist()]
            decoded = list(pool.map(decode_one_u8, byte_list))
            shard_rgbs = torch.stack(decoded, dim=0)
            shard_latents = torch.empty((len(decoded), 4, 32, 32), dtype=torch.float16)
            with torch.no_grad():
                for start in range(0, len(decoded), encode_bs):
                    end = min(start + encode_bs, len(decoded))
                    batch = (
                        shard_rgbs[start:end]
                        .to(device, dtype=torch.float32)
                        .div_(255.0)
                    )
                    shard_latents[start:end] = vae.encoder(batch).half().cpu()
            all_rgbs.append(shard_rgbs)
            all_latents.append(shard_latents)
            print(
                f"[data] shard {idx + 1}/{len(shard_paths)} {rel}: {len(decoded)} frames "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )
    return torch.cat(all_latents, dim=0), torch.cat(all_rgbs, dim=0)


@torch.no_grad()
def eval_model(
    net: torch.nn.Module,
    val_z: torch.Tensor,
    val_x: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    net.eval()
    n_val = val_z.shape[0]
    tot_loss = 0.0
    tot_l1 = 0.0
    tot_edge = 0.0
    tot_mse = 0.0
    tot_bright_l1 = 0.0
    eval_bs = 128
    for start in range(0, n_val, eval_bs):
        end = min(start + eval_bs, n_val)
        zb = val_z[start:end].to(device, dtype=torch.float32)
        xb = val_x[start:end].to(device, dtype=torch.float32).div_(255.0)
        rec = net(zb)
        loss, l1_val, edge_val = crispness_loss(rec, xb)
        bs = end - start
        tot_loss += loss.item() * bs
        tot_l1 += l1_val * bs
        tot_edge += edge_val * bs
        tot_mse += (rec - xb).pow(2).mean().item() * bs
        bright = (xb.amax(dim=1, keepdim=True) > 0.15).float()
        b_l1 = ((rec - xb).abs() * bright).sum() / (bright.sum() * 3.0 + 1e-8)
        tot_bright_l1 += b_l1.item() * bs
    mse = tot_mse / n_val
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    net.train()
    return {
        "val_loss": tot_loss / n_val,
        "val_l1": tot_l1 / n_val,
        "val_edge": tot_edge / n_val,
        "val_bright_l1": tot_bright_l1 / n_val,
        "val_psnr": psnr,
    }


def serialize_ckpt(
    net: torch.nn.Module,
    spec: DecoderSpec,
    step: int,
    metrics: dict[str, float],
) -> bytes:
    buf = io.BytesIO()
    torch.save(
        {
            "step": step,
            "spec": spec.to_dict(),
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "metrics": metrics,
        },
        buf,
    )
    return buf.getvalue()


def main() -> None:
    assert len(sys.argv) == 3, "Usage: worker.py <config.json> <output_dir>"
    config = json.loads(Path(sys.argv[1]).read_text())
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = str(config["run_id"])
    steps = int(config["steps"])
    batch_size = int(config["batch_size"])
    lr = float(config["lr"])
    save_every = int(config["save_every"])
    noise_prob = float(config["noise_prob"])
    noise_max_std = float(config["noise_max_std"])
    r2_bucket = str(config["r2_bucket"])
    resume_r2_key = str(config.get("resume_r2_key", ""))
    start_step = int(config.get("start_step", 0))
    train_shards = list(config["train_shards"])
    val_shard = str(config["val_shard"])
    spec = DecoderSpec(**config["spec"])

    hf_token = os.environ["HUGGINGFACE_TOKEN"]
    r2_acct = os.environ["R2_ACCOUNT_ID"]
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{r2_acct}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )
    r2_prefix = f"pacman_decoder/{run_id}"

    def upload_bytes(name: str, payload: bytes) -> None:
        s3.put_object(Bucket=r2_bucket, Key=f"{r2_prefix}/{name}", Body=payload)

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(42)

    t0 = time.time()
    vae = AutoencoderTiny.from_pretrained("madebyollin/taesd").to(device).eval()
    for param in vae.parameters():
        param.requires_grad = False

    train_z, train_x = load_and_encode(train_shards, vae, device, hf_token, t0)
    val_z, val_x = load_and_encode([val_shard], vae, device, hf_token, t0)
    del vae
    torch.cuda.empty_cache()

    n_train = train_z.shape[0]
    n_val = val_z.shape[0]
    print(
        f"[ready] train={n_train} frames, val={n_val} frames in {time.time() - t0:.1f}s",
        flush=True,
    )

    model = TinyPixelShuffleDecoder(spec).to(device)
    if resume_r2_key:
        obj = s3.get_object(Bucket=r2_bucket, Key=resume_r2_key)
        prior = torch.load(
            io.BytesIO(obj["Body"].read()), map_location="cpu", weights_only=False
        )
        model.load_state_dict(prior["state_dict"])
        print(
            f"[resume] loaded {resume_r2_key} (prior step={prior['step']})",
            flush=True,
        )
    ema = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] TinyPixelShuffleDecoder params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = 200 if resume_r2_key else 500
    ema_decay = 0.998

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    history: list[dict[str, float | int]] = []
    best_val_loss = float("inf")
    best_bytes = b""
    t_train = time.time()
    rng = np.random.default_rng(42 + start_step)

    for local_step in range(1, steps + 1):
        global_step = start_step + local_step
        idx = torch.from_numpy(rng.integers(0, n_train, size=batch_size))
        zb = train_z[idx].to(device, dtype=torch.float32, non_blocking=True)
        xb = train_x[idx].to(device, dtype=torch.float32, non_blocking=True).div_(255.0)

        if noise_prob > 0.0:
            decay = max(0.25, 1.0 - local_step / steps)
            mask = (torch.rand(batch_size, 1, 1, 1, device=device) < noise_prob).float()
            sigma = torch.rand(batch_size, 1, 1, 1, device=device) * (
                noise_max_std * decay
            )
            zb = zb + mask * sigma * torch.randn_like(zb)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = model(zb)
            loss, l1_val, edge_val = crispness_loss(rec, xb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters(), strict=True):
                p_ema.lerp_(p, 1.0 - ema_decay)

        if local_step % 500 == 0:
            sps = local_step / (time.time() - t_train)
            print(
                f"[step {global_step:5d}/{start_step + steps}] train_loss={loss.item():.4f} "
                f"(l1={l1_val:.4f} edge={edge_val:.4f}) lr={sched.get_last_lr()[0]:.2e} "
                f"sps={sps:.1f}",
                flush=True,
            )

        if local_step % save_every == 0 or local_step == steps:
            metrics = eval_model(ema, val_z, val_x, device)
            record: dict[str, float | int] = {
                "step": global_step,
                "train_loss": round(loss.item(), 5),
                "elapsed_s": round(time.time() - t_train, 1),
                **{k: round(v, 5) for k, v in metrics.items()},
            }
            history.append(record)
            ckpt_bytes = serialize_ckpt(ema, spec, global_step, metrics)
            upload_bytes(f"ckpt_step_{global_step:05d}.pt", ckpt_bytes)
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                best_bytes = ckpt_bytes
                upload_bytes("best.pt", best_bytes)
            jsonl = "\n".join(json.dumps(r) for r in history) + "\n"
            upload_bytes("metrics.jsonl", jsonl.encode("utf-8"))
            print(
                f"[ckpt {global_step:5d}] val_loss={metrics['val_loss']:.4f} "
                f"val_psnr={metrics['val_psnr']:.2f}dB "
                f"val_bright_l1={metrics['val_bright_l1']:.4f} "
                f"best={best_val_loss:.4f} (r2://{r2_bucket}/{r2_prefix})",
                flush=True,
            )

    assert best_bytes, "Training must produce at least one checkpoint"
    (out_dir / "best.pt").write_bytes(best_bytes)
    (out_dir / "metrics.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
