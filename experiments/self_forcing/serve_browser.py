"""Serve a playable browser Pac-Man console comparing Self Forcing vs Baseline."""

from __future__ import annotations

import argparse
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import NamedTuple

EVAL_LAB_ROOT = Path(__file__).resolve().parents[2]
SANA_ROOT = Path("/Users/taha/Repos/sana-fork")
WEB_DIST = SANA_ROOT / "web" / "dist"
SF_LOGS = EVAL_LAB_ROOT / "logs" / "self_forcing"
DECODER_PS = EVAL_LAB_ROOT / "logs/pacman_decoder/ps_m_20261213_142614/decoder_ps.onnx"

sys.path.insert(0, str(SANA_ROOT))
sys.path.insert(0, str(EVAL_LAB_ROOT / "experiments" / "self_forcing"))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")
os.environ.setdefault("DPM_TQDM", "True")

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from train_self_forcing import (
    ACTION_TO_IDX,
    NUM_ACTIONS,
    StepSelfForcingONNX,
    generator_sample_frame,
    load_teacher,
)


class ModelSpec(NamedTuple):
    slug: str
    label: str
    badge: str
    step_fp32: Path
    step_fp16: Path
    decoder_fp32: Path
    decoder_fp16: Path


MODELS: dict[str, ModelSpec] = {
    "real": ModelSpec(
        slug="real",
        label="Real-Data SF 1-Step",
        badge="Real-Data Self Forcing · 1-Step (Modal Streaming)",
        step_fp32=SF_LOGS / "sf_real_1step" / "step_sf_real_1step.onnx",
        step_fp16=SF_LOGS / "sf_real_1step" / "step_sf_real_1step_fp16.onnx",
        decoder_fp32=DECODER_PS if DECODER_PS.is_file() else WEB_DIST / "decoder.onnx",
        decoder_fp16=WEB_DIST / "decoder-fp16.onnx",
    ),
    "sf1": ModelSpec(
        slug="sf1",
        label="Teacher-SF 1-Step",
        badge="Teacher Self Forcing · 1-Step CFG-Free",
        step_fp32=SF_LOGS / "sf_1step" / "step_sf_1step.onnx",
        step_fp16=SF_LOGS / "sf_1step" / "step_sf_1step_fp16.onnx",
        decoder_fp32=DECODER_PS if DECODER_PS.is_file() else WEB_DIST / "decoder.onnx",
        decoder_fp16=WEB_DIST / "decoder-fp16.onnx",
    ),
    "sf2": ModelSpec(
        slug="sf2",
        label="Teacher-SF 2-Step",
        badge="Teacher Self Forcing · 2-Step CFG-Free",
        step_fp32=SF_LOGS / "sf_2step" / "step_sf_2step.onnx",
        step_fp16=SF_LOGS / "sf_2step" / "step_sf_2step_fp16.onnx",
        decoder_fp32=DECODER_PS if DECODER_PS.is_file() else WEB_DIST / "decoder.onnx",
        decoder_fp16=WEB_DIST / "decoder-fp16.onnx",
    ),
    "baseline": ModelSpec(
        slug="baseline",
        label="Baseline",
        badge="Baseline · 2-Step CFG=4.5",
        step_fp32=WEB_DIST / "step.onnx",
        step_fp16=WEB_DIST / "step-fp16.onnx",
        decoder_fp32=WEB_DIST / "decoder.onnx",
        decoder_fp16=WEB_DIST / "decoder-fp16.onnx",
    ),
}

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".onnx": "application/octet-stream",
    ".bin": "application/octet-stream",
    ".gz": "application/gzip",
}

NOOP_SW = b"""self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.map(k => caches.delete(k)))).then(() => self.clients.claim())
));
"""

SWITCHER_CSS = """
.sf-nav {
  grid-column: 1 / -1;
  display: flex;
  gap: 8px;
  align-items: center;
  margin-top: 14px;
  padding: 6px;
  border-radius: 12px;
  background: #d8d7cf;
  box-shadow: inset 0 1px 2px #00000018;
  font-size: 13px;
}
.sf-nav a {
  flex: 1;
  text-align: center;
  padding: 7px 10px;
  border-radius: 8px;
  text-decoration: none;
  font-weight: 600;
  color: #464843;
  transition: background .15s, color .15s;
}
.sf-nav a:hover { background: #e8e7e0; color: #232525; }
.sf-nav a[aria-current="page"] {
  background: #232525;
  color: #faf9f4;
  box-shadow: 0 2px 6px #00000028;
}
"""


@torch.no_grad()
def export_fp16_onnx(ckpt_path: Path, num_steps: int, out_path: Path) -> None:
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    pool = torch.load(
        SF_LOGS / "_cache" / "seed_and_ode_pool.pt",
        map_location="cpu",
        weights_only=False,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model, _ = load_teacher(torch.device("cpu"))
    model.load_state_dict(ckpt["ema"])
    model.eval()

    h = pool["eval_init"][:1].float()
    a = F.one_hot(torch.tensor([ACTION_TO_IDX["LEFT"]]), NUM_ACTIONS).float()
    z = pool["eval_noises"][:1, 0].float()
    ref = generator_sample_frame(
        model, h, torch.tensor([ACTION_TO_IDX["LEFT"]]), z, num_steps
    ).numpy()

    fp16_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    wrapper = StepSelfForcingONNX(model, num_steps).to(fp16_dev).half().eval()
    actual = wrapper(h.to(fp16_dev), a.to(fp16_dev), z.to(fp16_dev)).cpu().numpy()
    err = float(np.abs(actual - ref).max())
    assert err < 0.05, f"FP16 parity error too high: {err}"

    torch.onnx.export(
        wrapper,
        (h.to(fp16_dev), a.to(fp16_dev), z.to(fp16_dev)),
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
    assert all(len(n.output) <= 6 for n in graph.node)
    print(
        f"[FP16 Export] {out_path.name}: {out_path.stat().st_size / 1e6:.2f} MB, "
        f"max_err vs FP32 = {err:.4f}",
        flush=True,
    )


def ensure_fp16_exports() -> None:
    targets = [
        (SF_LOGS / "sf_1step" / "best.pt", 1, MODELS["sf1"].step_fp16),
        (SF_LOGS / "sf_2step" / "best.pt", 2, MODELS["sf2"].step_fp16),
    ]
    for ckpt, steps, out_path in targets:
        if not out_path.is_file():
            export_fp16_onnx(ckpt, steps, out_path)
    for spec in MODELS.values():
        assert spec.step_fp32.is_file(), f"Missing {spec.step_fp32}"
        assert spec.step_fp16.is_file(), f"Missing {spec.step_fp16}"
        assert spec.decoder_fp32.is_file(), f"Missing {spec.decoder_fp32}"
        assert spec.decoder_fp16.is_file(), f"Missing {spec.decoder_fp16}"


def render_index(spec: ModelSpec) -> bytes:
    html = (WEB_DIST / "index.html").read_text(encoding="utf-8")
    link_parts = []
    for m in MODELS.values():
        current = ' aria-current="page"' if m.slug == spec.slug else ""
        link_parts.append(f'<a href="/{m.slug}/"{current}>{m.label}</a>')
    nav = f'<nav class="sf-nav" aria-label="Model variant">{"".join(link_parts)}</nav>'
    html = html.replace("</style>", f"{SWITCHER_CSS}</style>", 1)
    html = html.replace(
        "<title>Pacman — Sana World Model</title>",
        f"<title>Pacman — {spec.badge}</title>",
        1,
    )
    html = html.replace(
        '<span class="model">Sana <span>World Model</span></span>',
        f'<span class="model">{spec.badge}</span>',
        1,
    )
    html = html.replace("</header>", f"</header>\n    {nav}", 1)
    html = html.replace(
        'max="60" value="15" aria-valuetext="15 frames per second"',
        'max="120" value="15" aria-valuetext="15 frames per second"',
        1,
    )
    return html.encode("utf-8")


class PlayHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send_bytes(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        mime = MIME_TYPES.get(path.suffix, "application/octet-stream")
        self._send_bytes(path.read_bytes(), mime)

    def do_GET(self) -> None:
        clean = self.path.split("?", 1)[0]
        if clean in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/real/")
            self.end_headers()
            return

        parts = [p for p in clean.split("/") if p]
        slug = parts[0]
        if slug not in MODELS:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if len(parts) == 1 and not clean.endswith("/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", f"/{slug}/")
            self.end_headers()
            return

        spec = MODELS[slug]
        rel = parts[1] if len(parts) == 2 else ""
        if rel in ("", "index.html"):
            self._send_bytes(render_index(spec), MIME_TYPES[".html"])
            return
        if rel == "sw.js":
            self._send_bytes(NOOP_SW, MIME_TYPES[".js"])
            return

        overrides = {
            "step.onnx": spec.step_fp32,
            "step-fp16.onnx": spec.step_fp16,
            "decoder.onnx": spec.decoder_fp32,
            "decoder-fp16.onnx": spec.decoder_fp16,
        }
        if rel in overrides:
            self._send_file(overrides[rel])
            return

        static_path = WEB_DIST / rel
        if len(parts) == 2 and static_path.is_file():
            self._send_file(static_path)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8789)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    ensure_fp16_exports()
    if args.export_only:
        return

    server = ThreadingHTTPServer((args.host, args.port), PlayHandler)
    print(
        f"Serving Pac-Man Self Forcing Console at http://{args.host}:{args.port}/real/",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
