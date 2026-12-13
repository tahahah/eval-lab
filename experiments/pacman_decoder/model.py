"""Tiny PixelShuffle(2) decoder for frozen TAESD f8c4 Pac-Man latents."""

from dataclasses import asdict, dataclass

import torch
from PIL import Image
from torch import nn
from torchvision import transforms


@dataclass(frozen=True)
class DecoderSpec:
    c32: int = 96
    c64: int = 64
    c128: int = 32
    b32: int = 3
    b64: int = 3
    b128: int = 2

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def icnr_init(conv: nn.Conv2d, scale: int = 2) -> None:
    """Initialize PixelShuffle conv so each scale x scale sub-pixel group starts identical."""
    out_ch, in_ch, kh, kw = conv.weight.shape
    factor = scale * scale
    assert out_ch % factor == 0
    sub_ch = out_ch // factor
    sub_weight = torch.empty(sub_ch, in_ch, kh, kw, device=conv.weight.device)
    nn.init.kaiming_normal_(sub_weight, nonlinearity="relu")
    with torch.no_grad():
        conv.weight.copy_(sub_weight.repeat_interleave(factor, dim=0))
        if conv.bias is not None:
            conv.bias.zero_()


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
        with torch.no_grad():
            self.conv2.weight.mul_(0.2)
            self.conv2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.relu(self.conv1(x)))


class TinyPixelShuffleDecoder(nn.Module):
    """Maps frozen TAESD latents [B, 4, 32, 32] -> RGB [B, 3, 256, 256] in [0, 1]."""

    def __init__(self, spec: DecoderSpec) -> None:
        super().__init__()
        self.spec = spec
        up1 = nn.Conv2d(spec.c32, spec.c64 * 4, 3, padding=1)
        up2 = nn.Conv2d(spec.c64, spec.c128 * 4, 3, padding=1)
        up3 = nn.Conv2d(spec.c128, 12, 3, padding=1)
        icnr_init(up1, 2)
        icnr_init(up2, 2)
        icnr_init(up3, 2)

        layers: list[nn.Module] = [
            nn.Conv2d(4, spec.c32, 3, padding=1),
            nn.ReLU(inplace=True),
            *[ResBlock(spec.c32) for _ in range(spec.b32)],
            up1,
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
            *[ResBlock(spec.c64) for _ in range(spec.b64)],
            up2,
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True),
            *[ResBlock(spec.c128) for _ in range(spec.b128)],
            up3,
            nn.PixelShuffle(2),
            nn.Hardtanh(0.0, 1.0),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.layers(torch.tanh(z / 3.0) * 3.0)


def make_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    m = max(w, h)
    pad = [(m - w) // 2, (m - h) // 2, (m - w + 1) // 2, (m - h + 1) // 2]
    return transforms.functional.pad(image, pad, fill=0)


def transform_frame(image: Image.Image, resolution: int = 256) -> torch.Tensor:
    """Exact Pac-Man preprocessing from finetune_taesd_decoder.py -> [3, H, W] in [0, 1]."""
    img = make_square(image.convert("RGB"))
    img = transforms.functional.resize(img, resolution)
    img = transforms.functional.hflip(img)
    img = img.rotate(90, expand=True)
    return transforms.functional.to_tensor(img)


def crispness_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    bright_thr: float = 0.15,
    bright_w: float = 9.0,
    edge_w: float = 0.5,
) -> tuple[torch.Tensor, float, float]:
    """Bright-pixel-weighted L1 + spatial L1 gradient matching."""
    bright = target.amax(dim=1, keepdim=True)
    weights = 1.0 + bright_w * (bright > bright_thr).float()
    l1 = (weights * (recon - target).abs()).mean()
    rgx = (recon[..., :, 1:] - recon[..., :, :-1]).abs()
    rgy = (recon[..., 1:, :] - recon[..., :-1, :]).abs()
    tgx = (target[..., :, 1:] - target[..., :, :-1]).abs()
    tgy = (target[..., 1:, :] - target[..., :-1, :]).abs()
    edge = (rgx - tgx).abs().mean() + (rgy - tgy).abs().mean()
    return l1 + edge_w * edge, l1.item(), edge.item()


def count_macs_by_resolution(model: nn.Module) -> dict[int, int]:
    """Return Conv2d MACs grouped by output spatial resolution."""
    by_res: dict[int, int] = {}
    hooks = []

    def hook(mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        assert isinstance(mod, nn.Conv2d)
        _, cout, h, w = out.shape
        cin = mod.in_channels // mod.groups
        kh, kw = mod.kernel_size
        by_res[h] = by_res.get(h, 0) + cout * cin * kh * kw * h * w

    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, 4, 32, 32))
    for handle in hooks:
        handle.remove()
    return by_res
