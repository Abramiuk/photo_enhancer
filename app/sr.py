"""Модель SRNet і тайловий інференс — той самий код, що в photo_upscaler.ipynb."""
import math
import os
from pathlib import Path

# Якщо якась операція не підтримується на MPS — виконати її на CPU, а не падати
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))   # residual: вхід + поправка


class SRNet(nn.Module):
    def __init__(self, n_blocks=8, filters=48, scale=2):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(3, filters, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(filters) for _ in range(n_blocks)],
                                  nn.Conv2d(filters, filters, 3, padding=1))
        self.tail = nn.Conv2d(filters, 3 * scale ** 2, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)
        # Радіус рецептивного поля в LR-пікселях = мінімальне перекриття тайлів без швів
        self.receptive_radius = (1 + 2 * n_blocks + 1 + 1) + 2

    def forward(self, x):
        f = self.head(x)
        f = f + self.body(f)
        residual = self.shuffle(self.tail(f))
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return base + residual


def pick_device() -> torch.device:
    # MPS (MacBook) → CUDA → CPU
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device: torch.device):
    # Дочекатися завершення обчислень на GPU, щоб час вимірювався чесно
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def load_model(path: Path, device: torch.device):
    # Чекпоінт з ноутбука: {"model": state_dict, "cfg": {...}, "epoch": ..., "val_psnr": ...}
    state = torch.load(path, map_location=device)
    model = SRNet(**state["cfg"]).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def make_tiles(width, height, tile=512, overlap=32):
    # Кількість тайлів по осях і рівномірний крок (без тонкого залишку в кінці)
    nx, ny = math.ceil(width / tile), math.ceil(height / tile)
    sx, sy = math.ceil(width / nx), math.ceil(height / ny)
    tiles = []
    for iy in range(ny):
        for ix in range(nx):
            x0, y0 = ix * sx, iy * sy
            if x0 >= width or y0 >= height:
                continue
            x1, y1 = min(x0 + sx, width), min(y0 + sy, height)
            # pad = core + запас overlap з кожного боку, але не за межі фото
            px0, py0 = max(x0 - overlap, 0), max(y0 - overlap, 0)
            px1, py1 = min(x1 + overlap, width), min(y1 + overlap, height)
            tiles.append({"core": (x0, y0, x1, y1), "pad": (px0, py0, px1, py1)})
    return tiles


def _to_tensor(img_uint8):
    # HWC uint8 → [1, 3, H, W] float у [0, 1]
    return torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).unsqueeze(0).float().div(255)


def _to_uint8(t):
    # [1, 3, H, W] float → HWC uint8
    return t.clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0).cpu().numpy()


@torch.inference_mode()
def tiled_upscale(model, lr: np.ndarray, device: torch.device, tile=512, overlap=None) -> np.ndarray:
    # Будь-який розмір входу: менші за тайл фото — просто один тайл
    if overlap is None:
        overlap = model.receptive_radius
    scale = model.scale
    h, w = lr.shape[:2]
    out = np.empty((h * scale, w * scale, 3), dtype=np.uint8)   # результат одразу в uint8
    for t in make_tiles(w, h, tile, overlap):
        x0, y0, x1, y1 = t["core"]
        px0, py0, px1, py1 = t["pad"]
        y = model(_to_tensor(lr[py0:py1, px0:px1]).to(device))
        # Залишити з виходу лише core (координати × scale)
        cy0, cx0 = (y0 - py0) * scale, (x0 - px0) * scale
        y = y[:, :, cy0:cy0 + (y1 - y0) * scale, cx0:cx0 + (x1 - x0) * scale]
        out[y0 * scale:y1 * scale, x0 * scale:x1 * scale] = _to_uint8(y)
    return out
