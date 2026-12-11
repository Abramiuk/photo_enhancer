"""FastAPI-сервіс: POST /api/upscale приймає фото будь-якого розміру і повертає ×2."""
import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from .sr import load_model, make_tiles, pick_device, sync, tiled_upscale

# --- Налаштування через змінні середовища ---
MODEL_PATH = Path(os.getenv("MODEL_PATH", "checkpoints/D16/best.pt"))
TILE = int(os.getenv("TILE", "512"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))
MAX_INPUT_MP = float(os.getenv("MAX_INPUT_MP", "40"))   # 40 Мп на вході → 160 Мп (~480 MB) на виході

# Ліміт Pillow вимкнено: розмір перевіряється вручну ДО декодування пікселів (захист від «бомб»)
Image.MAX_IMAGE_PIXELS = None

STATE: dict = {}
GPU_LOCK = asyncio.Lock()   # GPU одна — обробляти запити по черзі, а не паралельно


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Завантажити модель один раз при старті, а не на кожен запит
    device = pick_device()
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Чекпоінт не знайдено: {MODEL_PATH.resolve()} (задати MODEL_PATH)")
    model, ckpt = load_model(MODEL_PATH, device)
    # Прогрів: перший запуск на MPS/CUDA повільний через компіляцію ядер
    tiled_upscale(model, np.zeros((64, 64, 3), np.uint8), device, tile=TILE)
    STATE.update(model=model, device=device, ckpt=ckpt,
                 params=sum(p.numel() for p in model.parameters()))
    print(f"✅ Model {MODEL_PATH} (epoch {ckpt.get('epoch')}, val PSNR {ckpt.get('val_psnr', 0):.3f}) on {device}")
    yield
    STATE.clear()


app = FastAPI(title="Photo Upscaler ×2", lifespan=lifespan)


@app.get("/api/health")
def health():
    ckpt = STATE["ckpt"]
    return {
        "status": "ok",
        "device": str(STATE["device"]),
        "checkpoint": str(MODEL_PATH),
        "cfg": ckpt["cfg"],
        "epoch": ckpt.get("epoch"),
        "val_psnr": round(float(ckpt.get("val_psnr", 0)), 3),
        "params": STATE["params"],
        "scale": STATE["model"].scale,
        "tile": TILE,
        "max_input_mp": MAX_INPUT_MP,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


async def _read_limited(file: UploadFile) -> bytes:
    # Читати шматками і зупинитися, щойно перевищено ліміт — не тягнути в пам'ять гігабайти
    limit = MAX_UPLOAD_MB * 2**20
    chunks, size = [], 0
    while chunk := await file.read(1 << 20):
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, f"Файл більший за {MAX_UPLOAD_MB} MB")
        chunks.append(chunk)
    if size == 0:
        raise HTTPException(400, "Порожній файл")
    return b"".join(chunks)


def _decode(data: bytes) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(data))   # читає лише заголовок, пікселі ще не декодовані
    except UnidentifiedImageError:
        raise HTTPException(400, "Файл не є зображенням")
    w, h = img.size
    if w * h / 1e6 > MAX_INPUT_MP:
        raise HTTPException(413, f"Фото {w}×{h} ({w * h / 1e6:.1f} Мп) більше за ліміт {MAX_INPUT_MP} Мп")
    img = ImageOps.exif_transpose(img)       # фото з телефона: повернути згідно з EXIF
    return np.array(img.convert("RGB"))      # L / RGBA / P / CMYK → RGB


def _encode(arr: np.ndarray, fmt: str) -> tuple[bytes, str, str]:
    if fmt == "auto":
        # PNG без втрат для звичайних фото; на великих — JPEG, бо PNG пишеться дуже довго
        fmt = "png" if arr.shape[0] * arr.shape[1] <= 50e6 else "jpeg"
    buf = io.BytesIO()
    img = Image.fromarray(arr)
    if fmt == "png":
        img.save(buf, "PNG", compress_level=3)
    elif fmt == "webp":
        img.save(buf, "WEBP", quality=95)
    else:
        img.save(buf, "JPEG", quality=95, subsampling=0)
    ext = "jpg" if fmt == "jpeg" else fmt
    return buf.getvalue(), f"image/{fmt}", ext


@app.post("/api/upscale")
async def upscale(file: UploadFile = File(...),
                  fmt: str = Query("auto", pattern="^(auto|png|jpeg|webp)$")):
    data = await _read_limited(file)
    lr = await run_in_threadpool(_decode, data)
    h, w = lr.shape[:2]

    model, device = STATE["model"], STATE["device"]
    n_tiles = len(make_tiles(w, h, TILE, model.receptive_radius))

    # Важка робота — у потоці, щоб не блокувати event loop; GPU — по одному запиту
    async with GPU_LOCK:
        t0 = time.perf_counter()
        sr = await run_in_threadpool(tiled_upscale, model, lr, device, TILE)
        await run_in_threadpool(sync, device)
        infer_ms = (time.perf_counter() - t0) * 1000

    body, media_type, ext = await run_in_threadpool(_encode, sr, fmt)
    stem = Path(file.filename or "image").stem
    headers = {
        "X-Input-Size": f"{w}x{h}",
        "X-Output-Size": f"{sr.shape[1]}x{sr.shape[0]}",
        "X-Tiles": str(n_tiles),
        "X-Inference-Ms": f"{infer_ms:.0f}",
        # filename* — щоб працювали й кириличні імена файлів
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(f'{stem}_x2.{ext}')}",
    }
    return Response(content=body, media_type=media_type, headers=headers)


# Фронт: статичні файли з app/static, index.html на "/"
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
