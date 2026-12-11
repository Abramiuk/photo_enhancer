# Photo Upscaler ×2 — FastAPI + веб-інтерфейс

## Структура
```
photo enhancer/
├── photo_upscaler.ipynb
├── checkpoints/D16/best.pt   ← з ноутбука
├── app/
│   ├── main.py               ← FastAPI
│   ├── sr.py                 ← модель + тайловий інференс
│   └── static/index.html     ← фронт
└── requirements.txt
```

## Запуск
```bash
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```
Відкрити http://localhost:8000

## API
- `GET  /api/health` — модель, пристрій, ліміти
- `POST /api/upscale?fmt=auto|png|jpeg|webp` — multipart поле `file`; відповідь — зображення ×2.
  Заголовки: `X-Input-Size`, `X-Output-Size`, `X-Tiles`, `X-Inference-Ms`.
- Swagger: http://localhost:8000/docs

```bash
curl -F "file=@photo.jpg" "localhost:8000/api/upscale" -o photo_x2.png
```

## Налаштування (змінні середовища)
| Змінна | За замовчуванням | |
|---|---|---|
| `MODEL_PATH` | `checkpoints/D16/best.pt` | інший чекпоінт, напр. `checkpoints/D8/best.pt` |
| `TILE` | `512` | розмір тайла (менше → менше пам'яті) |
| `MAX_INPUT_MP` | `40` | ліміт мегапікселів на вході |
| `MAX_UPLOAD_MB` | `50` | ліміт розміру файлу |
