
---
title: WaferAI Backend
emoji: "\U0001F4CB"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# WaferAI Backend (FastAPI + PyTorch + Grad-CAM + SQLite)

## Architecture

- `app/main.py` — FastAPI application, lifespan checkpoint loader, CORS, static `/outputs` mount.
- `app/api/routes/predict.py` — `POST /api/v1/predict` and `POST /api/v1/batch-predict`.
- `app/api/routes/model.py` — `GET /api/v1/health`, `GET /api/v1/model/info`, `GET /api/v1/model/metrics`.
- `app/api/routes/history.py` — `GET /api/v1/history`, `DELETE /api/v1/history/{id}`, `DELETE /api/v1/history`.
- `app/models/classifier.py` — `ResNet50`, `EfficientNet-B0`, and `MobileNetV3-Large` transfer-learning backbones with `torch.inference_mode()`.
- `app/models/gradcam.py` — Forward/backward hook Grad-CAM explainability overlay generator.
- `app/database/` — SQLite persistence via SQLAlchemy (`artifacts/waferai.db`).
- `training/` — Dataset inspection (`dataset.py`), transfer learning (`train.py`), and evaluation/plots (`evaluate.py`).

## Running the Backend Server

```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

## Inspecting Dataset & Training a Real Checkpoint

1. Organize your wafer dataset either as `<data_dir>/<ClassName>/*.png` or `<data_dir>/train/<ClassName>/*.png` + `<data_dir>/test/<ClassName>/*.png` for the 9 classes (`Center`, `Donut`, `Edge-Ring`, `Edge-Loc`, `Loc`, `Scratch`, `Random`, `Near-Full`, `Normal`).
2. Inspect dataset dimensions, formats, corrupted files, and class balance:
   ```bash
   python training/dataset.py --data-dir /path/to/wafer_dataset
   ```
3. Train and evaluate (`mobilenet_v3_large` recommended for CPU, `resnet50` or `efficientnet_b0` for GPU):
   ```bash
   python training/train.py --data-dir /path/to/wafer_dataset --arch mobilenet_v3_large --epochs 20 --batch-size 32
   ```
4. Artifacts generated in `backend/artifacts/`:
   - `best_model.pt`
   - `evaluation_metrics.json`
   - `training_history.json`
   - `training_accuracy_curve.png`, `training_loss_curve.png`, `confusion_matrix.png`
