# WaferAI — Comprehensive Project Knowledge & Technical Audit Report

**Audit Date:** 2026-12-09  
**Workspace Root:** `c:\Users\Hp\OneDrive\文档\semiconducterproject`  
**Audit Scope:** Full read-only inspection of source code, configuration files, build metadata, SQLite schema, PyTorch checkpoint (`best_wafer_model.pth`), training notebook (`__notebook_source__.ipynb`), and automated test suite.  
**Verification Policy:** No project files were modified, no models were retrained, and no metrics or dataset counts were invented. Items absent from the workspace (such as raw datasets, training logs, and held-out test metrics) are explicitly marked **NOT VERIFIED**.

---

## 1. Project Overview

### 1.1 Problem Statement
In semiconductor wafer fabrication, post-probe electrical bin maps and inline optical/surface captures exhibit characteristic spatial defect patterns (such as center clusters, edge rings, scratches, or donut formations) that trace back to specific equipment excursions (CMP abrasion, etch non-uniformity, edge-bead drift, or robotic handler contact). Furthermore, novel or previously unseen surface anomalies may occur that do not fall cleanly into a fixed catalog of known defect classes. Manual wafer review by yield engineers does not scale across high-volume lots, and pure supervised classifiers fail silently on out-of-distribution defects.

### 1.2 Primary Objective
**WaferAI** aims to provide an end-to-end, light-mode enterprise web platform backed by a multi-model PyTorch/FastAPI inference engine that:
1. Classifies wafer-map images into 9 WM-811K spatial categories using a trained 1-channel ResNet18 model (`best_wafer_model.pth`).
2. Generates Grad-CAM spatial attention overlays to explain classifier decisions.
3. Supports an optional, independent **PatchCore** unsupervised anomaly detection and contour-based localization pipeline (implemented in code, currently **untrained** due to missing normal-wafer memory bank artifacts).
4. Persists inspection history and visual outputs in SQLite for analytics, filtering, reopening, and CSV export.

### 1.3 Complete Current End-to-End Workflow
1. **Startup & Health Handshake:**
   - The FastAPI backend (`backend/main.py` -> `backend/app/main.py`) runs `ensure_schema_migrated(engine)` against `backend/artifacts/waferai.db`, loads `backend/models/best_wafer_model.pth` once into `classifier_manager`, and attempts to load `backend/artifacts/patchcore_memory_bank.pt` into `anomaly_manager` (gracefully marking PatchCore `untrained` when absent).
   - On mount, `src/App.tsx` calls `refreshBackendStatus()` -> `GET /api/v1/health` and syncs persisted inspection records via `GET /api/v1/history?limit=200`.
2. **Image Upload & Pipeline Dispatch:**
   - On `Wafer Inspection` (`src/pages/WaferInspectionPage.tsx`), the user drags/drops a `.png`/`.jpg`/`.jpeg` file (<= 20 MB), selects `Complete AI`, `Classifier`, or `PatchCore`, fills wafer/lot/fab metadata, and clicks **Start Inspection**.
   - Alternatively, **Anomaly Detection** (`src/pages/AnomalyDetectionPage.tsx`) dispatches directly to `POST /api/v1/anomaly/predict`, and **Batch Predict** dispatches multiple files to `POST /api/v1/batch-predict`.
3. **Backend Validation, Inference & Persistence:**
   - `validate_and_read_image` validates extension, MIME type, size, and `Image.verify()`.
   - `run_wafer_inference` / `run_complete_inspection` preprocesses the image (`1×64×64` grayscale aspect-preserving nearest-neighbor resize + center padding for ResNet18), computes softmax probabilities under `torch.inference_mode()`, runs `GradCAMGenerator` (`target_layer = model.layer4[-1]`) under `torch.enable_grad()`, writes PNG outputs to `backend/outputs/`, commits a row to SQLite `inspections`, and returns structured JSON.
4. **Visualization & Downstream Views:**
   - `WaferImageAnalyzer` renders interactive Original, Grad-CAM, Anomaly Heatmap, Anomaly Overlay, and Side-by-Side views with zoom, pan, opacity sliders, fullscreen toggle, and composite PNG export.
   - `OverviewPage`, `DefectAnalyticsPage`, and `InspectionHistoryPage` aggregate the synced inspection records from Zustand state.

### 1.4 Intended Users
- Semiconductor **Yield / Metrology Engineers** diagnosing lot-level wafer spatial signatures.
- **Fab Process / Equipment Engineers** correlating defect morphology (e.g., `Edge-Ring`, `Scratch`, `Center`) to chamber tools.
- **ML / AI Engineers** evaluating supervised classification checkpoints and training/calibrating PatchCore anomaly memory banks.

### 1.5 Technical Value
- **Genuine Checkpoint Integration:** Reproduces the exact `1×64×64` ResNet18 WM-811K architecture, `cv2.INTER_NEAREST` aspect-preserving padding, and exact 9-class ordering (`Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-Full`, `Random`, `Scratch`, `None`) from the Kaggle notebook without modifying weights.
- **Clean Multi-Model Separation:** Decouples supervised classification (`1×64×64` grayscale) from PatchCore (`3×224×224` RGB) and combines them via explicit threshold logic (`resolve_unified_verdict`) rather than heuristic low-confidence overrides.
- **Truthful Telemetry:** UI pages (`/performance`, `/anomaly`) render explicit empty/untrained states when `evaluation_metrics.json` or `patchcore_memory_bank.pt` are absent instead of fabricating accuracy scores.

### 1.6 Current Capabilities & Limitations
- **Verified Working Capabilities:**
  - Single-image classification (`POST /predict`, `POST /api/v1/predict`) and batch classification (`POST /api/v1/batch-predict`) using `best_wafer_model.pth`.
  - Grad-CAM attention heatmap + overlay generation and interactive canvas viewer.
  - SQLite persistence with automatic legacy column migration (`ensure_schema_migrated`) and CRUD deletion.
  - Full TypeScript + Vite production build (`tsc -b && vite build`) and 4-test backend `unittest` pipeline.
- **Current Limitations:**
  - **No training/evaluation datasets or ground-truth evaluation metrics** (`evaluation_metrics.json`, `training_history.json`, `LSWMD.pkl`) exist in the workspace; therefore, actual classifier test accuracy/F1/confusion matrix are **NOT VERIFIED**.
  - **PatchCore is untrained in runtime** (`patchcore_memory_bank.pt` missing); `/api/v1/anomaly/predict` returns HTTP `503` in live execution, and `Complete AI` runs only Classification + Grad-CAM (no PatchCore anomaly detection).
  - **Two frontend sections remain static demo data:** `DefectClassificationPage` (`DEFECT_CATALOG` counts/F1) and `QualityReportsPage` (`DEMO_DAILY_TREND` / `DEMO_MONTHLY_TREND`).
  - **No authentication, multi-user RBAC, structured logging, Docker/deployment manifests, or async/queue worker isolation.**

---

## 2. Complete Technology Stack

| Layer | Technology / Library | Verified Version | Evidence Source |
|---|---|---|---|
| **Frontend Language** | TypeScript | `~5.6.2` | `package.json` |
| **Frontend UI Framework** | React / React DOM | `^18.3.1` (`18.3.x`) | `package.json` |
| **Build Tool & Dev Server** | Vite + `@vitejs/plugin-react` | `^6.0.5` (`v6.4.6` observed) / `^4.3.4` | `package.json`, `vite build` output |
| **Styling** | Tailwind CSS + PostCSS + Autoprefixer + `clsx` + `tailwind-merge` | `^3.4.17` / `^8.4.49` / `^10.4.20` / `^2.1.1` / `^2.5.5` | `package.json`, `tailwind.config.js` |
| **UI Animation & Icons** | Framer Motion, Lucide React | `^11.15.0`, `^0.468.0` | `package.json` |
| **Routing & State** | React Router DOM, Zustand (with `persist`) | `^6.28.0`, `^5.0.2` | `package.json`, `src/store/useWaferStore.ts` |
| **Charts & File Upload** | Recharts, React Dropzone | `^2.15.0`, `^14.3.5` | `package.json` |
| **UI Component Primitives** | Custom Tailwind components (`Badge`, `Button`, `Card`, `ConfirmDialog`, `DemoBanner`, `ToastContainer`, `WaferSvgPreview`) — *Note: `shadcn/ui` CLI/Radix packages are NOT installed* | Custom | `src/components/ui/*`, `package.json` |
| **Backend Language** | Python | `3.12.6` (64-bit Windows) | `python -c "import sys..."` |
| **Backend API Framework** | FastAPI + Uvicorn + `python-multipart` | FastAPI `0.111.0`, Uvicorn `0.30.0` | `backend/requirements.txt`, runtime check |
| **Data Validation** | Pydantic v2 (`ConfigDict`) | `2.9.2` | runtime check, `backend/app/schemas/prediction.py` |
| **Deep Learning** | PyTorch + TorchVision | `2.15.0+cpu`, `0.29.2+cpu` (CUDA unavailable on host) | runtime check |
| **Computer Vision & Imaging** | OpenCV (`opencv-python`), Pillow (`PIL`), NumPy, Matplotlib | `cv2 4.11.0`, `PIL 12.1.0`, `numpy 1.26.4`, `matplotlib 3.8.4` | runtime check |
| **Classical ML Metrics & Splits** | Scikit-learn (`accuracy_score`, `roc_auc_score`, `train_test_split`, etc.) | `1.5.0` | runtime check, `backend/training/*` |
| **Database & ORM** | SQLite + SQLAlchemy | SQLite `3.45.3`, SQLAlchemy `2.0.30` | runtime check, `backend/app/database/*` |
| **Model Serialization** | PyTorch `.pth` (`OrderedDict` `state_dict`) / `.pt` | PyTorch binary checkpoints | `backend/models/best_wafer_model.pth` |
| **HTTP Client (Tests)** | `httpx` (`ASGITransport`) | `0.28.1` (used in `backend/tests/`) | `backend/tests/test_backend_pipeline.py` |
| **Authentication / Authorization** | **None implemented** (UI profile stored in browser `localStorage` only) | N/A | `src/layouts/AppShell.tsx`, `src/store/useWaferStore.ts` |
| **External APIs / Cloud Services** | **None** (Google Fonts stylesheet link in `index.html` only) | N/A | `index.html`, backend routes |
| **Hosting / Containerization** | **None implemented** (Local `uvicorn` + `vite` dev/build only; no Docker/CI/Nginx) | N/A | Workspace root directory |

---

## 3. Complete Project Architecture

### 3.1 Folder Purpose Breakdown
- **Workspace Root (`.`)**: Frontend Vite/React/TypeScript application config (`package.json`, `vite.config.ts`, `tailwind.config.js`, `postcss.config.js`, `tsconfig*.json`, `index.html`, built `dist/`).
- **`src/`**: React 18 SPA frontend:
  - `src/pages/`: 9 routed views (`OverviewPage`, `WaferInspectionPage`, `DefectClassificationPage`, `AnomalyDetectionPage`, `DefectAnalyticsPage`, `InspectionHistoryPage`, `ModelPerformancePage`, `QualityReportsPage`, `SettingsPage`).
  - `src/components/inspection/`: Dedicated `WaferImageAnalyzer.tsx` multi-layer viewport.
  - `src/components/ui/`: Reusable Tailwind UI primitives (`Badge`, `Button`, `Card`, `ConfirmDialog`, `DemoBanner`, `ToastContainer`, `WaferSvgPreview`).
  - `src/layouts/`: `AppShell.tsx` (collapsible sidebar, mobile drawer, top bar search, notifications, operator menu, route outlet).
  - `src/services/`: `api.ts` (typed Fetch API client + response mappers + error classes).
  - `src/store/`: `useWaferStore.ts` (Zustand store + `localStorage` key `waferai-storage-v3` for settings/sidebar only; history fetched from backend).
  - `src/data/`: `waferCatalog.ts` (canonical 9-class catalog, root causes, and static demo chart arrays).
  - `src/types/`: `wafer.ts` (complete TypeScript interfaces matching FastAPI schemas).
  - `src/utils/`: `cn.ts`, `formatters.ts` (bytes, dates, CSV export), `waferMapGenerator.ts` (synthetic canvas demo utilities).
- **`backend/`**: FastAPI + PyTorch inference server:
  - Top-level wrappers: `backend/main.py`, `backend/model.py`, `backend/predict.py`, `backend/requirements.txt`, `backend/README.md`.
  - `backend/app/core/`: `config.py` (paths, constants, `CLASS_NAMES`, severity map, thresholds, CORS).
  - `backend/app/api/routes/`: `predict.py`, `anomaly.py`, `history.py`, `model.py`.
  - `backend/app/models/`: `classifier.py`, `gradcam.py`, `anomaly.py`.
  - `backend/app/services/`: `preprocessing.py`, `inference.py`, `image_processing.py`, `localization.py`.
  - `backend/app/database/`: `connection.py`, `models.py`.
  - `backend/app/schemas/`: `prediction.py`.
  - `backend/app/utils/`: `file_validation.py`.
  - `backend/training/`: `dataset.py`, `train.py`, `evaluate.py`, `train_anomaly.py`, `evaluate_anomaly.py`.
  - `backend/models/`: `best_wafer_model.pth` (`44,779,851` bytes).
  - `backend/artifacts/`: `waferai.db` (`28,672` bytes, 3 test rows currently). Optional expected evaluation/anomaly artifacts (`evaluation_metrics.json`, `training_history.json`, `patchcore_memory_bank.pt`, `anomaly_metrics.json`, `anomaly_training_info.json`) are **absent**.
  - `backend/outputs/`: Runtime-saved PNG artifacts (`*_original.png`, `*_heatmap.png`, `*_gradcam.png`; 9 files currently from test runs).
  - `backend/tests/`: `test_backend_pipeline.py` (4 `unittest` integration tests).

### 3.2 Complete Backend API Endpoints
All routes verified in `backend/app/main.py` and `backend/app/api/routes/*.py`:

| Method | Path | Handler Module | Purpose |
|---|---|---|---|
| `GET` | `/` | `backend/app/main.py` | Service banner + classifier loaded flag & architecture |
| `POST` | `/predict` | `backend/app/main.py` | Top-level single-image classification + Grad-CAM + SQLite save; returns `{success, predicted_class, confidence, class_probabilities, ...}` |
| `POST` | `/api/v1/predict` | `routes/predict.py` | Versioned single-image classification (`PredictionResponse`) |
| `POST` | `/api/v1/batch-predict` | `routes/predict.py` | Multi-file sequential batch classification (`files[]`, max 50 files) |
| `POST` | `/api/v1/anomaly/predict` | `routes/anomaly.py` | Standalone PatchCore anomaly scoring + contour localization (`503` if memory bank missing) |
| `POST` | `/api/v1/inspection/complete` | `routes/anomaly.py` | Combined pipeline (Model A Classification + Model C Grad-CAM + Model B PatchCore if loaded) |
| `GET` | `/api/v1/anomaly/model-info` | `routes/anomaly.py` | PatchCore load state, memory bank size, calibrated threshold, artifact flags |
| `GET` | `/api/v1/anomaly/metrics` | `routes/anomaly.py` | PatchCore AUROC/AP/PRO metrics from `artifacts/anomaly_metrics.json` |
| `GET` | `/api/v1/health` | `routes/model.py` | Backend, SQLite `SELECT 1`, classifier & PatchCore availability, device |
| `GET` | `/api/v1/model/info` | `routes/model.py` | Classifier architecture, version, 9 `class_names`, `[1, 64, 64]` dims, checkpoint path |
| `GET` | `/api/v1/model/metrics` | `routes/model.py` | Reads `artifacts/evaluation_metrics.json` or returns `trained: false` |
| `GET` | `/api/v1/monitoring/summary` | `routes/model.py` | Live counts, avg latency, anomaly rate, prediction & unified status distributions from SQLite |
| `GET` | `/api/v1/history` | `routes/history.py` | Paginated/filtered SQLite inspection history (`limit` 1..500, `offset`, `predicted_class`, `wafer_id`) |
| `DELETE` | `/api/v1/history/{inspection_id}` | `routes/history.py` | Deletes SQLite row and associated `backend/outputs/*.png` files |
| `DELETE` | `/api/v1/history` | `routes/history.py` | Clears all SQLite rows and removes output PNGs |
| `GET` | `/outputs/{filename}` | `StaticFiles` mount | Serves saved original, Grad-CAM, and anomaly PNG visualizations |

### 3.3 System Architecture & Dataflow Diagram

```mermaid
flowchart TB
    subgraph FE["Frontend — React 18 + Vite (http://localhost:5173)"]
        App["AppShell + Router (9 Pages)"]
        Store["Zustand Store (useWaferStore)\nlocalStorage: settings & sidebar"]
        Upload["WaferInspectionPage / AnomalyDetectionPage"]
        Viewer["WaferImageAnalyzer\n(Zoom, Pan, Opacity, Compare, Export)"]
        ApiClient["src/services/api.ts (Fetch API)"]
        App --> Store
        App --> Upload
        Upload --> Viewer
        Upload --> ApiClient
        Store --> ApiClient
    end

    subgraph BE["Backend — FastAPI + Uvicorn (http://127.0.0.1:8000)"]
        Entry["app/main.py (CORS, Lifespan, /predict, /outputs StaticFiles)"]
        Routes["API Routes (/api/v1/*)\npredict | anomaly | history | model"]
        Val["utils/file_validation.py\n(Ext, MIME, 20MB, PIL.verify)"]
        Pre["services/preprocessing.py\n1ch 64x64 NN-Pad | 3ch 224x224 ImageNet"]
        Inf["services/inference.py\nVerdict Aggregation + Orchestration"]

        subgraph ML["PyTorch Inference Engines"]
            Cls["Model A: WaferClassifierManager\nResNet18 (1ch, 64x64, 9 classes)\nbest_wafer_model.pth [LOADED]"]
            XAI["Model C: GradCAMGenerator\nHook on layer4[-1] (2x2 -> cubic upsample)"]
            Anom["Model B: PatchCoreAnomalyManager\nlayer2+layer3 Coreset [UNTRAINED]"]
            Loc["services/localization.py\nOpenCV Morphology + Contours"]
        end

        DB[("SQLite DB\nbackend/artifacts/waferai.db\nTable: inspections (34 cols)")]
        FS["Disk Storage\nbackend/outputs/*.png"]

        Entry --> Routes
        Routes --> Val --> Inf
        Inf --> Pre
        Pre --> Cls --> XAI --> FS
        Pre -. "if loaded" .-> Anom --> Loc --> FS
        Inf --> DB
        Routes --> DB
    end

    ApiClient -- "HTTP/JSON + multipart/form-data" --> Entry
    Viewer -- "GET /outputs/*.png" --> Entry
```

### 3.4 Component Communication Flow
1. **Frontend <-> Backend:** Stateless `fetch` calls to `settings.apiBaseUrl` (default `http://127.0.0.1:8000`). Inspection images are uploaded via `multipart/form-data`. Response payloads return relative image URLs (`/outputs/...`), which `resolveBackendAssetUrl` resolves against `apiBaseUrl`.
2. **Backend <-> ML Models:** Singletons `classifier_manager` and `anomaly_manager` are instantiated at module import and loaded once in FastAPI `@asynccontextmanager lifespan`. FastAPI endpoints run synchronously for `run_wafer_inference` inside async/sync handlers (note: `predict_wafer` and `batch_predict_wafers` are `async def` calling CPU-bound PyTorch synchronously).
3. **Backend <-> SQLite:** Request-scoped SQLAlchemy `Session` injected via `Depends(get_db)`. Legacy SQLite tables are migrated automatically at startup via `ensure_schema_migrated(engine)`.

---

## 4. Existing AI/ML Models

### 4.1 Model Classification by Implementation Status

#### Category 1: Fully Implemented (Integrated & Actively Serving)
- **Model A — WM-811K Supervised Wafer Classifier (`resnet18_wm811k_1ch`)**
  - **Architecture:** `torchvision.models.resnet18` modified to accept 1 grayscale input channel (`conv1 = Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)`) and a regularized 9-class head (`fc = Sequential(Dropout(0.35), Linear(512, 9))`).
  - **Exact Parameter Inspection (verified on `backend/models/best_wafer_model.pth`):**
    - Format: `collections.OrderedDict` (`state_dict` only, `122` keys, `11,174,857` total parameters, `44,779,851` bytes).
    - `conv1.weight`: shape `(64, 1, 7, 7)`.
    - `fc.1.weight`: shape `(9, 512)`, `fc.1.bias`: shape `(9,)`.
  - **Purpose:** Classifies wafer-map spatial defect signatures into 9 WM-811K categories.
  - **Dataset Used (per attached notebook `C:\Users\Hp\Downloads\__notebook_source__.ipynb`):** Kaggle WM-811K (`LSWMD.pkl`). Actual dataset file is **NOT PRESENT** in the workspace; therefore exact dataset row counts and class counts are **NOT VERIFIED**.
  - **Number & Exact Ordering of Classes (0–8):**
    `['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Near-Full', 'Random', 'Scratch', 'None']`
  - **Preprocessing Pipeline (Notebook vs Backend):**
    - *Notebook:* Extracts 2D `waferMap` `{0, 1, 2}` `uint8`, computes `scale = 64 / max(h, w)`, resizes via `cv2.INTER_NEAREST`, center zero-pads onto `64×64` canvas, divides by `2.0` (`[0.0, 0.5, 1.0]` `float32`), unsqueezes channel -> `(1, 64, 64)`.
    - *Backend (`backend/app/services/preprocessing.py`):* Decodes uploaded PNG/JPG via Pillow `.convert("L")`, resizes with `cv2.INTER_NEAREST`, center zero-pads onto `64×64` `float32` canvas; if `max_val <= 2.0` divides by `2.0`, else divides by `255.0`.
  - **Training Methodology (verified from `__notebook_source__.ipynb`, outside workspace):**
    - ImageNet `ResNet18_Weights.DEFAULT` initialization (with RGB `conv1` weights averaged across RGB channels into 1 grayscale channel).
    - Split: Official `trainTestLabel` if present else `GroupShuffleSplit` (`test_size=0.15` by `lotName`, `SEED=42`) + validation `GroupShuffleSplit` (`test_size=0.15` by `lotName`).
    - Augmentation: `fliplr` (p=0.5), `flipud` (p=0.5), `rot90` k in {1,2,3} (p=0.5).
    - Imbalance handling: `WeightedRandomSampler` (`1 / class_counts`).
    - **Loss Function:** `nn.CrossEntropyLoss(label_smoothing=0.05)`
    - **Optimizer:** `AdamW(lr=0.0003, weight_decay=1e-4)`
    - **Scheduler:** `CosineAnnealingLR(T_max=30)`
    - **Epochs / Batch Size / Early Stopping:** `EPOCHS = 30`, `BATCH_SIZE = 128`, `PATIENCE = 7` monitoring validation Macro-F1.
  - **Evaluation Metrics & Training Results:** **NOT VERIFIED** — neither `evaluation_metrics.json`, `training_history.json`, nor `WaferAI_Trained_Model.zip` was included in the workspace or Downloads alongside the checkpoint.
  - **Checkpoint Location:** `backend/models/best_wafer_model.pth`.
  - **Inference & API Status:** Loaded once at startup (`classifier_manager.load_checkpoint()` with `strict=True`), `model.eval()`, runs under `torch.inference_mode()`. Live verified `200 OK` on `/predict` and `/api/v1/predict`.

- **Model C — Grad-CAM Explainability (`GradCAMGenerator`)**
  - **Architecture:** Hook-based Class Activation Mapping attached to `model.layer4[-1]` (`backend/app/models/gradcam.py`).
  - **Implementation Notes:** Temporarily runs a separate forward + backward pass (`torch.enable_grad()`) targeting `logits[0, top_idx]`, channel-averages gradients, ReLU-gates activations, resizes via `cv2.INTER_CUBIC` to original upload resolution, applies `cv2.COLORMAP_JET`, and saves both blended RGB (`_gradcam.png`) and RGBA (`_heatmap.png`).
  - **Limitation Verified:** Because `resnet18_wm811k_1ch` takes `64×64` inputs and downsamples by 32× through `layer4`, the raw CAM spatial grid before cubic interpolation is only **`2×2`**, yielding very coarse localization.

#### Category 2: Trained Models Not Integrated
- **None.** The only trained weight file (`best_wafer_model.pth`) is fully integrated.

#### Category 3: Integrated Models Not Properly Validated / Training Script Mismatches
- **Alternate Classifier Backbones in Code (`resnet50`, `efficientnet_b0`, `mobilenet_v3_large`)**:
  - Defined in `backend/app/models/classifier.py` and `backend/training/train.py`.
  - Not trained (no `backend/artifacts/best_model.pt`), and **`train.py` currently has configuration drift** relative to `resnet18_wm811k_1ch`: `train.py` imports `INPUT_IMAGE_SIZE = 64` from `config.py` and feeds 3-channel ImageNet-normalized RGB tensors via `WaferImageDataset`, which makes `resnet18_wm811k_1ch` fail (expects 1 channel) while training ImageNet RGB models (`mobilenet_v3_large`, `resnet50`, `efficientnet_b0`) at an unusually small `64×64` resolution.
- **Model B — PatchCore Unsupervised Anomaly Detector (`PatchCoreAnomalyManager`)**:
  - Implemented in backend & frontend, unit-tested on synthetic PNGs, **not trained or validated on real wafer data** (detailed in Section 5).

#### Category 4: Planned / Referenced Only (Not Implemented)
- **Convolutional Autoencoder (Reconstruction-based Anomaly Detection)**:
  - Mentioned in `AnomalyDetectionPage` requirements and legacy docstring/comment in `src/utils/waferMapGenerator.ts` (`computeIllustrativeAnomalyMaps`), **not implemented** anywhere in `backend/` (`AnomalyDetectionPage.tsx` calls PatchCore exclusively; `computeIllustrativeAnomalyMaps` is unused dead code).
- **EfficientAD**: Mentioned in user prompts; **not implemented**.
- **Supervised Pixel Defect Segmentation Model (U-Net / Mask R-CNN / SegFormer)**: **Not implemented** (system explicitly discloses that Grad-CAM and PatchCore contours are not verified pixel segmentation).

---

## 5. PatchCore Anomaly Detection Audit

> **Status Summary:** PatchCore IS **architecturally implemented in code** across backend and frontend, **verified in unit tests (`test_03`, `test_04`) on synthetic PNGs**, and wired to live API endpoints. However, **NO trained PatchCore memory bank exists (`backend/artifacts/patchcore_memory_bank.pt` is missing)**, **no normal-wafer dataset exists in the workspace**, and there is a **critical evaluation bug in `evaluate_anomaly.py`** plus a **domain gap** between WM-811K die maps and surface wafer defect photography.

### 5.1 Implemented PatchCore Components (Verified in Source Code)
- **Feature Extractor & Architecture (`backend/app/models/anomaly.py` — `PatchCoreFeatureExtractor`):**
  - Supported frozen backbones: `"resnet18"` (default), `"resnet50"`, `"wide_resnet50_2"` (with optional `ImageNet` weights `DEFAULT` during training).
  - Input expectation: `(B, 3, 224, 224)` RGB normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
  - Forward hooks capture intermediate feature maps from **`[net.layer2, net.layer3]`**.
  - Local neighborhood aggregation: `avg_pool2d(kernel_size=3, stride=1, padding=1)` applied to both `layer2` and `layer3`; `layer3` bilinearly upsampled to match `layer2` spatial grid (`28×28` for `224×224` input); concatenated along channels (`128 + 256 = 384` dims for ResNet18) and L2-normalized (`F.normalize(p=2, dim=1)`), producing `784` patch vectors per image (`(B, 784, D)`).
- **Training Pipeline & Coreset Subsampling (`backend/training/train_anomaly.py`):**
  - `collect_normal_wafer_images` searches `<data_dir>/train/Normal`, `<data_dir>/train/none`, `<data_dir>/Normal`, `<data_dir>/normal`, `<data_dir>/none`, or flat `<data_dir>`, verifying ≥ 5 valid normal images and splitting 80/20 (`random_state=42`) into train/val normal wafers.
  - `greedy_coreset_subsample` implements greedy k-center farthest-point sampling (with an initial random candidate cap of `max_samples * 8` when `n > max_samples * 8`; default `max_bank_size = 2048`).
  - Validation calibration: computes nearest-neighbor Euclidean (`torch.cdist(..., p=2)`) top-2% patch mean distance across held-out normal validation wafers, extracting `normal_mean`, `normal_std`, `normal_p95`, `normal_p99`, and `calibrated_threshold = max(normal_p99, normal_mean + 3 * normal_std)`.
  - Saves `backend/artifacts/patchcore_memory_bank.pt` (memory bank + `backbone_state_dict` + calibration stats) and `backend/artifacts/anomaly_training_info.json`.
- **Inference, Scoring & Map Generation (`PatchCoreAnomalyManager.predict` & `services/localization.py`):**
  - Computes `torch.cdist(patch_vecs, self.memory_bank, p=2)` -> per-patch minimum distance -> reshapes to `(28, 28)`.
  - Image-level raw score = mean of top 2% highest patch distances.
  - Score calibration maps raw distance to `[0, 1]` using `[baseline, scale]` derived from `normal_mean`, `normal_std`, `raw_threshold`.
  - Pixel anomaly map: `cv2.INTER_CUBIC` resize to `(original_width, original_height)` + `cv2.GaussianBlur(sigmaX=4.0, sigmaY=4.0)` + same calibration clip to `[0, 1]`.
  - Status thresholds (`default = 0.50`): `>= min(0.95, thr + 0.25)` -> `"Critical Anomaly"`; `>= thr` -> `"Anomaly Detected"`; else `"Normal"`.
  - `localize_suspicious_regions` applies `COLORMAP_INFERNO`, thresholds `pixel_anomaly_map >= max(0.45, thr)`, runs `5×5` elliptical morphological OPEN + CLOSE, extracts external contours (`cv2.findContours`), filters by `area >= max(16 px, 0.25% image area)`, keeps top 12 by score, draws bounding boxes/labels onto `_anomaly_overlay.png`, and saves RGBA `_anomaly_heatmap.png`.
- **API & Frontend Integration:**
  - Endpoints `/api/v1/anomaly/predict`, `/api/v1/inspection/complete`, `/api/v1/anomaly/model-info`, `/api/v1/anomaly/metrics` all exist.
  - Frontend `AnomalyDetectionPage.tsx` and `WaferInspectionPage.tsx` (`Complete AI` / `PatchCore` tabs) + `WaferImageAnalyzer.tsx` are fully wired to them.

### 5.2 What Is Missing or Broken for Real Semiconductor PatchCore Integration
1. **No Trained Checkpoint (`patchcore_memory_bank.pt` is absent):** In live runtime, `anomaly_model_loaded` is `False` (`untrained`). Calling `/api/v1/anomaly/predict` fails with HTTP `503`.
2. **No Normal Semiconductor Surface Dataset:** ImageNet backbones trained with RGB `(224×224)` are designed for visual texture/surface anomalies (e.g., optical/SEM bare-wafer or patterned die photographs). No normal surface wafer dataset (nor even normal WM-811K PNGs) exists in the workspace.
3. **Confirmed Bug in `backend/training/evaluate_anomaly.py` (Line 127):**
   - Line 126 calls `canonical = normalize_label(cls_dir.name)`. In `backend/training/dataset.py`, `LABEL_ALIASES["normal"] = "None"` and `LABEL_ALIASES["none"] = "None"`.
   - Yet line 127 checks `is_anomaly = 0 if canonical == "Normal" else 1`! Because `canonical` is `"None"` (never `"Normal"`), **all normal test images are labeled as anomalous (`1`)**, making `image_auroc` and `image_average_precision` return `None` (`len(set(y_true)) == 1`)!
4. **Hardcoded Wafer Background Masking Missing:** PatchCore currently scores all `28×28` patches equally—including corners/dark stage background outside the circular silicon wafer—causing wafer boundary alignment shifts or background stage framing changes to inflate false-positive anomaly scores.
5. **Single-Backbone Serialization Redundancy & Memory Growth:** `train_anomaly.py` saves full `backbone_state_dict` inside `.pt`, and `train_anomaly.py` runs `greedy_coreset_subsample` without batched `cdist` when `max_bank_size * 8` patches are extracted, plus requires internet access at training time to download ImageNet weights (`pretrained=True`) if not cached.

---

## 6. Dataset Analysis

### 6.1 Workspace Dataset Inventory
**No raw dataset files exist anywhere in `c:\Users\Hp\OneDrive\文档\semiconducterproject`.**  
Only the external Kaggle training notebook `C:\Users\Hp\Downloads\__notebook_source__.ipynb` documents the dataset used to train `best_wafer_model.pth`.

### 6.2 Documented Dataset Attributes

| Attribute | ResNet18 Training Source (`__notebook_source__.ipynb`) | Backend Dataset Pipeline (`backend/training/dataset.py`) |
|---|---|---|
| **Dataset Name & Source** | WM-811K (`LSWMD.pkl` from `/kaggle/input/**`) | Expected folder-based image dataset (`<data_dir>/<Class>/*.png` or `train/val/test/<Class>/*`) |
| **Dataset Location in Workspace** | **ABSENT** | **ABSENT** |
| **Format & Encoding** | Pandas DataFrame column `waferMap` (2D NumPy arrays with discrete values `{0, 1, 2}`) | `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff` via Pillow RGB |
| **Dimensions** | Variable wafer die-grid sizes -> resized to `64×64` grayscale | Arbitrary -> inspected dynamically, resized to `INPUT_IMAGE_SIZE` (`64×64` currently) |
| **Total Samples / Normal vs Defective Count** | **NOT VERIFIED** (no `LSWMD.pkl` or saved notebook outputs in `.ipynb`) | **NOT VERIFIED** (synthetic temp images only in unit tests) |
| **Defect Categories (9)** | `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-Full`, `Random`, `Scratch`, `None` | Same 9 canonical classes (`LABEL_ALIASES` maps `"normal"` -> `"None"`) |
| **Ground-Truth Pixel Masks** | None (image/wafer-level labels only) | Optional `--masks-dir` supported only in `evaluate_anomaly.py` |
| **Train / Val / Test Split** | Official `trainTestLabel` if present; otherwise `GroupShuffleSplit` (`test_size=0.15`) grouped by `lotName`, then `0.15` validation split grouped by `lotName` | Pre-split folders or `70 / 15 / 15` stratified split (`train_test_split`, `random_state=42`) |
| **Preprocessing & Augmentation** | Aspect-preserving `cv2.INTER_NEAREST` -> `64×64` center pad `/ 2.0`; random H-flip, V-flip, 90° rotations | `get_train_transforms`: Resize, H-flip, V-flip, Rotation(±15°), ColorJitter(0.12), ImageNet normalize |

### 6.3 Dataset Suitability Assessment
- **A. Suitable for ResNet18 Classification?**  
  **Yes (WM-811K `LSWMD.pkl`)** for die-map spatial defect taxonomy (`64×64` discrete grids). However, `best_wafer_model.pth` was trained specifically on `/ 2.0`-normalized WM-811K ternary maps `{0, 1, 2}`, meaning arbitrary colorful optical wafer photos or RGB screenshots downloaded from the web are **out-of-distribution** relative to training preprocessing.
- **B. Suitable for PatchCore Unsupervised Anomaly Detection?**  
  **Poorly suited if using WM-811K alone; suitable only if paired with real semiconductor surface/die optical images.** WM-811K consists of low-resolution binary/ternary die pass-fail grids (varying aspect ratios, small discrete arrays), not high-resolution silicon surface textures where mid-level ImageNet patch embeddings (`224×224`) excel.
- **C. Suitable for Pixel-Level Defect Localization?**  
  **No.** Neither WM-811K nor any file in the project includes pixel-level ground-truth segmentation masks (`ground_truth_masks_available` cannot be verified without external test masks).

---

## 7. Backend Analysis

### 7.1 Module-by-Module Audit
- **`backend/app/core/config.py`**: Defines paths (`MODELS_DIR`, `ARTIFACTS_DIR`, `OUTPUTS_DIR`), `CHECKPOINT_PATH` (prefers `backend/models/best_wafer_model.pth`, falls back to `backend/artifacts/best_model.pt`), `CLASS_NAMES` (exact 9 WM-811K order), `CLASS_SEVERITY_MAP`, `INPUT_IMAGE_SIZE = 64`, `INPUT_IMAGE_CHANNELS = 1`, `MAX_FILE_SIZE_BYTES = 20 MB`, allowed extensions `{.png, .jpg, .jpeg}`, thresholds (`0.85` / `0.50`), and `CORS_ORIGINS` (ports `5173`, `4173`, `3000`).
- **`backend/main.py` / `backend/model.py` / `backend/predict.py`**: Clean compatibility wrappers exposing `app`, `load_wafer_model`, `WaferResNet18`, `WM811K_CLASSES`, and `predict_wafer_bytes`.
- **`backend/app/main.py`**: Initializes FastAPI (`2.0.0`), applies `CORSMiddleware`, mounts `/outputs`, registers 4 API routers under `/api/v1`, implements root `POST /predict` and `GET /`, and defines `lifespan` (runs SQLite migration + loads both model managers once at startup).
- **`backend/app/utils/file_validation.py`**: Enforces filename presence, suffix in `{.png, .jpg, .jpeg}` (`415`), MIME content-type check (`415`), non-empty bytes (`400`), `<= 20 MB` (`413`), and Pillow `img.verify()` integrity (`400`).
- **`backend/app/models/classifier.py`**:
  - Implements `build_wm811k_resnet18` and `build_wafer_model` (for `resnet18`, `resnet18_wm811k_1ch`, `resnet50`, `efficientnet_b0`, `mobilenet_v3_large`).
  - `WaferClassifierManager.load_checkpoint()` automatically detects `nn.Module`, wrapped dict (`model_state_dict`/`state_dict`), or raw `OrderedDict` (inspecting `conv1.weight.shape[1] == 1` & `fc.1.weight.shape[0]`) and loads weights strictly (`strict=True`).
- **`backend/app/services/preprocessing.py`**: Handles dual pipelines (`in_channels == 1` -> `preprocess_wm811k_array`; else RGB `224×224` ImageNet transform).
- **`backend/app/services/inference.py`**: Implements `compute_inspection_status`, `resolve_unified_verdict`, `run_wafer_inference`, `run_anomaly_inference`, and `run_complete_inspection`.
- **`backend/app/database/connection.py` & `models.py`**: SQLAlchemy engine (`check_same_thread=False`), 34-column `InspectionRecordORM`, and idempotent `ALTER TABLE` migration (`ensure_schema_migrated`).
- **Logging & Security Observations:**
  - **Logging:** Only `print()` statements in `training/*.py` and Uvicorn default console logs exist. There is **no Python `logging` module configuration, no structured request/inference audit log, and no exception stacktrace reporting**.
  - **Security:** `CORS_ORIGINS` allows `allow_methods=["*"]` and `allow_headers=["*"]` with `allow_credentials=True`; no API key/JWT auth; `torch.load(..., weights_only=False)` is used (safe only for trusted local checkpoints, risky if arbitrary `.pt` artifacts are ever accepted); `run_wafer_inference` / `batch_predict_wafers` run CPU PyTorch inside `async def` endpoints (`routes/predict.py`, `routes/anomaly.py`, `app/main.py`) which blocks the FastAPI asyncio event loop during heavy inference or batches.

---

## 8. Frontend Analysis

Every page and core capability inspected directly in `src/`:

| Feature / Page | Source File(s) | Classification | Detailed Evidence & Behavior |
|---|---|---|---|
| **App Shell, Sidebar, Mobile Nav, Breadcrumb, Search, Notifications** | `src/layouts/AppShell.tsx` | **Fully functional** (except Shift End button) | Collapsible desktop sidebar, animated Framer Motion mobile drawer, live search across pages/history/categories, notification dropdown from recent history, API badge. Profile `"End Operator Shift"` only fires an informational toast (no auth/logout). |
| **Overview Dashboard** | `src/pages/OverviewPage.tsx` | **Partially functional** | KPIs (`Total`, `Defective`, `Normal`, `Avg Confidence`), bar chart, donut chart, and table are computed live from SQLite `history` (synced up to 200 records). **Missing:** no time-series trend chart on Overview (exists on Analytics), and `<DemoBanner />` renders on Overview despite live SQLite telemetry. |
| **Wafer Inspection Workspace** | `src/pages/WaferInspectionPage.tsx` | **Fully functional** (Classification); **Partial** (Complete AI / Batch) | Dropzone (`.png/.jpg/.jpeg`, 20MB), dimensions/metadata inspection, pipeline mode switcher (`Complete AI`, `Classifier`, `PatchCore`), AbortController cancellation, batch upload, class probability chart, diagnostic interpretation. *Note:* Progress bar uses hardcoded step milestones (`25% -> 60% -> 100%`), not streaming backend progress; `PatchCore` mode fails with `503` while untrained. |
| **Advanced Image Visualization** | `src/components/inspection/WaferImageAnalyzer.tsx` | **Fully functional** | Original, Grad-CAM, Anomaly Heatmap, Anomaly Overlay, Side-by-Side (2- or 3-panel), zoom (50–400%), drag-to-pan, cursor normalized coords, image opacity slider, heatmap toggle & opacity slider, bounding box hover highlight, fullscreen, composite PNG export. |
| **Defect Classification Catalog** | `src/pages/DefectClassificationPage.tsx` | **UI only / dummy data** | Displays all 9 WM-811K categories, `WaferSvgPreview` diagrams, fab root causes, and mitigations, but all counts, percentages, confidence, precision, recall, and F1 numbers come from static hardcoded `DEFECT_CATALOG` in `src/data/waferCatalog.ts` (explicitly labeled as demo data). |
| **Anomaly Detection Workspace** | `src/pages/AnomalyDetectionPage.tsx` | **Partially functional** | Upload dropzone, threshold slider, model info & metrics integration, 3-panel result viewer, and suspicious region table are fully wired to `/api/v1/anomaly/*`. However, live inference cannot run until `patchcore_memory_bank.pt` is generated, and the page does not support the originally envisioned reference-vs-test comparison upload (only test image -> memory bank). |
| **Defect Analytics** | `src/pages/DefectAnalyticsPage.tsx` | **Partially functional** | Computes all 6 Recharts visualizations + CSV export from real records with `24h/7d/30d/All` and category filters. **Limitation:** Aggregates client-side over Zustand `history` which only fetches `limit=200` from `/api/v1/history`, so counts > 200 records will silently undercount; no backend aggregation endpoint. |
| **Inspection History** | `src/pages/InspectionHistoryPage.tsx` | **Fully functional** | Search, class/severity/status filters, multi-column sorting, pagination (8/page), detail modal, Reopen in Inspection Workspace, SQLite delete confirmation dialog, backend sync, and CSV export. (Capped at 200 fetched rows by `syncHistoryFromBackend`.) |
| **Model Performance & Monitoring** | `src/pages/ModelPerformancePage.tsx` | **Partially functional** | Live `/api/v1/monitoring/summary` cards and prediction distribution chart work dynamically. Evaluation metrics (`accuracy`, `precision`, `recall`, `f1`, confusion matrix, training curves, AUROC/PRO) are built and truthful, but currently render the **untrained/unevaluated empty state** because `evaluation_metrics.json` and `anomaly_metrics.json` are absent. |
| **Quality Reports** | `src/pages/QualityReportsPage.tsx` | **UI only / dummy data** | Date range selector (`7d`, `14d`, `qtd`), CSV export, letterhead, KPIs, and print CSS (`@media print`) work smoothly, **but 100% of numbers come from `DEMO_DAILY_TREND` / `DEMO_MONTHLY_TREND` / `DEFECT_CATALOG`**, not live SQLite inspections. |
| **Settings** | `src/pages/SettingsPage.tsx` | **Partially functional** | Operator profile, confidence/anomaly thresholds, API URL testing, and clearing SQLite history work and persist in `localStorage`. However, `"Training Backbone Preference"` (`selectedModel` dropdown) is **cosmetic UI only** (does not trigger/switch backend architecture). |
| **User Management / Authentication** | `src/layouts/AppShell.tsx` | **Not implemented** | Single-operator local name/email fields only; no login, JWT, session timeout, or role enforcement. |
| **Loading & Error States** | Global pages + `ToastContainer.tsx` | **Fully functional** | Dedicated inline error banners, `503` vs connection offline distinction (`ApiModelUnavailableError`, `ApiConnectionError`), loading spinners, and auto-dismiss toasts. |

---

## 9. Computer Vision Workflow

| CV Capability | Current Status | Technical Implementation Details | Gaps / Potential Improvements |
|---|---|---|---|
| **Image Resizing** | **Implemented** | Classifier: aspect-ratio-preserving resize via `cv2.INTER_NEAREST` + zero-padding to `64×64`. PatchCore: direct `transforms.Resize((224, 224))` via Pillow bilinear. | PatchCore ignores aspect ratio when resizing non-square wafer images; should preserve aspect ratio or wafer-circle crop. |
| **Normalization** | **Implemented** | Classifier: `/ 2.0` if `max_val <= 2.0` else `/ 255.0` -> `[0, 1]`. PatchCore: `[0, 1]` + ImageNet mean/std. | Color RGB wafer map screenshots (with red/blue palettes) do not map cleanly to `{0, 0.5, 1.0}` ternary grayscale used in WM-811K training. |
| **Noise Reduction** | **Partial (Map Only)** | Gaussian smoothing (`sigma=4.0`) applied to PatchCore upsampled distance map; `5×5` morphological OPEN/CLOSE on binary anomaly mask. | No denoising (e.g., median/bilateral filtering or hot-pixel removal) on raw input wafer captures. |
| **Image Enhancement** | **Not Implemented** | No CLAHE, glare suppression, illumination normalization, or vignetting correction. | Needed for real optical/darkfield wafer surface photography before PatchCore scoring. |
| **ROI Extraction (Wafer Circle)** | **Not Implemented** | Entire rectangular canvas (including dark stage corners/edges) is passed to models. | Hough circle / Otsu wafer-disk segmentation needed so background stage fixtures/borders do not trigger false PatchCore anomalies. |
| **Defect Localization** | **Implemented (Code Only)** | `localize_suspicious_regions` thresholds PatchCore pixel distance maps (`>= max(0.45, thr)`), extracts external contours, computes normalized + pixel bounding boxes, centroids, pixel area, % area, and severity. | Inactive at runtime until PatchCore memory bank is trained; not applicable to ResNet18 alone. |
| **Segmentation** | **Not Implemented** | System explicitly states Grad-CAM & PatchCore contours are NOT pixel segmentation. | Would require a trained segmentation head/network and pixel ground-truth masks. |
| **Heatmap Visualization** | **Implemented** | Grad-CAM (`COLORMAP_JET`, blended overlay + RGBA layer) and PatchCore (`COLORMAP_INFERNO`, blended overlay + RGBA layer). | Grad-CAM on `1×64×64` ResNet18 originates from a `2×2` `layer4` tensor, limiting spatial sharpness. |
| **Bounding Boxes** | **Implemented (PatchCore Only)** | Drawn via `cv2.rectangle` + `cv2.putText` on `_anomaly_overlay.png` and rendered interactively in React (`WaferImageAnalyzer.tsx`). | Only produced by PatchCore (`anomaly` / `complete` modes when memory bank exists). |
| **Confidence & Anomaly Scores** | **Implemented** | Softmax top probability + sorted 9-class probabilities; calibrated PatchCore top-2% patch distance `[0, 1]` + raw Euclidean distance. | Raw model confidence is uncalibrated softmax (no temperature scaling); PatchCore calibration awaits real wafer validation data. |

---

## 10. Database and Storage

### 10.1 Database Technology & Location
- **Engine:** SQLite `3.45.3` accessed via SQLAlchemy `2.0.30` ORM (`check_same_thread=False`).
- **Path:** `backend/artifacts/waferai.db` (`28,672` bytes; currently contains `3` persisted test rows).

### 10.2 Schema (`inspections` Table — Verified via `PRAGMA table_info(inspections)`)
Total **34 columns** with indexes on `id` (PK), `wafer_id`, `predicted_class`, and `created_at`:
- **Identity & Fab Metadata:** `id` (`VARCHAR(64)`), `wafer_id` (`VARCHAR(64)`), `lot_id` (`VARCHAR(64)`), `fab_line` (`VARCHAR(64)`), `process_step` (`VARCHAR(64)`), `notes` (`TEXT`).
- **File Metadata:** `filename`, `file_size`, `image_width`, `image_height`.
- **Classification & XAI:** `predicted_class`, `confidence`, `severity`, `class_probabilities_json` (`TEXT` JSON), `inference_time`, `status`, `model_version`, `model_architecture`, `image_url`, `heatmap_url`, `gradcam_overlay_url`, `explainability_note`, `created_at`.
- **Multi-Model & Anomaly Localization (auto-migrated columns):** `inspection_mode`, `unified_status`, `anomaly_score`, `anomaly_status`, `anomaly_severity`, `anomaly_heatmap_url`, `anomaly_overlay_url`, `suspicious_regions_json` (`TEXT` JSON), `suspicious_regions_count`, `anomaly_model_version`, `anomaly_architecture`.

### 10.3 Other Storage Mechanisms
- **User / Settings Data:** Stored exclusively in browser `localStorage` (`waferai-storage-v3`) via Zustand `persist`. No server-side user/operator table exists.
- **Image & Visualization Storage:** Local filesystem `backend/outputs/{inspection_id}_{original,heatmap,gradcam,anomaly_heatmap,anomaly_overlay}.png`. Deleted cleanly on `DELETE /api/v1/history/{id}` or `DELETE /api/v1/history`, **but unreferenced files can leak if DB deletion fails or server restarts mid-write**.
- **Model Weights Storage:** `backend/models/best_wafer_model.pth` (classifier) and `backend/artifacts/patchcore_memory_bank.pt` (PatchCore, currently absent).

### 10.4 Missing Database Functionality
- Normalized tables for **Lots / Wafers / Operator Audit Trails / Model Versions**.
- Server-side **SQL aggregation endpoints** for Analytics & Quality Reports (replacing client-side `limit=200` array scanning).
- Formal **Alembic** schema migrations & connection pooling / PostgreSQL migration readiness for multi-worker deployments.
- Backup, archival/retention TTL, and orphaned `backend/outputs/` garbage collection.

---

## 11. Deployment and Production Readiness

| Area | Current State | Risk / Missing Production Requirement |
|---|---|---|
| **Environment Variables** | **None used** (`config.py` hardcodes paths/CORS; frontend hardcodes `http://127.0.0.1:8000` in Zustand `DEFAULT_SETTINGS`). | Cannot configure CORS origins, DB URI, checkpoint paths, or API base URL per staging/prod environment without code edits. |
| **Docker / Orchestration** | **Not Implemented** (no `Dockerfile`, `docker-compose.yml`, `.dockerignore`, or K8s/Nginx configs). | Non-reproducible deployment across fab hosts. |
| **Requirements / Build** | `backend/requirements.txt` uses loose `>=` lower bounds (no pinned lockfile); frontend `npm run build` succeeds (`dist/` generated in 15.90s, though JS bundle is `990.56 kB` — exceeds Vite's 500 kB chunk warning). | Unpinned Python dependencies risk breaking upgrades; unchunked frontend bundle slows initial load. |
| **Production API Execution** | Dev `uvicorn main:app` single process; sync CPU inference inside `async def` routes (`/predict`, `/api/v1/predict`, `/api/v1/batch-predict`, `/api/v1/anomaly/*`). | Blocks FastAPI event loop during inference; SQLite write locks prevent scaling to multiple Uvicorn/Gunicorn workers. |
| **Model Loading & Startup** | Loaded once in `lifespan` (`classifier_manager` + `anomaly_manager`). Missing checkpoints do not crash startup. | Uses `torch.load(..., weights_only=False)` which allows arbitrary pickle execution if checkpoint files are untrusted. |
| **File Persistence** | Relative `backend/artifacts/waferai.db` and `backend/outputs/*.png` on local disk. | Ephemeral container storage would wipe inspection history and images unless mounted on persistent volumes or S3/MinIO object storage. |
| **Error Monitoring & Observability** | No Prometheus metrics, OpenTelemetry tracing, Sentry, or structured JSON log files. | No alerting on latency spikes, inference errors, model drift, or disk exhaustion in `backend/outputs/`. |

---

## 12. Missing Features and Technical Gaps

### A. Critical Missing Features
1. **Verified Classifier Evaluation Metrics (`evaluation_metrics.json` & `training_history.json`)**
   - *Missing:* Real held-out test metrics, per-class precision/recall/F1, confusion matrix, and training curves for `best_wafer_model.pth`.
   - *Why needed:* Cannot validate claim-free production performance or populate `ModelPerformancePage` without real evaluation artifacts.
   - *Impact:* Model Performance dashboard sits in an untrained empty state despite having a loaded trained model.
   - *How to implement:* Export `evaluation_metrics.json` + `training_history.json` from the WM-811K Kaggle test evaluation (using exact 1-ch `64×64` preprocessing) or run a WM-811K `.pkl`-compatible evaluator.
   - *Files:* `backend/training/evaluate.py`, `backend/artifacts/evaluation_metrics.json`.

2. **Live Data Integration for Quality Reports & Defect Classification Statistics**
   - *Missing:* `QualityReportsPage.tsx` and `DefectClassificationPage.tsx` read static demo constants (`DEMO_DAILY_TREND`, `DEMO_MONTHLY_TREND`, `DEFECT_CATALOG`) instead of SQLite inspection telemetry.
   - *Why needed:* Quality audit reports and class frequency statistics should reflect real inspected lots/wafers when live inspections exist.
   - *Impact:* Reports show static November/December demo figures regardless of actual inspections performed.
   - *How to implement:* Add backend SQL aggregation route (`GET /api/v1/analytics/summary`) and wire `QualityReportsPage` + `DefectClassificationPage` (keeping catalog descriptions static while sourcing counts/confidences from SQLite/evaluation metrics).
   - *Files:* `backend/app/api/routes/model.py` (or new `analytics.py`), `src/pages/QualityReportsPage.tsx`, `src/pages/DefectClassificationPage.tsx`.

### B. Missing ML Functionality
1. **`training/train.py` & `training/dataset.py` Compatibility with `resnet18_wm811k_1ch` and `LSWMD.pkl`**
   - *Missing:* Support for 1-channel `64×64` grayscale WM-811K dataset loading (both `.pkl` and image folders) in `dataset.py`/`train.py`, plus `in_channels` metadata saving.
   - *Why needed:* Running `train.py --arch resnet18_wm811k_1ch` currently fails due to 3-channel RGB transforms, and `INPUT_IMAGE_SIZE=64` degrades `mobilenet_v3_large`/`resnet50` expecting `224×224`.
   - *Impact:* Local classifier retraining pipeline cannot reproduce `best_wafer_model.pth` or train 3-channel models cleanly.
   - *How to implement:* Parameterize `image_size` and `in_channels` per architecture (`1ch @ 64` for WM-811K vs `3ch @ 224` for ImageNet RGB), add optional `LSWMD.pkl` reader matching notebook preprocessing, and save `in_channels` in checkpoints.
   - *Files:* `backend/training/dataset.py`, `backend/training/train.py`, `backend/app/core/config.py`.

2. **Confidence Calibration & Color-Image WM-811K Adapter**
   - *Missing:* Temperature scaling for softmax probabilities and smart mapping when users upload colorized wafer map screenshots (red defect / cyan pass / dark background) to `best_wafer_model.pth`.
   - *Why needed:* `preprocess_wm811k_array` divides arbitrary RGB-converted grayscale `[0..255]` by `255.0`, which differs from WM-811K `{0, 0.5, 1.0}` quantization.
   - *Impact:* Misclassification risk when non-ternary RGB wafer screenshots are uploaded.
   - *How to implement:* Add an optional quantization/normalization mode (or die-color classifier heuristic) explicitly selected/logged on upload, and validate temperature calibration on WM-811K validation split.
   - *Files:* `backend/app/services/preprocessing.py`, `src/pages/WaferInspectionPage.tsx`.

### C. Missing PatchCore Components
1. **Fix `evaluate_anomaly.py` `"Normal"` vs `"None"` Label Bug**
   - *Missing:* Correct normal-class check in `evaluate_anomaly.py`.
   - *Why needed:* `normalize_label("Normal")` returns `"None"`, causing line 127 (`if canonical == "Normal"`) to label ALL normal test images as anomalous (`1`)!
   - *Impact:* Image-level AUROC and AP fail/return `None` during real evaluations.
   - *How to implement:* Change check to `is_anomaly = 0 if canonical in ("None", "Normal") else 1`, and add an assertion for non-null `image_auroc` in `test_03`.
   - *Files:* `backend/training/evaluate_anomaly.py`, `backend/tests/test_backend_pipeline.py`.

2. **Trained PatchCore Artifact (`patchcore_memory_bank.pt`) & Semiconductor Surface Dataset**
   - *Missing:* Real dataset of normal high-resolution semiconductor surface/wafer captures + trained coreset memory bank.
   - *Why needed:* PatchCore cannot detect unseen anomalies in production while `anomaly_model_loaded == False`.
   - *Impact:* `/api/v1/anomaly/predict` returns `503` and `Complete AI` lacks anomaly localization.
   - *How to implement:* Acquire/curate normal semiconductor surface wafers, run `train_anomaly.py`, evaluate on anomalous wafers (+ masks if available), and update `evaluate_anomaly.py` tests.
   - *Files:* `backend/artifacts/patchcore_memory_bank.pt`, `backend/artifacts/anomaly_metrics.json`.

3. **Pairwise Reference-vs-Test Comparison Support**
   - *Missing:* Ability in `AnomalyDetectionPage.tsx` (requested in original spec) to compare a golden reference wafer against a test wafer when a full memory bank isn't trained.
   - *Why needed:* Enables zero-shot single-golden-wafer inspection setups.
   - *Impact:* Users cannot upload a golden reference image alongside a test image on `AnomalyDetectionPage`.
   - *How to implement:* Add optional `POST /api/v1/anomaly/compare-reference` endpoint extracting PatchCore patches from the uploaded reference image on-the-fly (`memory_bank = ref_patches`) and scoring the test image against it.
   - *Files:* `backend/app/models/anomaly.py`, `backend/app/api/routes/anomaly.py`, `src/pages/AnomalyDetectionPage.tsx`.

### D. Missing Computer Vision Functionality
1. **Wafer-Disk ROI Segmentation & Background Masking**
   - *Missing:* Automatic detection of the circular silicon wafer boundary prior to PatchCore scoring and contour filtering.
   - *Why needed:* Rectangular stages, chucks, notches, and background variations outside the wafer disk cause spurious high patch distances.
   - *Impact:* Elevated false-positive anomaly scores on real optical captures.
   - *How to implement:* Implement OpenCV circular wafer mask detection (Otsu/Canny + `minEnclosingCircle` or HoughCircles), mask `pixel_anomaly_map` outside `radius * 0.98`, and crop/pad consistently before `224×224` PatchCore resizing.
   - *Files:* `backend/app/services/preprocessing.py`, `backend/app/services/localization.py`.

2. **Illumination / Aspect-Ratio-Safe Preprocessing**
   - *Missing:* Aspect-preserving resize for PatchCore (`224×224`) and optional CLAHE/glare normalization for optical wafer images.
   - *Why needed:* Non-square captures currently stretch geometrically under `transforms.Resize((224, 224))`.
   - *Impact:* Distorts spatial features and patch scales.
   - *How to implement:* Letterbox-pad to square before `224×224` resize and map bounding boxes accurately back from unpadded coordinates.
   - *Files:* `backend/app/services/preprocessing.py`, `backend/app/models/anomaly.py`.

### E. Backend Improvements
1. **Non-Blocking Inference Execution (`run_in_threadpool` / Sync Routes)**
   - *Missing:* Running PyTorch inference and OpenCV visualization outside the `async def` asyncio loop.
   - *Why needed:* `predict_wafer`, `batch_predict_wafers`, `predict_anomaly`, and `complete_inspection` are `async def` blocking the event loop on CPU inference.
   - *Impact:* Concurrent `/health` or `/history` requests stall during batch or complete inspections.
   - *How to implement:* Switch CPU-bound routes to `def` (FastAPI automatically runs sync endpoints in AnyIO threadpool) or wrap calls with `starlette.concurrency.run_in_threadpool` after `await validate_and_read_image(file)`.
   - *Files:* `backend/app/main.py`, `backend/app/api/routes/predict.py`, `backend/app/api/routes/anomaly.py`.

2. **Update Stale `backend/README.md` & Dead Imports**
   - *Missing:* Accurate documentation of `best_wafer_model.pth`, `resnet18_wm811k_1ch`, `PatchCore`, `main:app`, and removal of unused `INPUT_IMAGE_SIZE` import in `anomaly.py` / `train_anomaly.py`.
   - *Files:* `backend/README.md`, `backend/app/models/anomaly.py`, `backend/training/train_anomaly.py`.

### F. Frontend Improvements
1. **Server-Driven Analytics & Full-History Pagination**
   - *Missing:* `useWaferStore.syncHistoryFromBackend` hardcodes `limit=200`, truncating `OverviewPage`, `DefectAnalyticsPage`, and `InspectionHistoryPage`.
   - *How to implement:* Add backend `/api/v1/analytics/summary` and paginated `limit/offset` requests in `InspectionHistoryPage.tsx`.
   - *Files:* `src/store/useWaferStore.ts`, `src/pages/DefectAnalyticsPage.tsx`, `src/pages/InspectionHistoryPage.tsx`, `src/pages/OverviewPage.tsx`.

2. **Remove / Clean Misleading or Dead UI Elements**
   - *Missing:* `SettingsPage` `"Training Backbone Preference"` dropdown is non-functional; `OverviewPage` renders `<DemoBanner />` (which displays green `"Live FastAPI Inference Active"`, fine, but `waferCatalog.ts` has mismatched `DEMO_CONFUSION_MATRIX` row order & unused `waferMapGenerator.ts` helpers); `vite` single JS chunk is `990 kB`.
   - *How to implement:* Remove cosmetic `selectedModel` or wire it to an admin/model-info selector; fix `DEMO_CONFUSION_MATRIX` class order or remove unused demo arrays; add Vite manual chunk splitting (`recharts`, `framer-motion`).
   - *Files:* `src/pages/SettingsPage.tsx`, `src/data/waferCatalog.ts`, `src/utils/waferMapGenerator.ts`, `vite.config.ts`.

### G. Database Improvements
- **Structured Relational Model + Alembic + PostgreSQL Option:** Add `migrations/` via Alembic, normalize `lots` / `model_versions` / `audit_logs`, and add SQL indices/aggregation queries so analytics don't pull JSON blobs (`class_probabilities_json`, `suspicious_regions_json`) into memory.
- *Files:* `backend/app/database/connection.py`, `backend/app/database/models.py`.

### H. Deployment Improvements
- **Environment Config & Containerization:** Introduce `pydantic-settings` / `.env.example` for backend (`API_PORT`, `CORS_ORIGINS`, `DB_URL`, `MODEL_PATH`) and `import.meta.env.VITE_API_BASE_URL` for frontend, plus `Dockerfile` + `docker-compose.yml` mounting persistent volumes for `artifacts/` and `outputs/`.
- *Files:* `backend/app/core/config.py`, `src/store/useWaferStore.ts`, root `Dockerfile`, `docker-compose.yml`.

### I. Security and Performance Improvements
1. **Authentication & Role-Based Access Control (RBAC):** Add JWT/OAuth2 or enterprise SSO middleware protecting `/history` `DELETE` endpoints and `/predict` endpoints; replace static localStorage operator profile.
2. **Safe Model Deserialization:** Switch `.pth` loading to `weights_only=True` for pure `OrderedDict` state dicts (`best_wafer_model.pth`) and separate JSON metadata from tensor `.safetensors` / `state_dict` files so untrusted pickle execution is eliminated.
3. **Structured Logging & Rate Limiting:** Configure Python `logging` JSON formatter, request ID correlation, and upload/batch rate limiting (`slowapi`).
4. **Files:** `backend/app/models/classifier.py`, `backend/app/models/anomaly.py`, `backend/app/main.py`, `backend/app/core/config.py`.

---

## 13. Recommended Future Architecture

To preserve all working WM-811K classification functionality (`best_wafer_model.pth`) while cleanly scaling **PatchCore semiconductor surface anomaly detection** and **Computer Vision defect localization**, each model must run as a **domain-isolated branch** with explicit pre-routing/normalization and unified decision fusion:

1. **Branch 1 — Supervised Wafer-Map Classification (`ResNet18`, `1×64×64`)**
   - Dedicated to die-grid wafer maps (WM-811K style).
   - Preserves exact `cv2.INTER_NEAREST` + `64×64` center padding + `/2.0` or `/255.0` scaling (with an explicit input-type selector or color-to-ternary quantizer for colorized wafer PNGs) and temperature-scaled confidence calibration.
   - Provides Grad-CAM attention visualization (clearly tagged as coarse `2×2`-derived model attention, not physical segmentation).

2. **Branch 2 — Unsupervised Surface Anomaly Detection (`PatchCore`, `3×224×224`)**
   - Dedicated to high-resolution optical/SEM wafer surface imagery (or golden-reference wafer comparison).
   - Runs **after** CV wafer-disk ROI extraction so chuck/stage pixels never enter patch scoring.
   - Uses frozen `wide_resnet50_2` or `resnet18` (`layer2 + layer3` L2-normalized local descriptors) against either the fab normal-wafer coreset memory bank (`patchcore_memory_bank.pt`) or an on-the-fly uploaded golden reference wafer.

3. **Branch 3 — Computer Vision Preprocessing & Defect Localization (`OpenCV`)**
   - **Pre-model:** Detects circular wafer ROI mask, corrects illumination/glare (for surface captures), and preserves aspect ratio without geometric distortion.
   - **Post-PatchCore:** Masks out non-wafer regions from the upsampled anomaly distance map, applies morphological noise cleanup + connected components, extracts bounding boxes/centroids/area metrics, and emits calibrated coordinates back to the React `WaferImageAnalyzer`.

4. **Domain-Safe Orchestrator (`services/inference.py` + Threadpool)**
   - Dispatches non-blocking worker threads (`def` endpoints / threadpool), logs structured inference telemetry, aggregates calibrated signals (`Normal`, `Known Defect Detected`, `Potential Unknown Anomaly`, `Requires Manual Review`), and persists only metadata + object/disk paths to SQL/PostgreSQL.

```mermaid
flowchart LR
    Upload["Validated Wafer Capture\n(PNG / JPG, <=20MB)"] --> Router{"Inspection Pipeline &\nImage Domain Check"}

    subgraph CV_Pre["CV Stage 1: Preprocessing & ROI"]
        WaferMask["Circular Wafer Disk ROI Masking\n(Otsu + Enclosing Circle)"]
        WMPre["Branch 1 Preprocessor\nGrayscale -> INTER_NEAREST 64x64 Pad"]
        SurfPre["Branch 2 Preprocessor\nAspect-Safe Pad -> RGB 224x224 ImageNet"]
    end

    Router -- "Wafer Map / Complete" --> WMPre
    Router -- "Surface / Complete" --> WaferMask --> SurfPre

    subgraph ML_Models["Isolated Inference Engines (Non-Blocking Threadpool)"]
        ResNet["ResNet18 WM-811K (1ch 64x64)\nbest_wafer_model.pth (weights_only=True)\n+ Temperature Calibration"]
        GradCAM["Grad-CAM (layer4[-1])\nCoarse Classifier Attention"]
        PatchCore["PatchCore (layer2 + layer3)\nCoreset Memory Bank OR Golden Reference"]
    end

    WMPre --> ResNet --> GradCAM
    SurfPre --> PatchCore

    subgraph CV_Post["CV Stage 2: Spatial Localization"]
        MaskApply["Apply Wafer ROI Mask to Distance Map\nGaussian Smooth + Morph Open/Close"]
        Contours["Connected Components / Contours\nBBoxes, Centroids, Area %, Severity"]
    end

    PatchCore --> MaskApply --> Contours

    subgraph Fusion["Unified Decision & Persistence"]
        Verdict["Calibrated Verdict Aggregator\nNormal | Known Defect | Unknown Anomaly | Review"]
        DB[("PostgreSQL / SQLite\n+ Alembic + Aggregated Analytics")]
        Storage["Versioned Artifact & Output Storage"]
    end

    ResNet --> Verdict
    GradCAM --> Storage
    Contours --> Verdict
    Contours --> Storage
    Verdict --> DB
```

---

## 14. Final Project Audit Summary

### Table A: Implemented Features

| Feature | Status | Evidence / File |
|---|---|---|
| Trained WM-811K ResNet18 Integration (`best_wafer_model.pth`) | **Verified & Live** | `backend/models/best_wafer_model.pth`, `backend/model.py`, `backend/app/models/classifier.py`, `backend/app/services/preprocessing.py` |
| FastAPI Multi-Model Endpoints (`/predict`, `/api/v1/*`) | **Verified & Live** | `backend/app/main.py`, `backend/app/api/routes/{predict,anomaly,history,model}.py` |
| Grad-CAM Explainability Overlay & RGBA Heatmap | **Verified & Live** | `backend/app/models/gradcam.py`, `backend/app/services/image_processing.py` |
| Image Validation (Ext, MIME, 20MB, `Image.verify()`) | **Verified & Live** | `backend/app/utils/file_validation.py` |
| SQLite Persistence + Legacy Schema Auto-Migration | **Verified & Live** | `backend/artifacts/waferai.db`, `backend/app/database/{connection,models}.py` |
| PatchCore Pipeline + OpenCV Contour Localization Code | **Implemented & Unit-Tested (Untrained at Runtime)** | `backend/app/models/anomaly.py`, `backend/app/services/localization.py`, `backend/training/{train_anomaly,evaluate_anomaly}.py` |
| Multi-Model Unified Decision Aggregator | **Implemented & Tested** | `backend/app/services/inference.py` (`resolve_unified_verdict`) |
| 9-Page Enterprise React UI + Navigation Shell | **Verified & Built (`tsc -b && vite build` = 0)** | `src/App.tsx`, `src/layouts/AppShell.tsx`, `src/pages/*.tsx` |
| Interactive Multi-Layer Wafer Image Analyzer | **Verified & Functional** | `src/components/inspection/WaferImageAnalyzer.tsx` |
| Inspection History CRUD, Filtering, Reopen & CSV Export | **Verified & Functional** | `src/pages/InspectionHistoryPage.tsx`, `src/store/useWaferStore.ts` |
| Live Monitoring Summary & Truthful Untrained Empty States | **Verified & Functional** | `src/pages/ModelPerformancePage.tsx`, `backend/app/api/routes/model.py` |
| Backend Automated Test Suite (4 Integration Tests) | **Passing (4/4 in 6.325s)** | `backend/tests/test_backend_pipeline.py` |

### Table B: Missing Features

| Feature | Priority | Reason | Required Changes |
|---|---|---|---|
| Verified Evaluation Metrics (`evaluation_metrics.json`) for `best_wafer_model.pth` | **Critical** | Cannot verify real accuracy, Macro-F1, or confusion matrix; `/performance` stays in empty state | Run/export evaluation on WM-811K test split and save `backend/artifacts/evaluation_metrics.json` |
| PatchCore Normal-Wafer Dataset & Trained Memory Bank | **Critical** | PatchCore inference returns `503` at runtime (`patchcore_memory_bank.pt` missing) | Provide normal semiconductor wafer dataset; run `train_anomaly.py` & `evaluate_anomaly.py` |
| Fix `evaluate_anomaly.py` `"Normal"` vs `"None"` Label Bug | **Critical** | `normalize_label("Normal")` returns `"None"`, breaking `image_auroc` calculation | Update line 127 in `backend/training/evaluate_anomaly.py` to check `("None", "Normal")`; add assertion in `test_backend_pipeline.py` |
| Live DB Wiring for `QualityReportsPage` & `DefectClassificationPage` | **High** | Both pages still render static demo constants from `src/data/waferCatalog.ts` | Add backend SQL aggregation endpoint; fetch real stats in `QualityReportsPage.tsx` & `DefectClassificationPage.tsx` |
| Wafer-Disk Circular ROI Masking & Aspect-Safe PatchCore Resize | **High** | Background stage edges/corners inflate PatchCore anomaly scores; non-square images stretch | Update `backend/app/services/preprocessing.py` and `backend/app/services/localization.py` |
| Non-Blocking Sync/Threadpool Routes in FastAPI | **High** | CPU PyTorch inference inside `async def` routes blocks the FastAPI event loop | Change inference route signatures to `def` or use `run_in_threadpool` in `routes/predict.py`, `routes/anomaly.py`, `app/main.py` |
| Fix `train.py` / `dataset.py` 1-Ch WM-811K vs 3-Ch 224×224 Mismatch | **Medium** | `train.py` feeds 3-ch `64×64` RGB images, incompatible with `resnet18_wm811k_1ch` | Parameterize channels/size per architecture and add optional `LSWMD.pkl` loader in `backend/training/dataset.py` & `train.py` |
| Server-Side Analytics Aggregation (Remove `limit=200` Cap) | **Medium** | Analytics & History undercount once SQLite exceeds 200 records | Add backend SQL summary endpoint and server-side pagination in `src/store/useWaferStore.ts` & `src/pages/DefectAnalyticsPage.tsx` |
| Authentication, RBAC, Structured Logging, Env Config & Docker | **Medium** | No auth, no structured logs, hardcoded local URLs, no containerization for fab deployment | Add JWT/RBAC, Python `logging`, `pydantic-settings` + `VITE_API_BASE_URL`, `Dockerfile` & `docker-compose.yml` |
| Reference-vs-Test PatchCore Comparison Mode | **Low** | Original spec envisioned golden-reference vs test wafer comparison on `AnomalyDetectionPage` | Add `/api/v1/anomaly/compare-reference` endpoint and second dropzone in `src/pages/AnomalyDetectionPage.tsx` |

### Table C: ML Model Status

| Model | Dataset | Training | Inference | Integration |
|---|---|---|---|---|
| **ResNet18 WM-811K (`resnet18_wm811k_1ch`)** | External `LSWMD.pkl` (9 classes, **NOT VERIFIED / absent on disk**) | Pretrained externally (`__notebook_source__.ipynb`; metrics **NOT VERIFIED**) | Fully implemented (`1×64×64` grayscale, `inference_mode()`) | **Fully Integrated & Live (`best_wafer_model.pth`)** |
| **Grad-CAM (`GradCAMGenerator`)** | N/A (explainability on ResNet18 `layer4[-1]`) | N/A | Implemented (`enable_grad()` backward hook; `2×2` coarse map) | **Fully Integrated & Live** |
| **PatchCore (`PatchCoreFeatureExtractor`)** | **Missing** (no normal semiconductor surface images on disk) | Training script implemented & unit-tested; **untrained in runtime** | Implemented (`3×224×224`, `cdist`, contours) | **API/UI Integrated, Blocked by Missing `.pt` Artifact (`503`)** |
| **MobileNetV3 / ResNet50 / EfficientNet-B0** | **Missing** | `train.py` implemented (has `64×64` size mismatch bug) | Supported in `classifier.py` | **Fallback Code Only (No Checkpoint)** |
| **Autoencoder / EfficientAD / Segmentation** | **Missing** | **Not Implemented** | **Not Implemented** | **Not Implemented (Planned / UI Comments Only)** |

### Table D: PatchCore Readiness

| Requirement | Current Status | Missing Work |
|---|---|---|
| Backbone & Multi-Scale Hook Extractor (`layer2 + layer3`) | **Ready** (`backend/app/models/anomaly.py`) | Optional pre-caching of ImageNet weights for offline fab hosts |
| Greedy Coreset Memory Bank Builder & Calibration | **Ready** (`backend/training/train_anomaly.py`) | Batched memory-efficient coreset for very large (>50k) patch pools |
| Normal Semiconductor Surface Training Dataset | **Missing** | Collect/organize verified defect-free wafer surface captures |
| Trained Artifact (`patchcore_memory_bank.pt`) | **Missing** | Run `train_anomaly.py` on curated normal wafers |
| Evaluation Metrics Pipeline (`evaluate_anomaly.py`) | **Broken (`"Normal"` vs `"None"` Bug)** | Fix line 127 class check + verify `image_auroc` in `test_backend_pipeline.py` |
| Spatial ROI Masking & Illumination Normalization | **Missing** | Add circular wafer segmentation mask + aspect-safe resize before PatchCore |
| Pixel Localization & Overlay Visualization | **Ready** (`backend/app/services/localization.py`) | Apply wafer ROI mask before `findContours` |
| API & React Frontend Integration | **Ready** (`/api/v1/anomaly/*`, `AnomalyDetectionPage.tsx`) | Optional golden-reference comparison upload mode |

### Table E: Recommended Implementation Roadmap

| Phase | Focus Area | Concrete Action Items | Target Files |
|---|---|---|---|
| **Phase 1: Critical Fixes & Verification** | Establish ground truth & fix bugs | 1. Fix `canonical in ("None", "Normal")` bug in `evaluate_anomaly.py` + test.<br>2. Export/generate real `evaluation_metrics.json` for `best_wafer_model.pth`.<br>3. Switch CPU inference routes from `async def` to sync `def`/threadpool.<br>4. Pin dependencies in `requirements.txt`, clean `backend/README.md`, & switch trusted `torch.load` to `weights_only=True`. | `backend/training/evaluate_anomaly.py`, `backend/tests/test_backend_pipeline.py`, `backend/app/api/routes/{predict,anomaly}.py`, `backend/app/main.py`, `backend/README.md` |
| **Phase 2: Semiconductor PatchCore Integration** | Train & calibrate real anomaly detector | 1. Curate normal semiconductor surface wafer dataset (and labeled anomalous test set).<br>2. Train PatchCore (`train_anomaly.py` -> `patchcore_memory_bank.pt`).<br>3. Evaluate (`evaluate_anomaly.py` -> `anomaly_metrics.json`).<br>4. Verify `/api/v1/anomaly/predict` and `Complete AI` mode end-to-end. | `backend/artifacts/patchcore_memory_bank.pt`, `backend/artifacts/anomaly_metrics.json` |
| **Phase 3: Computer Vision Enhancement** | Improve spatial robustness | 1. Implement circular wafer-disk ROI segmentation mask before PatchCore & contour filtering.<br>2. Add aspect-ratio-safe letterboxing for `224×224` PatchCore.<br>3. Separate `train.py` input dimensions/channels (`1ch@64` vs `3ch@224`) + optional color-screenshot WM-811K quantizer. | `backend/app/services/{preprocessing,localization}.py`, `backend/training/{dataset,train}.py` |
| **Phase 4: Frontend & Dashboard Integration** | Remove remaining static demo gaps | 1. Add SQL backend aggregation endpoint (`GET /api/v1/analytics/summary`).<br>2. Wire `QualityReportsPage` & `DefectClassificationPage` counts/stats to live data.<br>3. Remove `limit=200` cap, remove cosmetic `selectedModel` control (or wire it), and add Vite `manualChunks`. | `backend/app/api/routes/model.py`, `src/pages/{QualityReportsPage,DefectClassificationPage,DefectAnalyticsPage,SettingsPage}.tsx`, `src/store/useWaferStore.ts`, `vite.config.ts` |
| **Phase 5: Testing & Production Deployment** | Harden for fab environment | 1. Add `pydantic-settings` (`.env`) + `VITE_API_BASE_URL` env config.<br>2. Add JWT/API-key auth, rate limiting, and structured JSON logging.<br>3. Add Alembic migrations + PostgreSQL support + `Dockerfile` / `docker-compose.yml` + browser E2E QA tests. | `backend/app/core/config.py`, `backend/app/database/connection.py`, `Dockerfile`, `docker-compose.yml` |
