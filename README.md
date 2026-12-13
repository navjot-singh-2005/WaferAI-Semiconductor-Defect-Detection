# WaferAI — Semiconductor Wafer Defect Detection

🚀 **[TRY LIVE DEMO — Open WaferAI](https://purple-smoke-0ca445d00.8.azurestaticapps.net/)**

## About the Project

WaferAI is an AI-powered semiconductor wafer defect detection platform that combines deep learning-based wafer-map classification with visual anomaly detection.

The system integrates **ResNet18** for classifying wafer-map defect patterns and **PatchCore** for identifying anomalous regions in semiconductor inspection images.

The platform provides an interactive web dashboard for image inspection, defect classification, Grad-CAM visualization, anomaly heatmaps and inspection history.

## Key Features

- **Nine-Class Wafer Classification:** Classifies wafer maps into nine defect categories.
- **ResNet18 Classifier:** Uses a trained deep learning model for wafer-map classification.
- **PatchCore Anomaly Detection:** Identifies abnormal patterns using a memory bank of normal image features.
- **Grad-CAM Visualization:** Highlights image regions contributing to classifier predictions.
- **Anomaly Heatmaps:** Visualizes potentially abnormal regions detected by PatchCore.
- **Complete AI Inspection:** Combines classification and anomaly-detection outputs.
- **Batch Inspection:** Supports processing multiple wafer images.
- **Inspection History:** Stores and displays previous inspection records.
- **Interactive Dashboard:** Provides a centralized interface for wafer inspection and analysis.

## Wafer Defect Classification

WaferAI uses a nine-class ResNet18 classifier for wafer-map defect classification.

| Class | Description |
|---|---|
| Center | Defects concentrated near the wafer centre |
| Donut | Ring-shaped defect distribution |
| Edge-Loc | Localized defects near the wafer edge |
| Edge-Ring | Ring-shaped defects near the wafer boundary |
| Loc | Localized defect patterns |
| Near-Full | Defects distributed across most of the wafer |
| Random | Randomly distributed defects |
| Scratch | Scratch-like defect patterns |
| None | Normal wafer map |

## System Workflow

1. **Image Input:** Upload a wafer map or supported inspection image.
2. **Preprocessing:** Prepare the image according to the selected model requirements.
3. **Wafer Classification:** ResNet18 predicts one of the nine defect categories.
4. **Grad-CAM Visualization:** Generates heatmaps highlighting regions contributing to classifier predictions.
5. **Anomaly Detection:** PatchCore compares extracted image features against its normal-feature memory bank.
6. **Anomaly Localization:** Generates anomaly maps to highlight potentially abnormal regions.
7. **Result Display:** Presents classification results, anomaly information and visualizations.
8. **Inspection History:** Stores inspection records for subsequent review.

## Models and Methodology

### 1. ResNet18 — Wafer Defect Classification

A trained ResNet18 convolutional neural network is used for supervised wafer-map defect classification.

**Configuration:**

- Architecture: ResNet18
- Dataset: WM-811K
- Input format: Grayscale
- Input resolution: 64 × 64
- Number of classes: 9
- Framework: PyTorch
- Visualization: Grad-CAM

### 2. PatchCore — Anomaly Detection

PatchCore performs visual anomaly detection by comparing extracted image features against a memory bank of normal wafer samples.

**Configuration:**

- Framework: Anomalib PatchCore
- Backbone: Wide ResNet50-2
- Feature extraction layers: `layer2`, `layer3`
- Input resolution: 256 × 256
- Embedding dimension: 1,536
- Memory bank size: 1,000
- Nearest neighbours: 9
- Normal training images: 23,888
- Dataset: MIIC Semiconductor Dataset

The trained checkpoint is stored as `patchcore_trained.pt`.

## Technologies Used

- **Programming Languages:** Python, TypeScript
- **Deep Learning:** PyTorch
- **Classification:** ResNet18
- **Anomaly Detection:** Anomalib PatchCore
- **Backend:** FastAPI
- **Frontend:** React, Vite
- **Styling:** Tailwind CSS
- **State Management:** Zustand
- **Database:** SQLite, SQLAlchemy
- **Image Processing:** OpenCV
- **Visualization:** Grad-CAM, Anomaly Heatmaps
- **Deployment:** Azure Static Web Apps

## Datasets

WaferAI uses two datasets for separate model-development tasks.

### 1. WM-811K Dataset

Used for supervised wafer-map defect classification with ResNet18.

**Dataset source:** [WM-811K Semiconductor Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm-811k-wafer-map)

### 2. MIIC Semiconductor Dataset

Used for PatchCore-based visual anomaly detection.

The training configuration uses 23,888 normal images to construct the PatchCore memory bank.

**Dataset source:** [MIIC Semiconductor Dataset](https://www.kaggle.com/datasets/navjotsingh987/miic-semiconductor-dataset)

## Backend Architecture

The WaferAI backend is developed using FastAPI and PyTorch.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Backend health check |
| GET | `/api/v1/model/info` | Model information |
| POST | `/api/v1/predict` | Single-image classification |
| POST | `/api/v1/batch-predict` | Batch image prediction |
| POST | `/api/v1/anomaly/predict` | PatchCore anomaly detection |
| POST | `/api/v1/inspection/complete` | Combined inspection workflow |
| GET | `/api/v1/history` | Retrieve inspection history |
| DELETE | `/api/v1/history/{id}` | Delete an inspection record |
| DELETE | `/api/v1/history` | Clear inspection history |

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_WAFERAI_GITHUB_REPOSITORY_URL>
cd WaferAI-Semiconductor-Defect-Detection
```

### 2. Backend Setup

```bash
cd backend
pip install -r requirements.txt
```

### 3. Configure Model Checkpoints

Ensure the trained ResNet18 and PatchCore checkpoints are available at the locations expected by the backend.

- ResNet18 classifier checkpoint
- `patchcore_trained.pt`

### 4. Run the Backend

```bash
uvicorn app.main:app --reload
```

Backend documentation:

`http://127.0.0.1:8000/docs`

### 5. Frontend Setup

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend development server:

`http://localhost:5173`

## Visualization

WaferAI provides two complementary visualization approaches:

- **Grad-CAM:** Highlights image regions contributing to ResNet18 classification predictions.
- **PatchCore Anomaly Maps:** Highlights potentially abnormal image regions based on deviations from learned normal features.

These visualizations help users interpret model outputs during wafer inspection.

## Project Structure

```text
WaferAI-Semiconductor-Defect-Detection/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   ├── models/
│   │   ├── database/
│   │   └── main.py
│   ├── artifacts/
│   └── outputs/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
└── README.md
```

## License

This project is developed for educational and research purposes.
