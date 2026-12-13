# WaferAI — Explainable AI for Semiconductor Wafer Defect Detection

🚀 **[TRY LIVE DEMO — Open WaferAI](https://purple-smoke-0ca445d00.8.azurestaticapps.net/)**

## About the Project

WaferAI is an AI-powered semiconductor wafer defect detection platform that combines deep learning-based wafer-map classification with unsupervised visual anomaly detection. The system integrates **ResNet18** for classifying wafer-map defect patterns and **PatchCore** for detecting anomalous regions in semiconductor inspection images.

The platform provides an interactive web dashboard for image inspection, defect classification, anomaly visualization, Grad-CAM explainability, inspection history and model-performance analysis.

WaferAI aims to make semiconductor defect inspection more interpretable by combining classification and anomaly detection in a unified application.

## Key Features

- **Nine-Class Wafer Classification:** Classifies wafer maps into nine defect categories.
- **ResNet18 Classifier:** Uses a trained ResNet18 model for wafer-map classification.
- **PatchCore Anomaly Detection:** Detects anomalous patterns in semiconductor inspection images using a memory-bank-based approach.
- **Grad-CAM Explainability:** Generates visual heatmaps highlighting image regions contributing to classifier predictions.
- **Anomaly Heatmaps:** Displays anomaly maps and visual overlays to support defect localization.
- **Complete AI Inspection:** Combines classification and anomaly-detection outputs in the inspection workflow.
- **Batch Inspection:** Supports processing multiple images through the batch-prediction API.
- **Inspection History:** Stores inspection records using SQLite.
- **Model Performance Dashboard:** Presents available model-performance information and evaluation results.
- **Interactive Dashboard:** Provides a web interface for image uploads, predictions, visualizations and inspection analysis.

## Wafer Defect Classification

WaferAI uses a nine-class ResNet18 classifier for wafer-map defect classification.

| Class | Description |
|---|---|
| Center | Defects concentrated near the centre of the wafer |
| Donut | Ring-shaped defect distribution around the wafer centre |
| Edge-Loc | Localized defects near the wafer edge |
| Edge-Ring | Defects distributed in a ring-like pattern near the edge |
| Loc | Localized defect patterns |
| Near-Full | Defects distributed across most of the wafer |
| Random | Randomly distributed defects |
| Scratch | Scratch-like defect patterns |
| None | Normal wafer map without a classified defect pattern |

## System Workflow

1. **Image Input:** Upload a wafer map or supported semiconductor inspection image.
2. **Preprocessing:** Prepare the input image according to the requirements of the selected model.
3. **Wafer Classification:** ResNet18 predicts one of the nine wafer-map categories.
4. **Explainability:** Grad-CAM generates a heatmap to visualize regions contributing to the classifier prediction.
5. **Anomaly Detection:** PatchCore extracts visual features and compares them against its learned normal-feature memory bank.
6. **Anomaly Localization:** Generates anomaly maps and visual overlays to highlight potentially abnormal regions.
7. **Result Display:** The dashboard presents classification results, anomaly information and visual explanations.
8. **Inspection History:** Stores inspection information for subsequent review.

The classifier and anomaly detector are separate model components with different purposes and input configurations. Their outputs should not be interpreted as interchangeable predictions.

## Models and Methodology

### 1. ResNet18 — Wafer-Map Classification

WaferAI uses a trained ResNet18 convolutional neural network for supervised wafer-map defect classification.

**Configuration:**

- Architecture: ResNet18
- Dataset: WM-811K
- Input channels: 1 (grayscale)
- Input resolution: 64 × 64
- Output classes: 9
- Explainability: Grad-CAM
- Target layer: `layer4[-1]`

The classifier predicts the wafer-map defect category and provides Grad-CAM visualizations to help interpret the model's predictions.

### 2. PatchCore — Anomaly Detection

PatchCore is used for visual anomaly detection on semiconductor inspection images.

It learns a representative memory bank of normal image features and identifies potentially anomalous regions by comparing extracted features with the learned normal representations.

**Documented configuration:**

- Framework: Anomalib PatchCore
- Backbone: Wide ResNet50-2
- Feature extraction layers: `layer2`, `layer3`
- Input resolution: 256 × 256
- Embedding dimension: 1,536
- Memory bank size: 1,000
- Nearest-neighbour configuration: k = 9
- Normal training images: 23,888
- Dataset: MIIC Semiconductor Dataset

PatchCore produces image-level anomaly scores and pixel-level anomaly maps. These visualizations support the identification of potentially defective regions.

## Technologies Used

- **Programming Language:** Python, TypeScript
- **Deep Learning:** PyTorch
- **Classification Architecture:** ResNet18
- **Anomaly Detection:** Anomalib PatchCore
- **Explainable AI:** Grad-CAM
- **Backend:** FastAPI
- **Frontend:** React, Vite, TypeScript
- **Styling:** Tailwind CSS
- **State Management:** Zustand
- **Database:** SQLite, SQLAlchemy
- **Image Processing:** OpenCV, Pillow
- **Data Analysis:** NumPy, scikit-learn
- **Deployment:** Azure Static Web Apps (frontend)

## Datasets

WaferAI uses two datasets for separate model-development tasks.

### 1. WM-811K Dataset

Used for supervised wafer-map defect classification with ResNet18.

The dataset contains wafer maps representing different semiconductor defect patterns.

**Dataset source:** [WM-811K Semiconductor Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm-811k-wafer-map)

### 2. MIIC Semiconductor Dataset

Used for PatchCore-based visual anomaly detection.

The training configuration uses 23,888 normal images to construct the PatchCore memory bank. The dataset also provides abnormal inspection images and associated annotation information for evaluation.

**Dataset source:** [MIIC Semiconductor Dataset](https://www.kaggle.com/datasets/navjotsingh987/miic-semiconductor-dataset)

Refer to the original dataset sources for licensing, attribution and usage conditions.

## Backend Architecture

The WaferAI backend is developed using FastAPI and PyTorch.

### Main Components

| Component | Responsibility |
|---|---|
| `app/main.py` | FastAPI application, application lifespan, model loading and CORS configuration |
| `app/api/routes/predict.py` | Single-image and batch prediction endpoints |
| `app/api/routes/model.py` | Model health, information and metrics endpoints |
| `app/api/routes/history.py` | Inspection history operations |
| `app/models/classifier.py` | Wafer-map classification model |
| `app/models/gradcam.py` | Grad-CAM heatmap generation |
| `app/database/` | SQLite persistence using SQLAlchemy |
| `backend/outputs/` | Generated inspection outputs |

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/health` | Backend health check |
| GET | `/api/v1/model/info` | Model information |
| GET | `/api/v1/model/metrics` | Available model metrics |
| POST | `/api/v1/predict` | Single-image prediction |
| POST | `/api/v1/batch-predict` | Batch image prediction |
| POST | `/api/v1/anomaly/predict` | PatchCore anomaly prediction |
| POST | `/api/v1/inspection/complete` | Combined inspection workflow |
| GET | `/api/v1/history` | Retrieve inspection history |
| DELETE | `/api/v1/history/{id}` | Delete an inspection record |
| DELETE | `/api/v1/history` | Clear inspection history |

API availability depends on the backend deployment and its configured routes.

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_WAFERAI_GITHUB_REPOSITORY_URL>
cd WaferAI-Semiconductor-Defect-Detection
```

### 2. Backend Setup

Create and activate a Python virtual environment.

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install backend dependencies:

```bash
cd backend
pip install -r requirements.txt
```

### 3. Configure Model Checkpoints

Ensure the required trained model checkpoints are available at the locations expected by the backend.

The application uses:

- Trained ResNet18 classifier checkpoint.
- Trained PatchCore checkpoint (`patchcore_trained.pt`).

The PatchCore checkpoint must be compatible with the model configuration used by the application.

Do not commit private credentials, access tokens or sensitive configuration files to GitHub.

### 4. Run the Backend

From the backend directory:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The backend is available locally at:

`http://127.0.0.1:8000`

FastAPI documentation:

`http://127.0.0.1:8000/docs`

### 5. Frontend Setup

Open a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

The Vite development server typically runs at:

`http://localhost:5173`

Ensure the frontend API configuration points to the running backend.

## Model Evaluation

The PatchCore model was evaluated using a documented MIIC test split containing:

- Total images: 833
- Normal images: 763
- Abnormal images: 70

### Recorded PatchCore Results

| Metric | Recorded Value |
|---|---:|
| Image AUROC | 0.9971 |
| Image Average Precision | 0.9865 |
| Image Recall | 0.9857 |
| Pixel AUROC | 0.9954 |
| Pixel Average Precision | 0.9976 |
| PRO | 0.9886 |
| Recorded Inference Time | 856.65 ms/image |

**Evaluation note:** These values are recorded evaluation results from the documented experiment. Certain image-level metrics, including accuracy, precision and F1-score, and certain pixel-level metrics, including F1-score and IoU, were withheld because the available recorded values were inconsistent. They should not be interpreted as independently recomputed results.

Independent held-out classifier metrics for ResNet18 are not claimed here.

## Explainable AI and Anomaly Visualization

WaferAI combines two complementary visual-analysis approaches:

- **Grad-CAM:** Highlights image regions contributing to ResNet18 classification predictions.
- **PatchCore Anomaly Maps:** Highlights potentially abnormal image regions based on deviations from learned normal features.

These visualizations help users interpret model outputs. They do not independently establish the physical cause or severity of a semiconductor defect.

## Innovation and Project Contribution

The primary contribution of WaferAI is the integration of supervised wafer-map classification and visual anomaly detection into a unified semiconductor inspection platform.

The project combines:

- Nine-class wafer-map classification using ResNet18.
- Visual explanations using Grad-CAM.
- Unsupervised anomaly detection using PatchCore.
- Pixel-level anomaly visualization.
- A FastAPI-based inference backend.
- A React-based interactive dashboard.
- SQLite-backed inspection history.
- Model information and performance reporting.

The contribution lies in the integration of established computer-vision methods into an accessible inspection workflow, rather than claiming that the underlying ResNet18 or PatchCore algorithms are newly invented.

## Future Improvements

- Evaluate ResNet18 on an independently maintained held-out test set.
- Improve anomaly localization and threshold calibration.
- Validate performance across additional semiconductor inspection datasets.
- Improve the consistency of combined classification and anomaly-detection decisions.
- Optimize inference latency and memory usage.
- Expand batch-inspection capabilities.
- Improve model monitoring and evaluation reporting.
- Evaluate robustness across different image acquisition conditions.
- Explore deployment configurations suitable for industrial inspection environments.

## Limitations

- Model predictions may be incorrect, particularly on images that differ from the training distribution.
- ResNet18 classification and PatchCore anomaly detection address different tasks and input modalities.
- Grad-CAM visualizations indicate influential image regions but do not prove the presence or physical cause of a defect.
- PatchCore anomaly scores depend on the learned normal-feature memory bank and the evaluation configuration.
- Recorded evaluation metrics should be interpreted in light of the documented metric-consistency limitations.
- Independent classifier evaluation results are not claimed where supporting evidence is unavailable.
- Inference time may vary depending on hardware, image preprocessing and runtime configuration.
- The application is a research and educational prototype and requires further independent evaluation before industrial use.

## Research and References

WaferAI builds on established research in convolutional neural networks, semiconductor wafer-map classification, visual anomaly detection and explainable artificial intelligence.

Relevant methodological foundations include:

- ResNet: Deep Residual Learning for Image Recognition.
- PatchCore: Towards Total Recall in Industrial Anomaly Detection.
- Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.
- WM-811K wafer-map classification research.
- MIIC semiconductor anomaly-detection dataset documentation.

Consult the original research publications and dataset sources for complete bibliographic information and attribution.

## Acknowledgements

We acknowledge the researchers and organizations who developed and made available the WM-811K and MIIC datasets, as well as the authors of ResNet, PatchCore, Grad-CAM and the open-source tools used in this project.

## Disclaimer

**For research and educational purposes only.**

WaferAI is an experimental AI-assisted semiconductor inspection prototype. Its predictions and anomaly visualizations may be incorrect and should not be treated as a substitute for validated industrial inspection procedures or qualified engineering review. Independent evaluation and validation are required before operational use.
