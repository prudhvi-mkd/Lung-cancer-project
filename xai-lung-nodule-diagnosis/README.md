# XAI-Enabled CNN Framework for Automated Lung Nodule Diagnosis
### Final Year B.E. Computer Science Project

> Binary classification of lung nodules (Benign / Malignant) from CT slices using ResNet50 transfer learning with Grad-CAM explainability and a Streamlit web interface.

---

## Project Structure

```
xai-lung-nodule-diagnosis/
├── data/                          # (empty) reserved for additional data
├── src/
│   ├── utils/
│   │   ├── config.py              # All hyperparameters & paths
│   │   └── logger.py              # Logging utility
│   ├── preprocessing/
│   │   ├── data_loader.py         # Dataset walker, label logic, splits
│   │   └── augmentation.py        # Keras Sequence with augmentation
│   ├── models/
│   │   ├── resnet_model.py        # ResNet50 model builder
│   │   └── train.py               # Training script
│   ├── explainability/
│   │   └── gradcam.py             # Grad-CAM implementation
│   ├── evaluation/
│   │   └── evaluate.py            # Confusion matrix, ROC, reports
│   └── inference/
│       └── predict.py             # Single-image inference pipeline
├── app/
│   └── streamlit_app.py           # Streamlit web UI
├── models/                        # Saved model weights (best_model.h5)
├── outputs/                       # Plots, reports, Grad-CAM images
├── requirements.txt
└── README.md
```

---

## Dataset

**Source**: LIDC-IDRI (Kaggle preprocessed version)

**Location**: `Desktop/Lung cancer project/LIDC-IDRI-slices/`

**Structure**:
```
LIDC-IDRI-slices/
    LIDC-IDRI-XXXX/          ← patient folder
        nodule-N/            ← nodule folder
            images/          ← CT slices (slice-0.png, slice-1.png, …)
            mask-0/          ← radiologist annotations (not used for training)
            mask-1/
            mask-2/
            mask-3/
```

**Label Convention**:
| Malignancy Rating | Class |
|:-:|:-:|
| 1 – 3 | **Benign** (label = 0) |
| 4 – 5 | **Malignant** (label = 1) |

Labels are derived from:
1. `metadata.csv` in the dataset root (if present)
2. Numeric suffix in the nodule folder name (fallback)

---

## Setup & Installation

### Prerequisites
- Python 3.9 – 3.11
- Windows (Intel i5 / 8 GB RAM — CPU only, no GPU required)

### 1. Create a Virtual Environment
```powershell
cd "c:\Users\malle\Desktop\Lung cancer project\xai-lung-nodule-diagnosis"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note**: TensorFlow 2.12–2.15 runs on CPU without a GPU. First install may take 5–10 minutes.

---

## Running the Project

### Step 1 — Verify Dataset Loading (Optional Smoke Test)
```powershell
python -c "
import sys; sys.path.insert(0, '.')
from src.preprocessing.data_loader import build_dataset
imgs, labels = build_dataset()
print(f'Loaded {len(imgs)} samples | Benign: {labels.count(0)} | Malignant: {labels.count(1)}')
"
```

### Step 2 — Train the Model
```powershell
python src/models/train.py
```

**Options**:
```powershell
python src/models/train.py --epochs 30 --batch-size 16
python src/models/train.py --smoke-test       # Quick 2-epoch test with 40 samples
```

Training outputs:
- `models/best_model.h5`          — best checkpoint (by val AUC)
- `outputs/training_log.csv`      — per-epoch metrics
- `outputs/history.pkl`           — history dict for plotting
- `outputs/test_split.pkl`        — saved test set for evaluation

### Step 3 — Evaluate the Model
```powershell
python src/evaluation/evaluate.py
```

Generates in `outputs/`:
- `confusion_matrix.png`
- `roc_curve.png`
- `accuracy_loss_curves.png`
- `classification_report.txt`
- `gradcam_*.png` — sample Grad-CAM overlays

### Step 4 — Launch the Web Application
```powershell
streamlit run app/streamlit_app.py
```

Open your browser at: **http://localhost:8501**

---

## Architecture

```
Input CT Slice (224×224×3)
        ↓
  ResNet50 Encoder (frozen, ImageNet weights)
        ↓
  GlobalAveragePooling2D
        ↓
  Dense(256, ReLU)
        ↓
  Dropout(0.5)
        ↓
  Dense(1, Sigmoid)  →  P(Malignant)
```

| Component | Value |
|---|---|
| Base Model | ResNet50 (ImageNet) |
| Input Size | 224 × 224 × 3 |
| Optimizer | Adam (lr=1e-4) |
| Loss | Binary Cross-Entropy |
| Metrics | Accuracy, Precision, Recall, AUC |
| Batch Size | 16 |
| Max Epochs | 25 (EarlyStopping patience=7) |

---

## Explainable AI — Grad-CAM

Grad-CAM is applied to ResNet50's last convolutional layer (`conv5_block3_out`).

It computes the gradient of the class score with respect to the feature maps,
global-average-pools them into importance weights, and produces a spatial heatmap
showing **which regions of the CT slice influenced the prediction**.

The heatmap is overlaid on the original image using a jet colormap:
- 🔴 **Red / Yellow** = high importance (model focus area)
- 🔵 **Blue / Green** = low importance

---

## Streamlit Web UI

| Feature | Description |
|---|---|
| Upload | PNG / JPG CT slice |
| Prediction | BENIGN or MALIGNANT |
| Confidence | % probability score + visual bar |
| Grad-CAM | Heatmap overlay alongside original |
| Report | PDF download with images & findings |

Theme: strict **black (#000000) & white (#FFFFFF)** — no colour UI elements.

---

## Performance Notes (8 GB RAM, Intel i5, CPU Only)

- Training: ~2–5 min / epoch for the full LIDC-IDRI dataset
- Inference: < 1 second per CT slice
- Memory: peak ~3 GB during training (batch=16, frozen base)
- No GPU required — TensorFlow runs on CPU via `tensorflow` package

---

## Academic References

1. Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
2. Armato et al. (2011). *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI)*. Medical Physics.
3. He et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.

---

*This project is developed for academic purposes — Final Year B.E. Computer Science.*
