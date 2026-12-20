# PCOS-Vision XAI: PCOS Detection Using Lightweight MobileNetV2 & Explainable AI (Grad-CAM)

A PyTorch research and clinical decision-support project for detecting **Polycystic Ovary Syndrome (PCOS)** from ovarian ultrasound images using **MobileNetV2** and **Explainable AI (Grad-CAM, Grad-CAM++, and LayerCAM)**, complete with leak-free Kaggle dataset auditing, quantitative XAI faithfulness verification, multi-backbone benchmarking, ONNX export, and an interactive **Streamlit** application.

- **Architecture & Math Walkthrough:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Full Project Guide, Demo Script, Pros/Cons & Review:** [`docs/PROJECT_GUIDE_AND_REVIEW.md`](docs/PROJECT_GUIDE_AND_REVIEW.md)

---

## Key Features

- **Leak-Free Kaggle Dataset Auditing (`src/pcos_xai/data/audit.py`)**
  - Built for [`anaghachoudhari/pcos-detection-using-ultrasound-images`](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images).
  - Automatically catches and skips corrupted images, removes **SHA-256 exact duplicates**, and removes **64-bit dHash perceptual near-duplicates** across `train` and `test` splits.
- **Ultrasound Preprocessing (`src/pcos_xai/data/preprocessing.py`)**
  - LAB-space **CLAHE** contrast enhancement to highlight peripheral ovarian follicles + medical-safe spatial augmentations.
- **Lightweight MobileNetV2 + Two-Phase Transfer Learning (`src/pcos_xai/models/mobilenetv2.py`, `src/pcos_xai/training/trainer.py`)**
  - Phase 1 classifier head warmup + Phase 2 differential fine-tuning with Cosine Annealing LR, class weighting / Focal Loss, and early stopping.
  - Built-in profiler (`src/pcos_xai/models/profiling.py`) measuring parameter count, checkpoint MB, FLOPs/MACs (depthwise-aware), and CPU/GPU inference latency.
- **Explainable AI & Faithfulness (`src/pcos_xai/xai/`)**
  - Pure-PyTorch hook engine supporting **Grad-CAM**, **Grad-CAM++**, and **LayerCAM**, plus automatic high-activation **ROI bounding boxes**.
  - Quantitative **Deletion AUC**, **Insertion AUC**, and **Top-20% Confidence Drop** perturbation metrics.
- **Interactive Streamlit App (`app/streamlit_app.py`)**
  - Live single-scan diagnosis, probability gauge, side-by-side CAM comparison, live faithfulness perturbation check, batch triage CSV export, evaluation/threshold explorer, and printable **HTML/JSON diagnostic reports**.
- **Backbone Benchmarking & ONNX Export (`scripts/benchmark_models.py`, `scripts/export_onnx.py`)**
  - Compare `MobileNetV2` vs. `EfficientNet-B0`, `ResNet50`, and `DenseNet121` on accuracy, ROC-AUC, parameter count, and latency.

---

## Project Structure

```text
pcos-mobilenetv2-xai/
├── app/
│   └── streamlit_app.py          # Interactive clinical & research Streamlit dashboard
├── configs/
│   └── default.yaml              # Experiment configuration
├── docs/
│   ├── ARCHITECTURE.md           # Detailed architecture & XAI mathematical walkthrough
│   └── PROJECT_GUIDE_AND_REVIEW.md # Demo walkthrough, results, pros/cons & review
├── scripts/
│   ├── download_dataset.py       # Kaggle download / local archive sync + audit report
│   ├── generate_demo_data.py     # Synthetic ultrasound generator for offline smoke tests
│   ├── train.py                  # End-to-end training, evaluation, plots & XAI check
│   ├── evaluate.py               # Standalone checkpoint & XAI faithfulness evaluation
│   ├── benchmark_models.py       # MobileNetV2 vs ResNet50 / EfficientNet-B0 / DenseNet121
│   ├── infer.py                  # CLI inference + Grad-CAM + HTML/JSON report export
│   └── export_onnx.py            # ONNX export + onnxruntime parity check
├── src/pcos_xai/                 # Modular Python package
└── tests/                        # Pytest unit & end-to-end integration tests
```

---

## Quickstart

### 1. Activate Virtual Environment

```powershell
cd c:\Users\poppi\Desktop\Practice_work\pcos-mobilenetv2-xai
.\.venv\Scripts\Activate.ps1
```

### 2. Prepare the Kaggle Dataset

Option A — Download automatically via `kagglehub` (requires Kaggle credentials):
```powershell
python scripts/download_dataset.py --dest data/raw
```

Option B — Use an already downloaded Kaggle zip or extracted folder:
```powershell
python scripts/download_dataset.py --local-source "C:\path\to\archive.zip" --dest data/raw
```

Option C — Generate a synthetic demo dataset for immediate smoke-testing:
```powershell
python scripts/generate_demo_data.py --out-dir data/demo
```

### 3. Train MobileNetV2 & Run XAI Evaluation

```powershell
python scripts/train.py --data-dir data/raw --epochs 20 --output-dir outputs/mobilenetv2_pcos --export-onnx
```

### 4. Benchmark Lightweight MobileNetV2 Against Heavier Backbones

```powershell
python scripts/benchmark_models.py --data-dir data/raw --epochs 10 --output-dir outputs/benchmark
```

### 5. Launch the Interactive Streamlit Web App

```powershell
streamlit run app/streamlit_app.py
```

### 6. Run Single-Image / Batch CLI Inference

```powershell
python scripts/infer.py --checkpoint outputs/mobilenetv2_pcos/best_model.pt --input path\to\scan.jpg --method gradcam++ --faithfulness
```

### 7. Run Automated Tests

```powershell
pytest -v
```
