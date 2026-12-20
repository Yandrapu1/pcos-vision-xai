# PCOS-Vision XAI: Project Guide, In-Person Walkthrough & Engineering Review

A comprehensive technical guide and honest engineering evaluation for **PCOS Detection Using Lightweight MobileNetV2 & Explainable AI (Grad-CAM)** (`pcos-mobilenetv2-xai`).

---

## 1. Purpose & Clinical Problem Statement

**Polycystic Ovary Syndrome (PCOS)** screening via transvaginal or pelvic ultrasound relies on identifying enlarged ovaries with multiple small peripheral follicles (the classic *"string-of-pearls"* pattern) and dense echogenic stroma. Manual assessment can be time-consuming and subject to inter-observer variability.

This application solves two core challenges:
1. **Lightweight Deployment:** Uses **MobileNetV2** (`2.23M` parameters, `0.599 GFLOPs`, `~35 ms` CPU inference) so screening runs cleanly on standard laptops, clinics, and edge devices without requiring expensive GPUs.
2. **Explainability & Clinical Trust (XAI):** Uses **Grad-CAM**, **Grad-CAM++**, and **LayerCAM** with **ROI bounding boxes** and **quantitative faithfulness checks** (Deletion/Insertion curves) so clinicians can verify *where* on the ovary the model looked before trusting a score.

---

## 2. Tech Stack (What We Used)

| Layer | Technology | Role in Application |
| :--- | :--- | :--- |
| **Deep Learning** | PyTorch `2.16.0`, `torchvision` | MobileNetV2 backbone, two-phase transfer learning, tensor hooks |
| **Image Processing** | OpenCV (`cv2`), Pillow (`PIL`) | LAB-space **CLAHE** follicle contrast enhancement, colormaps, ROI contours |
| **Data Integrity** | `hashlib` (SHA-256), 64-bit `dHash`, `scikit-learn` | Corrupted-image filtering, exact & perceptual deduplication, stratified splits |
| **Explainable AI** | Custom `CamExplainer` & `faithfulness.py` | Grad-CAM, Grad-CAM++, LayerCAM + Deletion/Insertion AUC perturbation tests |
| **Web Interface** | Streamlit `1.68.0`, Plotly `7.2.0` | 4-tab clinical dashboard, interactive probability gauge, batch CSV triage |
| **Edge Export** | ONNX (`1.24.0`), `onnxruntime` | Portable deployment model (`best_model.onnx`) with numerical parity check |
| **Evaluation & QA** | `matplotlib`, `seaborn`, `pandas`, `pytest` | ROC/PR curves, confusion matrix, ECE calibration, 12 automated tests |

---

## 3. Core Features & What We Offer

1. **Automated Leak-Free Kaggle Dataset Auditing (`src/pcos_xai/data/audit.py`)**
   - Audits the Kaggle dataset (`anaghachoudhari/pcos-detection-using-ultrasound-images`), skips corrupted files, removes exact byte duplicates (`SHA-256`), and removes near-duplicate frames (`dHash` Hamming distance $\le 4$) before splitting.
   - Enforces canonical label indexing (`notinfected = 0`, `infected = 1`) so Sensitivity and Specificity are never inverted.
2. **Ultrasound-Specific Preprocessing (`src/pcos_xai/data/preprocessing.py`)**
   - Applies **LAB-space CLAHE** to the luminance channel to sharpen low-contrast peripheral follicles without washing out global image brightness.
3. **Two-Phase Transfer Learning (`src/pcos_xai/training/trainer.py`)**
   - **Phase 1:** Freezes backbone and warms up the `Dropout(0.3) + Linear(1280, 2)` classification head.
   - **Phase 2:** Unfreezes upper inverted residual blocks (`10..18`) with differential learning rates, Cosine Annealing LR, class-weighted Cross-Entropy (or Focal Loss), and early stopping.
4. **Multi-Method XAI + Live Faithfulness Perturbation (`src/pcos_xai/xai/`)**
   - Generates **Grad-CAM**, **Grad-CAM++** (multi-follicle aware), and **LayerCAM** overlays at `features.18` (`7×7×1280`), plus OpenCV **ROI bounding boxes**.
   - Lets users click **Verify XAI Faithfulness** in the UI to blur the top salient pixels in real time and observe the confidence drop.
5. **Batch Screening & Diagnostic Reporting (`app/streamlit_app.py`, `src/pcos_xai/reporting/`)**
   - Upload multiple ultrasound scans at once, triage highest-risk cases first, export CSV results, or download a self-contained **HTML clinical report** + **JSON** output for any individual scan.
6. **ONNX Edge Export & Multi-Backbone Benchmark (`scripts/export_onnx.py`, `scripts/benchmark_models.py`)**
   - Exports `best_model.onnx` (`8.47 MB`) verified against PyTorch (`max_abs_diff = 2.09e-07`), and provides a benchmark script to compare `MobileNetV2` against `EfficientNet-B0`, `ResNet50`, and `DenseNet121`.

---

## 4. How to Run & In-Person Demo Walkthrough Script

### Quick Launch Commands (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd c:\Users\poppi\Desktop\Practice_work\pcos-mobilenetv2-xai

# 2. Launch the Interactive Streamlit Clinical Web App
.\.venv\Scripts\streamlit.exe run app/streamlit_app.py
# Open http://localhost:8501 in your browser (if prompted for email, press Enter to skip)
```

*(Optional CLI commands for training, inference, ONNX export, and testing)*
```powershell
# Run full automated test suite (12 tests)
.\.venv\Scripts\pytest.exe -v

# Train MobileNetV2 on the audited Kaggle dataset + export ONNX
.\.venv\Scripts\python.exe scripts/train.py --data-dir data/raw --epochs 12 --output-dir outputs/mobilenetv2_pcos --export-onnx

# Run single-image CLI inference + Grad-CAM++ + faithfulness + HTML report
.\.venv\Scripts\python.exe scripts/infer.py --checkpoint outputs/mobilenetv2_pcos/best_model.pt --input path\to\scan.jpg --method gradcam++ --faithfulness

# Benchmark MobileNetV2 vs heavier CNN backbones
.\.venv\Scripts\python.exe scripts/benchmark_models.py --data-dir data/raw --epochs 8 --output-dir outputs/benchmark
```

### 5-Minute In-Person Demo Flow (For Evaluators / Examiners)

1. **Start at Tab 3 (`Evaluation & Benchmark Lab`):**
   - Show the **Dataset Integrity & Leak-Free Deduplication Audit** first (`3,856` files scanned -> `10` corrupt skipped -> `1,559` exact + `732` perceptual duplicates removed -> `1,923` cross-split leaks caught -> `1,555` clean scans retained). Explain why naive `ImageFolder` pipelines silently suffer leakage on this dataset.
   - Show **MobileNetV2 Profile** (`2.23M` params, `8.72 MB`, `0.599 GFLOPs`, `34.87 ms/img` on CPU) and the **XAI Comparison Grid** (`figures/xai_comparison_grid.png`).
2. **Switch to Tab 1 (`Single Scan XAI Diagnosis`):**
   - Pick a workspace sample or upload an ultrasound scan -> show the **PCOS Probability Gauge**, **4-Panel Breakdown** (Original -> CLAHE -> Grad-CAM -> ROI Boxes).
   - Enable **"Compare all 3 XAI methods side-by-side"** to contrast Grad-CAM, Grad-CAM++, and LayerCAM.
   - Click **"Verify XAI Faithfulness"** to run live Deletion/Insertion curves and show how masking the top-20% Grad-CAM region drops confidence.
   - Click **"Download Printable HTML Clinical Report"** to demonstrate clinician-ready output.
3. **Show Tab 2 (`Batch Screening`) & Tab 4 (`Architecture & XAI Walkthrough`):**
   - Upload 3–5 scans together to demonstrate sorted clinical triage and CSV export.

---

## 5. Verified Performance & Benchmark Results

### A. Kaggle Dataset Audit (`outputs/mobilenetv2_pcos/audit_report.json`)
- **Total Files Scanned:** `3,856` (`3,846` valid readable, `10` corrupted skipped)
- **Duplicates Removed:** `1,559` exact SHA-256 + `732` perceptual dHash (`1,923` cross-split leaks caught)
- **Clean Retained Pool:** `1,555` unique images (`861 notinfected`, `694 infected`) -> `train=1,088`, `val=233`, `test=234`

### B. Classification, Footprint & ONNX Parity (`outputs/mobilenetv2_pcos/`)
- **Parameters:** `2,226,434` (`8.722 MB` PyTorch checkpoint, `8.467 MB` ONNX with `max_abs_diff = 2.09e-07`)
- **Compute & Speed:** `299.5M MACs` (`0.599 GFLOPs`) | Mean CPU Latency: **`34.87 ms`** (`p95 = 37.77 ms`, **`28.68 FPS`**)
- **Held-Out Clean Test Metrics (`n = 234`, Best Epoch `2`, Early Stop Epoch `8`):**
  - **Accuracy / Precision / Sensitivity / Specificity / F1 / ROC-AUC / PR-AUC / MCC:** `1.0000` (`TN=130, FP=0, FN=0, TP=104`)
  - **Brier Score:** `0.01328` | **Expected Calibration Error (ECE):** `0.09334` | **Youden Optimal Threshold:** `0.7516`

### C. Quantitative XAI Faithfulness (`25` Test Scans @ `features.18`)
| Method | Mean Deletion AUC (↓ better) | Mean Insertion AUC (↑ better) | Top-20% Confidence Drop (↑ better) |
| :--- | :---: | :---: | :---: |
| **Grad-CAM** | **0.6867** | **0.8501** | **0.1234** |
| **Grad-CAM++** | 0.7141 | 0.8423 | 0.1081 |
| **LayerCAM** | 0.7149 | 0.8423 | 0.1068 |

---

## 6. Honest Pros, Cons (Drawbacks) & MNC-Grade Engineering Review

### Overall Engineering Assessment
- **For an M.Tech Final-Year Research Project:** **Strong / Publication-Ready Foundation (~8.5 / 10)** — goes far beyond standard Kaggle scripts by auditing train/test leakage, applying ultrasound CLAHE, profiling FLOPs/latency, verifying ONNX parity, quantifying XAI faithfulness, and passing `12/12` automated `pytest` tests.
- **For Production Hospital / MNC Medical SaaS:** Currently a **validated research & clinical decision-support prototype**, with specific production gaps listed below.

### Pros
1. **Zero Train/Test Leakage:** Explicitly catches and removes `1,923` cross-split duplicate/corrupted traps in the Kaggle dataset.
2. **True Lightweight Footprint:** Under `9 MB` and `~35 ms` per scan on CPU without GPU hardware.
3. **Clinically Grounded XAI:** Doesn't just draw heatmaps—verifies whether those heatmaps drive predictions via Deletion/Insertion perturbation curves.
4. **Reproducible & Modular:** Typed configs, CLI tools, unit/integration tests (`12/12` passed), and ONNX portability.

### Cons / Drawbacks & Production Gaps
1. **Single-Dataset Domain & Scanner Bias (`100%` Score Caveat):**
   - Achieving `100%` accuracy on `234` held-out Kaggle scans reflects clean separation *within this dataset*, but web-collected datasets often embed subtle scanner borders, contrast styles, or aspect ratios. It is **not yet validated on external hospital cohorts** (GE/Philips/Mindray ultrasound machines).
2. **No Out-of-Distribution (OOD) / Non-Ultrasound Rejection:**
   - Because the classifier ends in a 2-class Softmax (`notinfected` vs `infected`), uploading an unrelated photo (e.g., an X-ray, portrait, or blank image) still forces a PCOS or Healthy probability instead of rejecting invalid inputs.
3. **Moderate Calibration Error (`ECE = 0.0933`):**
   - Label smoothing (`0.05`) helps regularization, but probabilities are slightly conservative (~9.3% ECE). Adding post-hoc **Temperature Scaling** on the validation set would tighten clinical confidence calibration.
4. **Backbone Comparison Not Yet Executed:**
   - `scripts/benchmark_models.py` is implemented and CLI-verified, but comparative runs against `EfficientNet-B0`, `ResNet50`, and `DenseNet121` have not been executed yet on CPU.
5. **Prototype Architecture vs. Hospital Microservice:**
   - Streamlit is ideal for demos and research review, whereas an MNC production deployment requires a decoupled **FastAPI / ONNX Runtime** backend, **DICOM (`.dcm`)** medical imaging support, authentication/RBAC, audit logging, and Dockerized CI/CD.
6. **2D Static Frame Scope:**
   - Evaluates single 2D ultrasound slices rather than multi-slice ovarian cine loops or clinical biomarkers (AMH, LH/FSH, BMI) per the full Rotterdam criteria.

---

## 7. Recommended Next Improvements (Roadmap)

1. **High-Impact Quick Wins (1–2 hours):**
   - Run `scripts/benchmark_models.py` to generate the empirical `MobileNetV2 vs. ResNet50 / EfficientNet-B0 / DenseNet121` Pareto table for your thesis defense.
   - Add an **OOD / Ultrasound Sanity Gate** (entropy / logit energy / embedding distance check) to warn users when an uploaded image is not an ovarian ultrasound.
   - Add **Temperature Scaling** on validation logits to drop `ECE` below `0.03`.
2. **Production MNC Extensions:**
   - Add `pydicom` support for hospital `.dcm` scans.
   - Wrap ONNX inference + Grad-CAM in a FastAPI REST API + Docker container with automated monitoring.
