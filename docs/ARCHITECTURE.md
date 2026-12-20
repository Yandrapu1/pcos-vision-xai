# Architecture & Reference Implementation Walkthrough

## 1. End-to-End Pipeline Diagram

```mermaid
flowchart LR
    A[Kaggle PCOS Ultrasound Scans] --> B[Data Audit & Deduplication<br/>SHA256 + 64-bit dHash + Corrupt Check]
    B --> C[Stratified Leak-Free Splits<br/>Train / Val / Test]
    C --> D[LAB-Space CLAHE<br/>+ Ultrasound Augmentation]
    D --> E[MobileNetV2 Backbone<br/>Inverted Residuals + Depthwise Conv]
    E --> F[Adaptive Avg Pool + Dropout + Linear]
    F --> G[PCOS / Healthy Probability<br/>+ Youden Threshold Tuning]
    E --> H[Grad-CAM / Grad-CAM++ / LayerCAM<br/>Hook at features.18 7x7x1280]
    H --> I[Heatmap Overlay + ROI Boxes<br/>+ Deletion/Insertion Faithfulness]
    G --> J[Streamlit Clinical UI & HTML Report]
    I --> J
```

---

## 2. Why This Design Stands Out (M.Tech Research Highlights)

### A. Preventing Hidden Train/Test Leakage in the Kaggle Dataset
The Kaggle dataset (`anaghachoudhari/pcos-detection-using-ultrasound-images`) is widely used, but naive `ImageFolder` pipelines frequently suffer from two hidden flaws:
1. **Corrupted/unreadable images** that crash mid-epoch training.
2. **Exact and near-duplicate ultrasound frames** present across `train/` and `test/`, causing artificially inflated 99%+ test accuracy.

Our `src/pcos_xai/data/audit.py` module resolves both before splitting:
- Validates every image via `PIL.Image.verify()` + full pixel decode.
- Computes cryptographic **SHA-256** and **64-bit difference hash (dHash)** (Hamming distance $\le 4$) to deduplicate the pool before stratified splitting (`dedup_stratified` mode) or remove cross-split leaks from `train` (`original_with_val` mode).
- Exports `audit_report.json` documenting exact counts for transparent thesis reporting.

### B. Canonical Class Mapping (`notinfected = 0`, `infected = 1`)
Standard alphabetical `ImageFolder` assigns `infected -> 0` and `notinfected -> 1`, which inverts Sensitivity and Specificity if downstream metrics assume class `1` is positive. `PCOSUltrasoundDataset` enforces `CLASS_TO_IDX = {"notinfected": 0, "infected": 1}` consistently across training, evaluation, ONNX export, and Streamlit inference.

### C. Ultrasound CLAHE Enhancement
Ovarian ultrasound scans suffer from acoustic speckle and low contrast around peripheral follicles. Applying **CLAHE (Contrast Limited Adaptive Histogram Equalization)** exclusively to the **L (luminance) channel** in LAB color space sharpens follicle boundaries while avoiding global over-exposure.

### D. Lightweight MobileNetV2 & Two-Phase Fine-Tuning
- **Architecture:** `torchvision.models.mobilenet_v2` replaces standard $3 \times 3$ convolutions with **depthwise separable convolutions** and **inverted residual blocks with linear bottlenecks**.
- **Phase 1 (Head Warmup):** Freezes `features[0..18]` and optimizes only the `Dropout(0.3) + Linear(1280, 2)` head so random classifier gradients do not destabilize pretrained ImageNet filters.
- **Phase 2 (Differential Fine-Tuning):** Unfreezes top semantic blocks (`features[10..18]`) with a lower backbone learning rate (`1.5e-4`) and Cosine Annealing schedule, monitored with **early stopping on validation ROC-AUC**.
- **Deployment Readiness:** `src/pcos_xai/models/profiling.py` logs exact parameters, serialized size (MB), MACs/FLOPs (accounting for `groups` in depthwise convolutions), and latency; `src/pcos_xai/models/export.py` exports to **ONNX** and verifies `onnxruntime` numerical parity.

### E. Explainable AI: Grad-CAM, Grad-CAM++, LayerCAM & Faithfulness
Because PCOS manifests as **multiple scattered peripheral cysts** ("string-of-pearls" sign) rather than a single tumor mass, this codebase supports three complementary CAM formulations at `features.18` (`7 × 7 × 1280`):

1. **Grad-CAM:**
   $$\alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial y^c}{\partial A_{ij}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$
2. **Grad-CAM++** (captures multiple small follicles via second/third-order pixel gradient weights):
   $$\alpha_{ij}^{kc} = \frac{(\partial y^c / \partial A_{ij}^k)^2}{2(\partial y^c / \partial A_{ij}^k)^2 + \sum_{a,b} A_{ab}^k (\partial y^c / \partial A_{ij}^k)^3}$$
3. **LayerCAM** (spatial pixel-wise positive gradient weighting):
   $$L_{\text{LayerCAM}}^c = \text{ReLU}\!\left(\sum_k \text{ReLU}\!\left(\frac{\partial y^c}{\partial A^k}\right) \odot A^k\right)$$

Finally, `src/pcos_xai/xai/faithfulness.py` validates that the highlighted heatmaps are genuinely causal rather than cosmetic via **Deletion AUC** (lower = faster confidence drop when salient pixels are blurred) and **Insertion AUC** (higher = faster confidence recovery when salient pixels are revealed).
