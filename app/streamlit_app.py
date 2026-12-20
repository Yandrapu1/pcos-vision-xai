"""PCOS-Vision XAI: Interactive Clinical & Research Streamlit Application."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="PCOS-Vision XAI | MobileNetV2 + Grad-CAM",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="auto",
)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pcos_xai.config import resolve_device  # noqa: E402
from pcos_xai.data.audit import IMAGE_EXTENSIONS, normalize_class_name  # noqa: E402
from pcos_xai.data.preprocessing import CLAHETransform, build_transforms  # noqa: E402
from pcos_xai.evaluation.metrics import compute_binary_metrics  # noqa: E402
from pcos_xai.reporting.clinical_report import build_clinical_report_html  # noqa: E402
from pcos_xai.training.trainer import load_checkpoint  # noqa: E402
from pcos_xai.xai.faithfulness import evaluate_single_faithfulness  # noqa: E402
from pcos_xai.xai.gradcam import CamExplainer  # noqa: E402

CUSTOM_CSS = """
<style>
[data-testid="stMainBlockContainer"], .block-container {
    padding-top: 4.25rem !important;
    padding-bottom: 2.2rem !important;
}
[data-testid="stMetricValue"] {
    font-size: clamp(1.25rem, 1.75vw, 1.75rem) !important;
}
.hero-banner {
    background: linear-gradient(120deg, #0f172a 0%, #0c4a6e 55%, #134e4a 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 16px 22px;
    margin-bottom: 18px;
}
.hero-title {
    font-size: clamp(1.25rem, 1.9vw, 1.55rem);
    font-weight: 800;
    color: #f8fafc;
    margin: 0;
    line-height: 1.25;
}
.hero-subtitle {
    color: #bae6fd;
    font-size: 0.94rem;
    margin-top: 6px;
    margin-bottom: 0;
    line-height: 1.45;
}
.status-pill-pos {
    display: block;
    box-sizing: border-box;
    width: 100%;
    text-align: center;
    background: rgba(239, 68, 68, 0.16);
    border: 1px solid #ef4444;
    color: #fca5a5;
    padding: 8px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.90rem;
    margin-top: 6px;
}
.status-pill-neg {
    display: block;
    box-sizing: border-box;
    width: 100%;
    text-align: center;
    background: rgba(34, 197, 94, 0.16);
    border: 1px solid #22c55e;
    color: #86efac;
    padding: 8px 12px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.90rem;
    margin-top: 6px;
}
.disclaimer-box {
    background: rgba(245, 158, 11, 0.10);
    border-left: 4px solid #f59e0b;
    padding: 12px 16px;
    border-radius: 8px;
    font-size: 0.86rem;
    color: #fde68a;
    margin-top: 16px;
    line-height: 1.45;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def discover_checkpoints() -> list[Path]:
    outputs_dir = PROJECT_ROOT / "outputs"
    if not outputs_dir.exists():
        return []
    return sorted(outputs_dir.rglob("best_model.pt"))


def _is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


@st.cache_data(show_spinner=False)
def discover_sample_images(per_class: int = 6) -> list[tuple[str, str]]:
    """Return balanced, verified (label, path_str) pairs across PCOS and Healthy scans."""
    grouped: dict[str, list[Path]] = {"infected": [], "notinfected": []}
    search_roots = [
        PROJECT_ROOT / "data" / "raw" / "data" / "test",
        PROJECT_ROOT / "data" / "raw" / "test",
        PROJECT_ROOT / "data" / "raw",
        PROJECT_ROOT / "data" / "demo" / "test",
        PROJECT_ROOT / "data" / "demo",
    ]

    for base in search_roots:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            cls_name = normalize_class_name(p.parent.name)
            if cls_name is None or len(grouped[cls_name]) >= per_class:
                continue
            if _is_valid_image(p):
                grouped[cls_name].append(p)
            if all(len(v) >= per_class for v in grouped.values()):
                break
        if all(len(v) >= per_class for v in grouped.values()):
            break

    samples: list[tuple[str, str]] = []
    for p in grouped["infected"]:
        samples.append((f"[PCOS] {p.name}", str(p)))
    for p in grouped["notinfected"]:
        samples.append((f"[Healthy] {p.name}", str(p)))
    return samples


@st.cache_resource(show_spinner="Loading MobileNetV2 checkpoint...")
def cached_load_checkpoint(ckpt_path_str: str):
    device = resolve_device("auto")
    model, ckpt = load_checkpoint(ckpt_path_str, device=device)
    return model, ckpt, str(device)


def read_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def safe_open_rgb(file_or_path) -> Image.Image | None:
    try:
        with Image.open(file_or_path) as im:
            rgb = im.convert("RGB")
            rgb.load()
        return rgb
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def make_probability_gauge(p_pcos: float, threshold: float) -> go.Figure:
    color = "#ef4444" if p_pcos >= threshold else "#10b981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(p_pcos * 100.0, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": "PCOS Probability", "font": {"size": 14, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "dtick": 20, "tickcolor": "#94a3b8", "tickfont": {"size": 11}},
                "bar": {"color": color},
                "bgcolor": "#1e293b",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#facc15", "width": 3},
                    "thickness": 0.80,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=34, r=34, t=44, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
    )
    return fig


def make_faithfulness_plotly(faith) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=faith.fractions,
            y=faith.deletion_probs,
            mode="lines+markers",
            name=f"Deletion (AUC={faith.deletion_auc:.3f})",
            line=dict(color="#ef4444", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=faith.fractions,
            y=faith.insertion_probs,
            mode="lines+markers",
            name=f"Insertion (AUC={faith.insertion_auc:.3f})",
            line=dict(color="#22c55e", width=3),
        )
    )
    fig.update_layout(
        title="Quantitative XAI Faithfulness (Perturbation Curves)",
        xaxis_title="Fraction of Top Grad-CAM Pixels Masked / Revealed",
        yaxis_title="Target Class Confidence",
        yaxis=dict(range=[0, 1.04]),
        height=310,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.65)",
        font={"color": "#f1f5f9"},
        margin=dict(l=20, r=20, t=48, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def prepare_scan_inputs(pil_img: Image.Image, image_size: int, use_clahe: bool, clip_limit: float, grid_size: int):
    orig_rgb_pil = pil_img.convert("RGB")
    orig_resized = orig_rgb_pil.resize((image_size, image_size))
    orig_rgb = np.asarray(orig_resized)
    clahe = CLAHETransform(clip_limit=clip_limit, grid_size=grid_size)
    enh_rgb = np.asarray(clahe(orig_resized)) if use_clahe else orig_rgb
    _, eval_tf = build_transforms(
        image_size=image_size,
        use_clahe=use_clahe,
        clahe_clip_limit=clip_limit,
        clahe_grid_size=grid_size,
    )
    tensor = eval_tf(orig_rgb_pil)
    return orig_rgb, enh_rgb, tensor


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-title">PCOS-Vision XAI &mdash; Lightweight MobileNetV2 + Grad-CAM Screening</div>
          <p class="hero-subtitle">
            Ovarian ultrasound classification with leak-free dataset auditing, CLAHE contrast enhancement,
            Grad-CAM / Grad-CAM++ / LayerCAM explainability, and quantitative perturbation verification.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    render_hero()

    checkpoints = discover_checkpoints()
    with st.sidebar:
        st.header("Model & XAI Controls")
        if checkpoints:
            ckpt_labels = [p.parent.name for p in checkpoints]
            selected_idx = st.selectbox(
                "Trained Run",
                range(len(checkpoints)),
                format_func=lambda i: ckpt_labels[i],
            )
            ckpt_path = checkpoints[selected_idx]
        else:
            custom_ckpt = st.text_input("Checkpoint path (.pt)", value="outputs/mobilenetv2_pcos/best_model.pt")
            ckpt_path = PROJECT_ROOT / custom_ckpt

        cam_method = st.selectbox("XAI Attribution Method", ["gradcam", "gradcam++", "layercam"], index=0)
        compare_all_cams = st.checkbox("Compare all 3 XAI methods side-by-side", value=False)
        colormap = st.selectbox("Heatmap Colormap", ["jet", "turbo", "inferno", "viridis"], index=0)
        alpha = st.slider("Heatmap Overlay Opacity", 0.15, 0.85, 0.45, 0.05)
        roi_threshold = st.slider("ROI Bounding Box Threshold", 0.35, 0.85, 0.60, 0.05)
        threshold = st.slider("PCOS Decision Threshold", 0.10, 0.90, 0.50, 0.02)

    if not ckpt_path.exists():
        st.warning(
            f"No trained checkpoint found at `{ckpt_path}`. Train a model first using:\n\n"
            "```powershell\n"
            "python scripts/generate_demo_data.py --out-dir data/demo\n"
            "python scripts/train.py --data-dir data/demo --epochs 5 --output-dir outputs/demo_run\n"
            "```\n"
            "or point `--data-dir` to your Kaggle PCOS dataset folder."
        )
        return

    model, ckpt, active_device = cached_load_checkpoint(str(ckpt_path))
    run_dir = ckpt_path.parent
    cfg_dict = ckpt.get("config", {})
    data_cfg = cfg_dict.get("data", {})
    xai_cfg = cfg_dict.get("xai", {})
    model_profile = ckpt.get("metadata", {}).get("model_profile") or read_json_if_exists(run_dir / "model_profile.json")
    eval_summary = read_json_if_exists(run_dir / "evaluation_summary.json")

    image_size = int(data_cfg.get("image_size", 224))
    default_clahe = bool(data_cfg.get("use_clahe", True))
    clip_limit = float(data_cfg.get("clahe_clip_limit", 2.0))
    grid_size = int(data_cfg.get("clahe_grid_size", 8))
    default_layer = str(xai_cfg.get("target_layer", "features.18"))
    backbone_name = str(cfg_dict.get("model", {}).get("backbone", "mobilenet_v2")).lower()

    with st.sidebar:
        use_clahe = st.checkbox("Apply CLAHE Ultrasound Enhancement", value=default_clahe)
        if backbone_name == "mobilenet_v2":
            layer_choices = ["features.18", "features.16", "features.14"]
            if default_layer not in layer_choices:
                layer_choices.insert(0, default_layer)
            target_layer = st.selectbox("Grad-CAM Target Layer", layer_choices, index=layer_choices.index(default_layer))
        else:
            fallback_layer = getattr(model, "default_target_layer", default_layer)
            target_layer = st.selectbox("Grad-CAM Target Layer", [fallback_layer], index=0)

        if eval_summary and "youden_optimal_threshold" in eval_summary:
            st.caption(f"Recommended Youden Optimal Threshold: `{eval_summary['youden_optimal_threshold']:.4f}`")
        if model_profile:
            st.divider()
            st.markdown("**Loaded Backbone Profile**")
            st.caption(
                f"Backbone: `{model_profile.get('backbone')}` | "
                f"Params: `{model_profile.get('total_params', 0):,}` | "
                f"Size: `{model_profile.get('serialized_size_mb')} MB` | "
                f"Device: `{active_device}`"
            )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Single Scan XAI Diagnosis",
            "Batch Screening",
            "Evaluation & Benchmark Lab",
            "Architecture & XAI Walkthrough",
        ]
    )

    with tab1:
        col_input_a, col_input_b = st.columns([1.6, 1.0])
        with col_input_a:
            uploaded = st.file_uploader(
                "Upload Ovarian Ultrasound Scan",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
            )
        with col_input_b:
            sample_pairs = discover_sample_images(per_class=6)
            sample_choice = None
            if sample_pairs:
                labels = ["None (Use uploaded file)"] + [lbl for lbl, _ in sample_pairs]
                picked = st.selectbox("Or select a verified test sample", labels)
                if picked != labels[0]:
                    idx = labels.index(picked) - 1
                    sample_choice = Path(sample_pairs[idx][1])

        active_pil = None
        active_name = "ultrasound_scan.png"
        load_error = False
        if uploaded is not None:
            active_pil = safe_open_rgb(uploaded)
            active_name = uploaded.name
            if active_pil is None:
                st.error(f"Could not decode uploaded file `{uploaded.name}` as a valid image.")
                load_error = True
        elif sample_choice is not None and sample_choice.exists():
            active_pil = safe_open_rgb(sample_choice)
            active_name = sample_choice.name
            if active_pil is None:
                st.error(f"Could not decode sample image `{sample_choice.name}`.")
                load_error = True

        if active_pil is None and not load_error:
            st.info(
                "Upload an ovarian ultrasound scan or select a verified `[PCOS]` / `[Healthy]` sample from the dropdown "
                "to inspect MobileNetV2 predictions and Grad-CAM heatmaps."
            )
        elif active_pil is not None:
            orig_rgb, enh_rgb, tensor = prepare_scan_inputs(active_pil, image_size, use_clahe, clip_limit, grid_size)
            explainer = CamExplainer(model, target_layer=target_layer, method=cam_method)

            t0 = time.perf_counter()
            cam_res = explainer.explain(
                tensor,
                original_rgb=orig_rgb,
                method=cam_method,
                alpha=alpha,
                colormap=colormap,
                roi_threshold=roi_threshold,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0

            p_pcos = cam_res.probabilities.get("infected", 0.0)
            is_pos = p_pcos >= threshold

            top_left, top_right = st.columns([1.05, 1.95])
            with top_left:
                with st.container(border=True):
                    st.plotly_chart(make_probability_gauge(p_pcos, threshold), width="stretch")
                    pill_cls = "status-pill-pos" if is_pos else "status-pill-neg"
                    pill_txt = "PCOS DETECTED" if is_pos else "HEALTHY (NON-PCOS)"
                    st.markdown(f"<div class='{pill_cls}'>{pill_txt}</div>", unsafe_allow_html=True)

            with top_right:
                with st.container(border=True):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("PCOS Prob.", f"{p_pcos * 100:.1f}%")
                    m2.metric("Healthy Prob.", f"{(1.0 - p_pcos) * 100:.1f}%")
                    m3.metric("ROI Area", f"{cam_res.high_activation_area_pct:.1f}%")
                    m4.metric("Infer Time", f"{infer_ms:.1f} ms")
                    st.caption(
                        f"Scan: `{active_name}` | Layer: `{cam_res.target_layer}` | "
                        f"Focal ROIs: `{len(cam_res.roi_boxes)}` | Threshold: `{threshold:.2f}`"
                    )
                    st.info(
                        f"**XAI Summary ({cam_method.upper()}):** Model focused on **{len(cam_res.roi_boxes)}** "
                        f"focal region(s) covering **{cam_res.high_activation_area_pct:.1f}%** of the scan at `{cam_res.target_layer}`."
                    )

                    run_faith = st.button(
                        "Verify XAI Faithfulness (Deletion / Insertion Perturbation Test)",
                        width="stretch",
                    )
                    faith_dict = None
                    if run_faith:
                        with st.spinner("Running quantitative perturbation check..."):
                            faith_res = evaluate_single_faithfulness(
                                model=model,
                                explainer=explainer,
                                input_tensor=tensor,
                                method=cam_method,
                                steps=10,
                            )
                            faith_dict = faith_res.to_dict()
                        st.success(
                            f"Top-20% salient mask caused confidence drop of **{faith_res.confidence_drop_at_20pct:.3f}** "
                            f"(Deletion AUC: `{faith_res.deletion_auc:.3f}`, Insertion AUC: `{faith_res.insertion_auc:.3f}`)."
                        )
                        st.plotly_chart(make_faithfulness_plotly(faith_res), width="stretch")

            st.subheader("Visual Explainability Breakdown")
            c1, c2, c3, c4 = st.columns(4)
            c1.image(orig_rgb, caption="1. Original Ultrasound", width="stretch")
            c2.image(enh_rgb, caption="2. CLAHE Enhanced" if use_clahe else "2. Preprocessed (No CLAHE)", width="stretch")
            c3.image(cam_res.overlay_rgb, caption=f"3. {cam_method.upper()} Heatmap", width="stretch")
            c4.image(cam_res.roi_overlay_rgb, caption="4. High-Salience ROI Boxes", width="stretch")

            if compare_all_cams:
                st.subheader("Multi-Method XAI Comparison (Grad-CAM vs. Grad-CAM++ vs. LayerCAM)")
                res_gc = explainer.explain(tensor, orig_rgb, method="gradcam", alpha=alpha, colormap=colormap, roi_threshold=roi_threshold)
                res_gcpp = explainer.explain(tensor, orig_rgb, method="gradcam++", alpha=alpha, colormap=colormap, roi_threshold=roi_threshold)
                res_lcam = explainer.explain(tensor, orig_rgb, method="layercam", alpha=alpha, colormap=colormap, roi_threshold=roi_threshold)
                x1, x2, x3 = st.columns(3)
                x1.image(res_gc.overlay_rgb, caption="Grad-CAM (Global Gradient Mean)", width="stretch")
                x2.image(res_gcpp.overlay_rgb, caption="Grad-CAM++ (Multi-Follicle Aware)", width="stretch")
                x3.image(res_lcam.overlay_rgb, caption="LayerCAM (Spatial Pixel-Wise)", width="stretch")

            dl1, dl2 = st.columns(2)
            html_report = build_clinical_report_html(
                sample_name=active_name,
                original_rgb=orig_rgb,
                enhanced_rgb=enh_rgb,
                cam_result=cam_res,
                threshold=threshold,
                faithfulness_summary=faith_dict,
                model_profile=model_profile,
            )
            dl1.download_button(
                "Download Printable HTML Clinical Report",
                data=html_report,
                file_name=f"{Path(active_name).stem}_pcos_xai_report.html",
                mime="text/html",
                width="stretch",
            )
            json_report = json.dumps(
                {
                    "sample_name": active_name,
                    "pcos_probability": p_pcos,
                    "prediction": "infected" if is_pos else "notinfected",
                    "threshold": threshold,
                    "xai_method": cam_method,
                    "roi_boxes": cam_res.roi_boxes,
                    "high_activation_area_pct": cam_res.high_activation_area_pct,
                },
                indent=2,
            )
            dl2.download_button(
                "Download Structured JSON Result",
                data=json_report,
                file_name=f"{Path(active_name).stem}_pcos_xai.json",
                mime="application/json",
                width="stretch",
            )

            st.markdown(
                '<div class="disclaimer-box"><strong>Research Disclaimer:</strong> This AI screening tool is built for academic '
                'and clinical decision-support research only and does not replace qualified medical diagnosis.</div>',
                unsafe_allow_html=True,
            )

    with tab2:
        st.subheader("Batch Ultrasound Screening & Triage")
        batch_files = st.file_uploader(
            "Upload multiple ultrasound scans",
            type=["png", "jpg", "jpeg", "bmp", "webp"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            explainer = CamExplainer(model, target_layer=target_layer, method=cam_method)
            rows = []
            gallery = []
            skipped = []
            progress = st.progress(0)
            for idx, bf in enumerate(batch_files):
                pil_b = safe_open_rgb(bf)
                if pil_b is None:
                    skipped.append(bf.name)
                    progress.progress((idx + 1) / len(batch_files))
                    continue
                orig_rgb, _, tensor = prepare_scan_inputs(pil_b, image_size, use_clahe, clip_limit, grid_size)
                res_b = explainer.explain(tensor, orig_rgb, method=cam_method, alpha=alpha, colormap=colormap, roi_threshold=roi_threshold)
                p_pos = res_b.probabilities.get("infected", 0.0)
                rows.append(
                    {
                        "Filename": bf.name,
                        "Prediction": "PCOS Detected" if p_pos >= threshold else "Healthy",
                        "P(PCOS)": round(p_pos, 4),
                        "ROI Area (%)": res_b.high_activation_area_pct,
                        "ROI Count": len(res_b.roi_boxes),
                    }
                )
                gallery.append((bf.name, p_pos, res_b.overlay_rgb))
                progress.progress((idx + 1) / len(batch_files))

            if skipped:
                st.warning(f"Skipped unreadable image(s): {', '.join(skipped)}")

            if rows:
                df_batch = pd.DataFrame(rows).sort_values("P(PCOS)", ascending=False)
                st.dataframe(df_batch, width="stretch", hide_index=True)
                st.download_button(
                    "Download Batch Triage CSV",
                    data=df_batch.to_csv(index=False),
                    file_name="pcos_batch_triage.csv",
                    mime="text/csv",
                )
                st.markdown("**Top Risk Scans (Sorted by PCOS Probability)**")
                top_gallery = sorted(gallery, key=lambda x: x[1], reverse=True)[:8]
                cols = st.columns(min(4, len(top_gallery)))
                for i, (fname, prob, overlay_img) in enumerate(top_gallery):
                    cols[i % len(cols)].image(overlay_img, caption=f"{fname} | P={prob:.2%}", width="stretch")
        else:
            st.info("Upload two or more ultrasound images above to rank risk and generate batch Grad-CAM overlays.")

    with tab3:
        st.subheader("Model Evaluation, Data Audit & Backbone Benchmark")
        audit_data = read_json_if_exists(run_dir / "audit_report.json")
        faith_data = read_json_if_exists(run_dir / "faithfulness_summary.json")

        if model_profile:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Parameters", f"{model_profile['total_params']:,}")
            p2.metric("Model Size (MB)", f"{model_profile['serialized_size_mb']:.2f}")
            p3.metric("Compute (GFLOPs)", f"{model_profile['gflops']:.3f}")
            p4.metric(
                "CPU Latency (ms)",
                f"{model_profile['latency_mean_ms']:.2f}",
                delta=f"{model_profile['throughput_fps']} FPS",
                delta_color="off",
            )

        if audit_data:
            with st.expander("Dataset Integrity & Leak-Free Deduplication Audit", expanded=True):
                a1, a2, a3, a4, a5 = st.columns(5)
                a1.metric("Scanned Files", audit_data.get("total_files_scanned", 0))
                a2.metric("Corrupted", len(audit_data.get("corrupted_files", [])))
                a3.metric("Exact Dups", audit_data.get("exact_duplicates_removed", 0))
                a4.metric("Near Dups", audit_data.get("perceptual_duplicates_removed", 0))
                a5.metric("Leaks Caught", audit_data.get("cross_split_leakage_caught", 0))
                st.json(audit_data.get("class_counts_after_dedup", {}))

        if eval_summary and eval_summary.get("y_true"):
            st.markdown("### Interactive Threshold & Clinical Metric Explorer")
            live_thr = st.slider(
                "Evaluate Test Set at Threshold",
                0.10,
                0.90,
                float(eval_summary.get("youden_optimal_threshold", 0.50)),
                0.01,
                key="eval_thr_slider",
            )
            live_m = compute_binary_metrics(
                np.asarray(eval_summary["y_true"]),
                np.asarray(eval_summary["y_prob"]),
                threshold=live_thr,
            )
            e1, e2, e3, e4, e5, e6 = st.columns(6)
            e1.metric("Accuracy", f"{live_m['accuracy']:.3f}")
            e2.metric("Sensitivity", f"{live_m['sensitivity_recall']:.3f}")
            e3.metric("Specificity", f"{live_m['specificity']:.3f}")
            e4.metric("F1 Score", f"{live_m['f1_score']:.3f}")
            e5.metric("ROC-AUC", f"{live_m['roc_auc']:.3f}")
            e6.metric("ECE (Calib.)", f"{live_m['ece']:.4f}")
            st.caption(f"Confusion Matrix @ {live_thr:.2f}: TN={live_m['tn']}, FP={live_m['fp']}, FN={live_m['fn']}, TP={live_m['tp']}")

        if faith_data:
            st.markdown("### Quantitative XAI Faithfulness Summary (Test Split)")
            faith_rows = []
            for m_key, vals in faith_data.items():
                faith_rows.append(
                    {
                        "Method": str(vals.get("method", m_key)).upper(),
                        "Layer": vals.get("target_layer", "features.18"),
                        "Samples": vals.get("samples_evaluated", 0),
                        "Deletion AUC (↓)": round(float(vals.get("mean_deletion_auc", 0.0)), 4),
                        "Insertion AUC (↑)": round(float(vals.get("mean_insertion_auc", 0.0)), 4),
                        "Drop @ 20% (↑)": round(float(vals.get("mean_confidence_drop_20pct", 0.0)), 4),
                    }
                )
            st.dataframe(pd.DataFrame(faith_rows), width="stretch", hide_index=True)

        figures_dir = run_dir / "figures"
        if figures_dir.exists():
            train_fig = figures_dir / "training_curves.png"
            if train_fig.exists():
                st.image(str(train_fig), caption="Training Curves", width="stretch")

            cm_fig = figures_dir / "confusion_matrix.png"
            roc_fig = figures_dir / "roc_pr_curves.png"
            if cm_fig.exists() or roc_fig.exists():
                fig_col1, fig_col2 = st.columns([1.0, 2.02])
                if cm_fig.exists():
                    fig_col1.image(str(cm_fig), caption="Confusion Matrix", width="stretch")
                if roc_fig.exists():
                    fig_col2.image(str(roc_fig), caption="ROC & Precision-Recall Curves", width="stretch")

            xai_fig = figures_dir / "xai_comparison_grid.png"
            if xai_fig.exists():
                st.image(str(xai_fig), caption="Explainable AI (XAI) Multi-Method Comparison Grid", width="stretch")

        bench_csv = PROJECT_ROOT / "outputs" / "benchmark" / "benchmark_results.csv"
        bench_png = PROJECT_ROOT / "outputs" / "benchmark" / "backbone_benchmark.png"
        if bench_csv.exists():
            st.markdown("### Multi-Backbone Efficiency Benchmark")
            st.dataframe(pd.read_csv(bench_csv), width="stretch", hide_index=True)
            if bench_png.exists():
                st.image(str(bench_png), width="stretch")

    with tab4:
        st.markdown(
            """
### System Architecture Walkthrough

1. **Leak-Free Dataset Auditing (`src/pcos_xai/data/audit.py`)**
   - Scans the Kaggle `anaghachoudhari/pcos-detection-using-ultrasound-images` folder layout (`infected` vs `notinfected`).
   - Filters corrupted/unreadable files before training.
   - Removes **exact byte duplicates (SHA256)** and **perceptual near-duplicates (64-bit dHash, Hamming ≤ 4)** so identical scans cannot leak across train/validation/test splits.
2. **Ultrasound Preprocessing (`src/pcos_xai/data/preprocessing.py`)**
   - Applies **LAB-space CLAHE** (Contrast Limited Adaptive Histogram Equalization) to enhance low-contrast peripheral ovarian follicles without distorting texture.
3. **Lightweight MobileNetV2 Classifier (`src/pcos_xai/models/mobilenetv2.py`)**
   - Depthwise separable convolutions + inverted residual linear bottlenecks compress footprint to **~2.2M parameters (~8.7 MB)** and **~0.6 GFLOPs**.
   - **Two-Phase Transfer Learning**:
     - *Phase 1*: Freeze backbone blocks, warm up the `Dropout + Linear` head.
     - *Phase 2*: Unfreeze top inverted residual blocks (`10..18`) with differential learning rates and Cosine Annealing LR.
4. **Explainable AI Engine (`src/pcos_xai/xai/gradcam.py` & `faithfulness.py`)**
   - Extracts forward activations $A^k$ (`7×7×1280` at `features.18`) and gradients $\\partial y^c / \\partial A^k$ via PyTorch tensor hooks.
   - Supports **Grad-CAM**, **Grad-CAM++** (better localization for scattered multi-follicle "string-of-pearls" patterns), and **LayerCAM**.
   - Quantifies faithfulness via **Deletion AUC** and **Insertion AUC** perturbation curves.
            """
        )


if __name__ == "__main__":
    main()
