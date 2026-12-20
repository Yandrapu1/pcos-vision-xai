"""Self-contained HTML & JSON clinical XAI diagnostic report generator."""

from __future__ import annotations

import base64
import html
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pcos_xai.xai.gradcam import CamResult


def _rgb_to_data_uri(rgb_uint8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8).save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_clinical_report_html(
    sample_name: str,
    original_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
    cam_result: CamResult,
    threshold: float = 0.50,
    faithfulness_summary: dict[str, Any] | None = None,
    model_profile: dict[str, Any] | None = None,
) -> str:
    """Create a printable, standalone HTML diagnostic summary with embedded XAI visuals."""
    p_pcos = cam_result.probabilities.get("infected", 0.0)
    p_healthy = cam_result.probabilities.get("notinfected", 1.0 - p_pcos)
    is_positive = p_pcos >= threshold
    risk_tier = (
        "High Risk (PCOS Positive)"
        if p_pcos >= max(threshold, 0.70)
        else ("Borderline / Positive Review" if is_positive else "Low Risk (Non-PCOS)")
    )
    badge_color = "#dc2626" if is_positive else "#16a34a"

    orig_uri = _rgb_to_data_uri(original_rgb)
    enh_uri = _rgb_to_data_uri(enhanced_rgb)
    cam_uri = _rgb_to_data_uri(cam_result.overlay_rgb)
    roi_uri = _rgb_to_data_uri(cam_result.roi_overlay_rgb)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    faith_html = ""
    if faithfulness_summary:
        faith_html = f"""
        <div class="card">
          <h3>Quantitative XAI Faithfulness Check</h3>
          <p><strong>Base Target Confidence:</strong> {faithfulness_summary.get('base_confidence', 0):.3f} &nbsp;|&nbsp;
             <strong>Confidence Drop @ Top-20% Mask:</strong> {faithfulness_summary.get('confidence_drop_at_20pct', 0):.3f} &nbsp;|&nbsp;
             <strong>Deletion AUC:</strong> {faithfulness_summary.get('deletion_auc', 0):.3f} &nbsp;|&nbsp;
             <strong>Insertion AUC:</strong> {faithfulness_summary.get('insertion_auc', 0):.3f}</p>
        </div>
        """

    prof_html = ""
    if model_profile:
        prof_html = f"""
        <div class="card">
          <h3>Lightweight Model Profile</h3>
          <p><strong>Backbone:</strong> {html.escape(str(model_profile.get('backbone', 'mobilenet_v2')))} &nbsp;|&nbsp;
             <strong>Parameters:</strong> {model_profile.get('total_params', 'N/A'):,} &nbsp;|&nbsp;
             <strong>Model Size:</strong> {model_profile.get('serialized_size_mb', 'N/A')} MB &nbsp;|&nbsp;
             <strong>GFLOPs:</strong> {model_profile.get('gflops', 'N/A')}</p>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>PCOS-Vision XAI Diagnostic Report — {html.escape(sample_name)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px; color: #0f172a; background: #f8fafc; }}
    .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #cbd5e1; padding-bottom: 12px; margin-bottom: 20px; }}
    .badge {{ background: {badge_color}; color: white; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-top: 14px; }}
    .panel {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px; text-align: center; }}
    .panel img {{ width: 100%; border-radius: 6px; }}
    .card {{ background: white; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 14px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    .metric-box {{ background: #f1f5f9; border-radius: 8px; padding: 12px; text-align: center; }}
    .metric-val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
    .disclaimer {{ font-size: 12px; color: #475569; margin-top: 18px; padding: 12px; background: #fff7ed; border-left: 4px solid #f97316; border-radius: 6px; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1 style="margin:0;">PCOS-Vision XAI Screening Report</h1>
      <p style="margin:4px 0 0 0; color:#475569;">Scan: <strong>{html.escape(sample_name)}</strong> &bull; Generated: {timestamp}</p>
    </div>
    <span class="badge">{html.escape(risk_tier)}</span>
  </div>

  <div class="card">
    <div class="metrics">
      <div class="metric-box"><div style="font-size:12px;color:#475569;">PCOS Probability</div><div class="metric-val">{p_pcos * 100:.1f}%</div></div>
      <div class="metric-box"><div style="font-size:12px;color:#475569;">Healthy Probability</div><div class="metric-val">{p_healthy * 100:.1f}%</div></div>
      <div class="metric-box"><div style="font-size:12px;color:#475569;">XAI Method / Layer</div><div class="metric-val" style="font-size:16px;">{html.escape(cam_result.method.upper())} ({html.escape(cam_result.target_layer)})</div></div>
      <div class="metric-box"><div style="font-size:12px;color:#475569;">Salient ROI Area</div><div class="metric-val">{cam_result.high_activation_area_pct:.1f}% ({len(cam_result.roi_boxes)} ROI)</div></div>
    </div>
  </div>

  <div class="card">
    <h3 style="margin-top:0;">Visual Explainability Breakdown (Decision Threshold: {threshold:.2f})</h3>
    <div class="grid">
      <div class="panel"><img src="{orig_uri}" alt="Original Ultrasound" /><p><strong>1. Original Scan</strong></p></div>
      <div class="panel"><img src="{enh_uri}" alt="CLAHE Ultrasound" /><p><strong>2. CLAHE Enhanced</strong></p></div>
      <div class="panel"><img src="{cam_uri}" alt="Grad-CAM Overlay" /><p><strong>3. {html.escape(cam_result.method.upper())} Saliency</strong></p></div>
      <div class="panel"><img src="{roi_uri}" alt="ROI Boxes" /><p><strong>4. Focal ROI Boxes</strong></p></div>
    </div>
  </div>

  {faith_html}
  {prof_html}

  <div class="disclaimer">
    <strong>Research &amp; Clinical Decision Support Disclaimer:</strong> This output is generated by an experimental
    lightweight MobileNetV2 + Grad-CAM model for academic and clinical decision-support research only. It is not a
    standalone medical diagnosis and must be reviewed by a qualified radiologist or gynecologist alongside clinical
    history, hormone panels, and Rotterdam criteria.
  </div>
</body>
</html>
"""


def save_clinical_report(
    output_prefix: str | Path,
    sample_name: str,
    original_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
    cam_result: CamResult,
    threshold: float = 0.50,
    faithfulness_summary: dict[str, Any] | None = None,
    model_profile: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Write both HTML visual report and structured JSON report."""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    html_path = prefix.with_suffix(".html")
    json_path = prefix.with_suffix(".json")

    html_content = build_clinical_report_html(
        sample_name=sample_name,
        original_rgb=original_rgb,
        enhanced_rgb=enhanced_rgb,
        cam_result=cam_result,
        threshold=threshold,
        faithfulness_summary=faithfulness_summary,
        model_profile=model_profile,
    )
    html_path.write_text(html_content, encoding="utf-8")

    json_payload = {
        "sample_name": sample_name,
        "decision_threshold": threshold,
        "predicted_class": cam_result.predicted_class,
        "predicted_display": cam_result.predicted_display,
        "probabilities": cam_result.probabilities,
        "xai_method": cam_result.method,
        "target_layer": cam_result.target_layer,
        "roi_boxes": cam_result.roi_boxes,
        "high_activation_area_pct": cam_result.high_activation_area_pct,
        "faithfulness": faithfulness_summary,
        "model_profile": model_profile,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    return html_path, json_path
