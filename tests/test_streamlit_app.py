"""Unit and smoke tests for the Streamlit clinical XAI dashboard components."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.streamlit_app as st_app  # noqa: E402
from pcos_xai.models.mobilenetv2 import PCOSMobileNetV2  # noqa: E402
from pcos_xai.xai.faithfulness import evaluate_single_faithfulness  # noqa: E402
from pcos_xai.xai.gradcam import CamExplainer  # noqa: E402


def test_streamlit_helpers_and_visual_builders(tmp_path: Path) -> None:
    # Create a synthetic ultrasound image and test the exact UI pipeline helpers
    img_path = tmp_path / "scan.png"
    Image.new("RGB", (256, 256), color=(90, 90, 90)).save(img_path)

    with Image.open(img_path) as im:
        orig_rgb, enh_rgb, tensor = st_app.prepare_scan_inputs(
            im,
            image_size=224,
            use_clahe=True,
            clip_limit=2.0,
            grid_size=8,
        )

    assert orig_rgb.shape == (224, 224, 3)
    assert enh_rgb.shape == (224, 224, 3)
    assert tuple(tensor.shape) == (3, 224, 224)

    model = PCOSMobileNetV2(num_classes=2, pretrained=False)
    model.eval()
    explainer = CamExplainer(model, target_layer="features.18", method="gradcam++")
    cam_res = explainer.explain(tensor, orig_rgb, method="gradcam++")

    gauge_fig = st_app.make_probability_gauge(cam_res.probabilities["infected"], threshold=0.50)
    assert len(gauge_fig.data) == 1

    faith = evaluate_single_faithfulness(model, explainer, tensor, steps=4)
    faith_fig = st_app.make_faithfulness_plotly(faith)
    assert len(faith_fig.data) == 2


def test_streamlit_app_main_executes_cleanly_in_bare_mode() -> None:
    st_app.main()
