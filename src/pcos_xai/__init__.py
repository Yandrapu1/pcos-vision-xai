"""PCOS Detection with Lightweight MobileNetV2 and Explainable AI (Grad-CAM)."""

__version__ = "1.0.0"

CLASS_NAMES: tuple[str, str] = ("notinfected", "infected")
CLASS_TO_IDX: dict[str, int] = {"notinfected": 0, "infected": 1}
IDX_TO_CLASS: dict[int, str] = {0: "notinfected", 1: "infected"}
CLASS_DISPLAY_NAMES: dict[str, str] = {
    "notinfected": "Non-PCOS (Healthy)",
    "infected": "PCOS Detected",
}
