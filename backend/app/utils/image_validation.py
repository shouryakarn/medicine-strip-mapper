"""
File: backend/app/utils/image_validation.py

Purpose:
Image loading and quality checks run before any OCR, plus the check that OCR
output is real text and not noise.

No single metric decides: blur measures alone reject sharp-but-plain images
and accept noisy-but-unreadable ones. An image is *rejected* only when it is
too small, or when at least two independent metrics fail (sharpness/edges,
brightness, contrast). Single failures become *warnings*. OCR readability is
checked afterwards by :func:`assess_ocr_text`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core.config import Settings

try:  # registers AVIF support in Pillow
    import pillow_avif  # noqa: F401
except ImportError:  # pragma: no cover
    pillow_avif = None

# [77] Image Loading — Fixed analysis size; opens any supported format and applies the EXIF rotation.
ANALYSIS_SIDE = 512  # metrics are computed at a fixed scale so thresholds are size-independent


def load_image_rgb(path: Path) -> Image.Image:
    """Open any supported image (incl. AVIF/WebP), honouring EXIF rotation."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img.copy()


# [78] Quality Metrics — QualityReport fields and measure(): sharpness (Laplacian variance), edge
#     density, brightness, contrast.
@dataclass
class QualityReport:
    width: int
    height: int
    sharpness: float
    edge_density: float
    brightness: float
    contrast: float
    status: str = "ok"  # ok | warning | rejected
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def measure(image_rgb: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    scale = ANALYSIS_SIDE / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(gray, 60, 160)
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "edge_density": float((edges > 0).mean()),
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
    }


# [79] Image Quality Rules — Rejects too-small or severely blurred images, or two or more failed
#     metrics; single failures become warnings.
def assess_image(path: Path, kind: str, settings: Settings) -> QualityReport:
    """Measure an uploaded image. ``kind`` is ``strip`` or ``prescription``."""
    image = load_image_rgb(path)
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    m = measure(rgb)
    report = QualityReport(width=w, height=h, **{k: round(v, 3) for k, v in m.items()})

    min_side, warn_side = (
        (settings.strip_min_side_px, settings.strip_warn_side_px)
        if kind == "strip"
        else (settings.prescription_min_side_px, settings.prescription_warn_side_px)
    )
    short_side = min(w, h)
    if short_side < min_side:
        report.issues.append(
            f"Resolution too low ({w}x{h}px); the shorter side should be at least {min_side}px."
        )
    elif short_side < warn_side:
        report.warnings.append(f"Low resolution ({w}x{h}px); small print may not be readable.")

    failures: list[str] = []
    severe_blur = m["sharpness"] < settings.min_sharpness / 5 and m["edge_density"] < 0.002
    if severe_blur:
        # Essentially no detail left: OCR cannot succeed, reject on its own.
        report.issues.append("Image is too blurred to read. Please upload a sharper photo.")
    elif m["sharpness"] < settings.min_sharpness and m["edge_density"] < settings.min_edge_density:
        failures.append("Image appears blurred (very little fine detail or edges).")
    elif m["sharpness"] < settings.warn_sharpness:
        report.warnings.append("Image is slightly soft; text may be harder to read.")
    if m["brightness"] < settings.min_brightness:
        failures.append("Image is too dark.")
    elif m["brightness"] > settings.max_brightness:
        failures.append("Image is over-exposed (too bright).")
    if m["contrast"] < settings.min_contrast:
        failures.append("Contrast is very low.")
    elif m["contrast"] < settings.warn_contrast:
        report.warnings.append("Contrast is low.")

    if len(failures) >= 2:
        report.issues.extend(failures)
    else:
        report.warnings.extend(failures)

    if report.issues:
        report.status = "rejected"
    elif report.warnings:
        report.status = "warning"
    return report


# [80] OCR Text Readability — Judges whether OCR output contains real words and returns an OCR quality
#     factor (0-1).
@dataclass
class OcrAssessment:
    readable: bool
    characters: int
    word_like_ratio: float
    quality: float  # 0..1, used as a confidence factor
    message: str | None = None


def assess_ocr_text(texts: list[str], min_chars: int) -> OcrAssessment:
    """Judge whether OCR produced usable text (not just noise)."""
    joined = " ".join(t for t in texts if t)
    tokens = [t for t in joined.split() if t]
    letters = sum(ch.isalpha() for ch in joined)
    word_like = [
        t for t in tokens
        if len(t) >= 3 and sum(ch.isalpha() for ch in t) / len(t) >= 0.8
        and any(v in t.lower() for v in "aeiou")
    ]
    ratio = len(word_like) / len(tokens) if tokens else 0.0
    if letters < min_chars:
        return OcrAssessment(False, letters, round(ratio, 3), 0.0, "No readable text was found in the image.")
    quality = max(0.0, min(1.0, 0.4 + ratio))
    return OcrAssessment(True, letters, round(ratio, 3), round(quality, 3))
