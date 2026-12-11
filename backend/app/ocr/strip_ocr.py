"""
File: backend/app/ocr/strip_ocr.py

Purpose:
Low-level strip OCR used by strip_service.py: background removal, de-skew,
VGG16 orientation, docTR text detection and EasyOCR recognition.

Low-level algorithm module used by ``services/strip_service.py``. Steps:

1. rembg background removal, crop to the strip, fine de-skew from the alpha mask;
2. VGG16 0/90/180/270 classifier (``quad_vgg16_orientation_classifier.pth``);
3. docTR (db_resnet50) text detection on a 2x upscaled image, keeping the 15
   tallest horizontal boxes;
4. EasyOCR recognition of each box crop (CLAHE-enhanced grayscale).

Every model (including the rembg session) is loaded once per process, docTR
receives in-memory arrays, and the rotations to read are chosen by the caller.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.utils.image_validation import load_image_rgb

logger = logging.getLogger(__name__)

# [81] OCR Parameters — Box filtering limits, upscale factor, classifier input size and the rotation
#     codes.
# --- OCR parameters -----------------------------------------------------------
MIN_BOX_HEIGHT = 6
HORIZONTAL_RATIO = 0.6
TOP_N_BOXES = 15
UPSCALE_FACTOR = 2
EASYOCR_DECODER = "greedy"
IMG_SIZE = (224, 224)
INV_ANGLE_MAP = {0: 0, 1: 90, 2: 180, 3: 270}

ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


# [82] Geometry Helpers — Rotate without cutting corners, crop to the strip mask, de-skew using the
#     transparency mask.
# --- geometry helpers ---------------------------------------------------------
def rotate_bound_rgba(image: np.ndarray, angle: float) -> np.ndarray:
    h, w = image.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - center[0]
    matrix[1, 2] += new_h / 2 - center[1]
    return cv2.warpAffine(
        image, matrix, (new_w, new_h), flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )


def crop_to_mask(image: np.ndarray, mask: np.ndarray, pad: int = 10) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return image
    h, w = image.shape[:2]
    x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x2, y2 = min(w, xs.max() + pad), min(h, ys.max() + pad)
    return image[y1:y2 + 1, x1:x2 + 1]


def straighten_rgba_by_alpha(rgba: np.ndarray) -> tuple[np.ndarray, float]:
    mask = (rgba[:, :, 3] > 20).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgba, 0.0
    angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))[-1]
    if angle < -45:
        angle += 90
    rotated = rotate_bound_rgba(rgba, angle)
    new_mask = (rotated[:, :, 3] > 20).astype(np.uint8) * 255
    return crop_to_mask(rotated, new_mask, pad=8), float(angle)


# [83] Orientation Result and OCR Engine — OrientationResult carries the oriented image; StripOcrEngine
#     holds the heavy models.
@dataclass
class OrientationResult:
    image_bgr: np.ndarray  # oriented strip on a black background
    fine_angle: float
    vgg_angle: int
    background_removed: bool


class StripOcrEngine:
    """Holds the heavy models; create once and reuse (see :func:`get_strip_engine`)."""

    def __init__(self, orientation_model_path: Path, use_gpu: bool = False) -> None:
        self.orientation_model_path = Path(orientation_model_path)
        self.use_gpu = use_gpu
        self._lock = threading.Lock()
        self._loaded = False
        self.load_error: str | None = None
        self.orientation_model = None
        self.device = None
        self.rembg_session = None
        self.doctr = None
        self.reader = None

    # ------------------------------------------------------------- loading
    # [84] Model Loading — Loads PyTorch, rembg (U2-Net), docTR and EasyOCR once, safely across threads.
    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            started = time.perf_counter()
            import torch
            from doctr.models import ocr_predictor
            import easyocr
            from rembg import new_session

            self.device = torch.device("cuda" if self.use_gpu and torch.cuda.is_available() else "cpu")
            self.orientation_model = self._load_orientation_model(torch)
            self.rembg_session = new_session("u2net")
            self.doctr = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True)
            self.reader = easyocr.Reader(["en"], gpu=self.device.type == "cuda", verbose=False)
            self._loaded = True
            logger.info("Strip OCR models loaded in %.1fs (device=%s)", time.perf_counter() - started, self.device)

    @property
    def loaded(self) -> bool:
        return self._loaded

    # [85] VGG16 Orientation Model — Rebuilds the VGG16 rotation classifier and loads the trained
    #     weights (.pth).
    def _load_orientation_model(self, torch):
        import torch.nn as nn
        from torchvision import models

        if not self.orientation_model_path.exists():
            logger.warning("Orientation weights missing at %s; 90/180/270 correction disabled", self.orientation_model_path)
            return None

        class VGG16RotationClassifier(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = models.vgg16(weights=None).features
                self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
                self.classifier = nn.Sequential(
                    nn.Linear(512, 1024), nn.ReLU(), nn.Dropout(0.3),
                    nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 4),
                )

            def forward(self, x):
                x = self.global_pool(self.features(x))
                return self.classifier(torch.flatten(x, 1))

        model = VGG16RotationClassifier().to(self.device)
        model.load_state_dict(torch.load(str(self.orientation_model_path), map_location=self.device))
        model.eval()
        return model

    # --------------------------------------------------------- orientation
    # [86] Rotation Prediction — Predicts whether the strip is rotated 0, 90, 180 or 270 degrees.
    def _vgg_angle(self, rgba: np.ndarray) -> int:
        if self.orientation_model is None:
            return 0
        import torch
        from torchvision import transforms

        transform = transforms.Compose([
            transforms.ToPILImage(), transforms.Resize(IMG_SIZE), transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensor = transform(np.ascontiguousarray(rgba[:, :, :3])).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = int(torch.argmax(self.orientation_model(tensor), 1).item())
        return INV_ANGLE_MAP[pred]

    # [87] Orientation Pipeline — Remove background -> crop -> de-skew -> VGG16 rotation fix -> strip on
    #     a black background.
    def orient(self, image_path: Path) -> OrientationResult:
        """Background removal, de-skew and 0/90/180/270 correction."""
        from rembg import remove

        self.ensure_loaded()
        source = load_image_rgb(image_path)
        cutout = remove(source, session=self.rembg_session).convert("RGBA")
        rgba = np.array(cutout).astype(np.uint8)
        mask = (rgba[:, :, 3] > 20).astype(np.uint8) * 255
        background_removed = bool(mask.any())
        if not background_removed:  # segmentation failed: keep the full image
            rgba = np.array(source.convert("RGBA")).astype(np.uint8)
            mask = np.full(rgba.shape[:2], 255, np.uint8)
        rgba = crop_to_mask(rgba, mask, pad=12)
        rgba, fine_angle = straighten_rgba_by_alpha(rgba)
        vgg_angle = self._vgg_angle(rgba)
        if vgg_angle:
            rgba = rotate_bound_rgba(rgba, -vgg_angle)
            rgba = crop_to_mask(rgba, (rgba[:, :, 3] > 20).astype(np.uint8) * 255, pad=8)
        # Transparent pixels become black (the OCR settings were tuned on such images).
        alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
        bgr = cv2.cvtColor((rgba[:, :, :3].astype(np.float32) * alpha).astype(np.uint8), cv2.COLOR_RGB2BGR)
        return OrientationResult(bgr, fine_angle, vgg_angle, background_removed)

    # ------------------------------------------------------------------ OCR
    # [88] Text Detection and Recognition — Rotates and upscales the image; docTR finds text boxes;
    #     EasyOCR reads each box.
    def read_rotation(self, image_bgr: np.ndarray, angle: int) -> tuple[str, int]:
        """OCR one rotation. Returns ``(text, number_of_text_boxes)``."""
        self.ensure_loaded()
        code = ROTATIONS[angle]
        rotated = image_bgr if code is None else cv2.rotate(image_bgr, code)
        h, w = rotated.shape[:2]
        processed = cv2.resize(rotated, (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR), interpolation=cv2.INTER_CUBIC)
        with self._lock:  # docTR/EasyOCR are not guaranteed thread-safe
            page = self.doctr([cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)]).pages[0]
            boxes = _filter_boxes(_doctr_boxes(page, processed.shape))
            texts = []
            for x1, y1, x2, y2 in boxes:
                x1, y1 = max(0, x1 - 10), max(0, y1 - 8)
                x2, y2 = min(processed.shape[1], x2 + 10), min(processed.shape[0], y2 + 8)
                crop = _prepare_crop(processed[y1:y2, x1:x2])
                if crop is None:
                    continue
                try:
                    results = self.reader.readtext(
                        cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), detail=1, paragraph=False, decoder=EASYOCR_DECODER
                    )
                except Exception:  # pragma: no cover - EasyOCR edge cases
                    continue
                words = [" ".join(t.split()) for _b, t, _c in results if t and t.strip()]
                if words:
                    texts.append(" ".join(words))
        return " ".join(" ".join(texts).split()), len(boxes)


# [89] Box Filtering and Crop Preparation — Converts docTR boxes to pixels, keeps the 15 tallest
#     horizontal boxes and enhances crops (CLAHE).
def _doctr_boxes(page, shape) -> list[dict]:
    img_h, img_w = shape[:2]
    boxes = []
    for block in page.blocks:
        for line in block.lines:
            for word in line.words:
                (x_min, y_min), (x_max, y_max) = word.geometry
                x1, y1, x2, y2 = int(x_min * img_w), int(y_min * img_h), int(x_max * img_w), int(y_max * img_h)
                if x2 - x1 >= 5 and y2 - y1 >= 5:
                    boxes.append({"rect": (x1, y1, x2, y2), "w": x2 - x1, "h": y2 - y1})
    return boxes


def _filter_boxes(boxes: list[dict]) -> list[tuple[int, int, int, int]]:
    """Keep the tallest horizontal boxes (font size proxy), sorted in reading order."""
    valid = [b for b in boxes if b["h"] < b["w"] * HORIZONTAL_RATIO and b["h"] >= MIN_BOX_HEIGHT]
    valid.sort(key=lambda b: b["h"], reverse=True)
    selected = [b["rect"] for b in valid[:TOP_N_BOXES]]
    return sorted(selected, key=lambda r: (r[1], r[0]))


def _prepare_crop(crop: np.ndarray) -> np.ndarray | None:
    if crop is None or crop.size == 0:
        return None
    h, w = crop.shape[:2]
    if h < 8 or w < 12:
        return None
    if h < 48:
        crop = cv2.resize(crop, (max(int(w * 48 / h), 80), 48), interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# [90] Engine Singleton — Creates one StripOcrEngine per process.
_engine: StripOcrEngine | None = None
_engine_lock = threading.Lock()


def get_strip_engine() -> StripOcrEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                from app.core.config import get_settings

                settings = get_settings()
                _engine = StripOcrEngine(settings.orientation_model_path, settings.use_gpu)
    return _engine
