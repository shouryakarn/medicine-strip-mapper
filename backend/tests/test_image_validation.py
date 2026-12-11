import cv2
import numpy as np

from app.utils.image_validation import assess_image, assess_ocr_text
from tests.conftest import text_image


def test_clear_image_passes(tmp_path, settings):
    path = text_image(tmp_path / "ok.png", ["Pantoprazole Tablets IP", "40 mg", "10 x 10 tablets"])
    report = assess_image(path, "strip", settings)
    assert report.status in {"ok", "warning"}
    assert not report.issues


def test_tiny_image_rejected(tmp_path, settings):
    path = tmp_path / "tiny.png"
    cv2.imwrite(str(path), np.full((80, 80, 3), 200, np.uint8))
    report = assess_image(path, "strip", settings)
    assert report.status == "rejected"
    assert any("resolution" in issue.lower() or "small" in issue.lower() for issue in report.issues)


def test_heavily_blurred_image_rejected(tmp_path, settings):
    sharp = text_image(tmp_path / "sharp.png", ["Pantoprazole Tablets IP", "40 mg"])
    blurred = cv2.GaussianBlur(cv2.imread(str(sharp)), (0, 0), 12)
    path = tmp_path / "blur.png"
    cv2.imwrite(str(path), blurred)
    report = assess_image(path, "strip", settings)
    assert report.status == "rejected"


def test_dark_image_flagged(tmp_path, settings):
    sharp = cv2.imread(str(text_image(tmp_path / "s.png", ["Pantoprazole Tablets IP", "40 mg"])))
    dark = (sharp.astype(np.float32) * 0.08).astype(np.uint8)
    path = tmp_path / "dark.png"
    cv2.imwrite(str(path), dark)
    report = assess_image(path, "strip", settings)
    assert report.status in {"warning", "rejected"}
    assert report.issues or report.warnings


def test_ocr_text_assessment():
    assert not assess_ocr_text(["", " ~~ "], 12).readable
    good = assess_ocr_text(["Pantoprazole Gastro-resistant Tablets IP 40 mg"], 12)
    assert good.readable and good.quality > 0.5
