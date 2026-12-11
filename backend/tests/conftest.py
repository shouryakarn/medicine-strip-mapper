"""Shared fixtures.

The real medicine database is used (it is loaded from the on-disk cache after
the first run), so resolution tests exercise real data. OCR models are never
loaded in tests: strip OCR is replaced by a fake engine.
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.database import get_repository  # noqa: E402
from app.models.schemas import IngredientEvidenceModel, PrescriptionItem, StripProfile  # noqa: E402
from app.services.medicine_service import MedicineResolver  # noqa: E402


@pytest.fixture(scope="session")
def settings() -> Settings:
    return get_settings()


@pytest.fixture(scope="session")
def repo():
    return get_repository()


@pytest.fixture(scope="session")
def resolver(repo) -> MedicineResolver:
    return MedicineResolver(repo)


def make_strip(
    name: str,
    ingredients: list[str],
    *,
    text: str | None = None,
    strengths: list[str] | None = None,
    form: str | None = "tablet",
    tier: str = "strict",
    in_db: bool = True,
    ocr_quality: float = 1.0,
    status: str = "ok",
) -> StripProfile:
    return StripProfile(
        image_name=name,
        stored_name=name,
        status=status,
        ocr_texts={"0": text if text is not None else " ".join(ingredients) + " tablets IP " + " ".join(strengths or [])},
        ocr_readable=True,
        ocr_quality=ocr_quality,
        ingredients=sorted(ingredients),
        ingredient_evidence=[IngredientEvidenceModel(ingredient=i, count=2, tier=tier) for i in ingredients],
        composition_source="ocr" if ingredients else "none",
        composition_in_database=in_db,
        strengths=strengths or [],
        dosage_form=form,
    )


def make_item(
    number: int,
    name: str,
    ingredients: list[str],
    *,
    strength: str | None = None,
    form: str | None = "tablet",
    source: str = "ingredient_vocabulary",
    verified: bool = True,
) -> PrescriptionItem:
    from app.utils.strength import parse_strengths

    return PrescriptionItem(
        record_number=number,
        medicine_name=name,
        ingredients=sorted(ingredients),
        strength_text=strength,
        strengths=[s.label() for s in parse_strengths(strength)],
        dosage_form=form,
        resolution_source=source,
        resolution_verified=verified,
    )


def text_image(path: Path, lines: list[str], size: tuple[int, int] = (900, 600)) -> Path:
    """A sharp, high-contrast synthetic image with printed text."""
    width, height = size
    image = np.full((height, width, 3), 215, np.uint8)
    filler = ["Each film coated tablet contains", "Store below 30 C. Keep out of reach", "Mfd. by Example Pharma Ltd. B.No 1234"]
    y = 80
    for line in list(lines) + filler:
        cv2.putText(image, line, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
        y += 70
    cv2.imwrite(str(path), image)
    return path


def text_pdf(path: Path, lines: list[str]) -> Path:
    """A one-page PDF with an embedded text layer (no OCR needed)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument.new()
    page = pdf.new_page(595, 842)
    y = 800
    for line in lines:
        obj = raw.FPDFPageObj_NewTextObj(pdf.raw, b"Helvetica", 12.0)
        buffer = ctypes.create_string_buffer((line + "\0").encode("utf-16-le"))
        raw.FPDFText_SetText(obj, ctypes.cast(buffer, ctypes.POINTER(raw.FPDF_WCHAR)))
        raw.FPDFPageObj_Transform(obj, 1, 0, 0, 1, 50, y)
        raw.FPDFPage_InsertObject(page.raw, obj)
        y -= 20
    raw.FPDFPage_GenerateContent(page.raw)
    pdf.save(str(path))
    pdf.close()
    return path
