import pytest

from app.core.exceptions import PrescriptionUnreadableError
from app.services.medicine_service import resolve_items
from app.services.prescription_service import (
    PrescriptionService,
    looks_like_field_label,
    preclean_ocr_text,
    trim_ocr_fragments,
)
from tests.conftest import text_pdf


def test_preclean_splits_glued_tokens_and_removes_table_borders():
    cleaned = preclean_ocr_text("| 3. | TabParacetamol650mg_ [\n| 4. | Cap Probiotic | OD |")
    assert "Tab Paracetamol 650mg" in cleaned
    assert "|" not in cleaned and "[" not in cleaned


def test_field_labels_and_fragments():
    assert looks_like_field_label("Schedul Siepr")
    assert looks_like_field_label("Duration")
    assert not looks_like_field_label("Pantoprazole")
    assert trim_ocr_fragments("x Paracetamol ag") == "Paracetamol"
    assert trim_ocr_fragments("Metformin SR") == "Metformin SR"
    assert trim_ocr_fragments("Amoxicillin CV") == "Amoxicillin CV"


@pytest.fixture()
def service(resolver, settings):
    return PrescriptionService(resolver, settings)


def test_pdf_text_layer_is_parsed_without_ocr(tmp_path, service):
    pdf = text_pdf(
        tmp_path / "rx.pdf",
        [
            "City Clinic - Dr. A. Example",
            "Rx",
            "1. Tab Azithromycin 500 mg  OD  x 3 days",
            "2. Tab Paracetamol 650 mg  TDS x 5 days",
            "3. Tab Montelukast Levocetirizine  HS x 10 days",
        ],
    )
    result = service.extract(pdf, "rx.pdf")
    resolve_items(result.items, service.resolver)
    assert result.input_type == "pdf_text"
    by_name = {item.medicine_name.lower(): item for item in result.items}
    assert by_name["azithromycin"].strengths == ["500 mg"]
    assert by_name["azithromycin"].dosage_form == "tablet"
    assert by_name["paracetamol"].ingredients == ["paracetamol"]
    combo = next(i for i in result.items if "montelukast" in i.medicine_name.lower())
    assert set(combo.ingredients) == {"montelukast", "levocetirizine"}
    assert combo.resolution_verified


def test_unknown_prescription_item_is_flagged(tmp_path, service):
    pdf = text_pdf(tmp_path / "rx.pdf", ["Rx", "1. Cap Probiotic  OD x 5 days", "2. Tab Paracetamol 650 mg TDS x 3 days"])
    result = service.extract(pdf, "rx.pdf")
    resolve_items(result.items, service.resolver)
    probiotic = next(i for i in result.items if "probiotic" in i.medicine_name.lower())
    assert probiotic.ingredients == []
    assert probiotic.resolution_source == "unresolved"
    assert not probiotic.resolution_verified
    assert probiotic.notes


def test_corrupt_pdf_is_reported(tmp_path, service):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(PrescriptionUnreadableError):
        service.extract(path, "broken.pdf")
