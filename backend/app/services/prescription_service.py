"""
File: backend/app/services/prescription_service.py

Purpose:
Turns a digital prescription (PDF or image) into structured prescription items.
Uses the PDF text layer when possible, otherwise Tesseract OCR and the parsers
in app/ocr.

* PDF with embedded text: the text layer is parsed directly (no OCR).
* Scanned/image-only PDF: pages are rendered and OCR'd like images.
* Image: quality check, then Tesseract OCR (3 page-segmentation modes) and the
  rule-based parsers in ``app/ocr``, plus the coordinate-based layout repair for
  wide column layouts.

Medicine names are resolved to ingredients afterwards by
``medicine_service.resolve_items`` (its own processing stage).
"""

from __future__ import annotations

import logging
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.exceptions import PrescriptionUnreadableError
from app.models.schemas import PrescriptionItem, PrescriptionResult, QualityReportModel
from app.ocr import prescription_layout as layout
from app.ocr import prescription_parser as parser
from app.services.medicine_service import MedicineResolver
from app.utils.image_validation import assess_image, load_image_rgb
from app.utils.strength import parse_strengths
from app.utils.text_normalizer import canonical_dosage_form, normalize_text

logger = logging.getLogger(__name__)


# [113] OCR Text Clean-up — Removes table borders and splits glued tokens ("TabParacetamol650mg") before
#     parsing.
FIELD_LABEL_WORDS = ("schedule", "dose", "dosage", "duration", "instruction", "instructions", "frequency", "advice", "timing")


def preclean_ocr_text(text: str) -> str:
    """Undo common OCR artefacts of printed tables before rule-based parsing.

    * table borders read as ``| [ ] _ { }`` are replaced by spaces;
    * glued tokens are split: ``TabParacetamol650mg`` -> ``Tab Paracetamol 650mg``.
    """
    text = re.sub(r"[\[\]|_{}]+", " ", text)
    text = re.sub(r"\b(Tab|Cap|Syp|Syrup|Inj|Oint)(?=[A-Z][a-z])", r"\1 ", text)
    text = re.sub(r"(?<=[a-z])(?=\d+(?:\.\d+)?\s*(?:mg|mcg|ml|iu|IU|g)\b)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return "\n".join(line.strip() for line in text.splitlines())


# [114] Name Fragment Clean-up — Drops 1-2 letter OCR fragments and rows whose "name" is really a field
#     label.
MEANINGFUL_SHORT_TOKENS = {"SR", "ER", "XR", "CR", "XL", "DT", "MD", "CV", "DS", "AT", "LS", "D", "M", "P", "H", "DSR", "OD"}


def trim_ocr_fragments(name: str) -> str:
    """Drop 1-2 letter OCR fragments at the ends of a name (``x Paracetamol ag``).

    Release/combination suffixes such as ``SR``, ``CV`` or ``D`` are kept when
    written in capitals.
    """
    tokens = name.split()

    def junk(token: str) -> bool:
        return len(token) <= 2 and token.isalpha() and token not in MEANINGFUL_SHORT_TOKENS

    while len(tokens) > 1 and junk(tokens[-1]):
        tokens.pop()
    while len(tokens) > 1 and junk(tokens[0]):
        tokens.pop(0)
    return " ".join(tokens)


def looks_like_field_label(name: str) -> bool:
    """True for parser rows whose "name" is really a garbled field label."""
    from rapidfuzz.distance import Levenshtein

    tokens = normalize_text(name).split()
    if not tokens:
        return True
    first = tokens[0]
    return any(Levenshtein.distance(first, label) <= 1 for label in FIELD_LABEL_WORDS if len(first) >= 4)


# [115] Abbreviation Loading — Loads the dosage, instruction, frequency and medicine abbreviation CSVs
#     once.
@lru_cache(maxsize=4)
def _abbreviations(directory: str) -> dict[str, Any]:
    base = Path(directory)
    return parser.load_abbreviation_resources(
        dosage_csv=str(base / "Abbreviations_for_dosage.csv"),
        instruction_csv=str(base / "Abbreviations_for_instructions.csv"),
        duration_csv=str(base / "Duration_abbreviations.csv"),
        medicine_csv=str(base / "india_medicine_abbreviations.csv"),
    )


# [116] Tesseract Setup — Finds the Tesseract program once at startup and returns its version.
_tesseract_configured = False


def configure_tesseract(settings: Settings) -> str | None:
    """Locate Tesseract once. Returns the version string or ``None`` if missing."""
    global _tesseract_configured
    import pytesseract

    if not _tesseract_configured:
        try:
            parser.configure_tesseract(settings.tesseract_cmd)
            _tesseract_configured = True
        except RuntimeError as exc:
            logger.error("%s", exc)
            return None
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return None


# [117] Service Setup and Name Lookup — Keeps the resolver and abbreviations; known_name_lookup lets the
#     parser recognise database medicines.
class PrescriptionService:
    def __init__(self, resolver: MedicineResolver, settings: Settings) -> None:
        self.resolver = resolver
        self.settings = settings
        self.abbrev = _abbreviations(str(settings.abbreviations_dir))
        self._lookup_cache: dict[str, str | None] = {}

    def known_name_lookup(self, name: str) -> str | None:
        """Parser hook: canonical ingredient key for a medicine name, if known."""
        key = normalize_text(name)
        if key not in self._lookup_cache:
            result = self.resolver.resolve_name(name)
            self._lookup_cache[key] = "+".join(result.ingredients) if result.resolved else None
        return self._lookup_cache[key]

    # -------------------------------------------------------------- extraction
    # [118] Prescription Extraction Entry — PDFs go to the PDF reader; images are quality-checked and
    #     then read with OCR.
    def extract(self, file_path: Path, display_name: str) -> PrescriptionResult:
        if file_path.suffix.lower() == ".pdf":
            return self._extract_pdf(file_path, display_name)
        result = PrescriptionResult(source_file=display_name, input_type="image_ocr")
        quality = assess_image(file_path, "prescription", self.settings)
        result.quality = QualityReportModel(**quality.to_dict())
        if quality.status == "rejected":
            raise PrescriptionUnreadableError(
                "The prescription image cannot be processed: " + " ".join(quality.issues)
                + " Please upload a clearer image or the original PDF."
            )
        result.messages.extend(quality.warnings)
        bgr = _read_bgr(file_path)
        records, text = self._records_from_image(bgr, display_name)
        result.ocr_text = text
        result.items = self._to_items(records)
        return result

    # [119] PDF Text Extraction — Reads the PDF text layer with pypdfium2 and parses it directly when
    #     there is enough text.
    def _extract_pdf(self, file_path: Path, display_name: str) -> PrescriptionResult:
        import pypdfium2 as pdfium

        try:
            pdf = pdfium.PdfDocument(str(file_path))
        except Exception as exc:
            raise PrescriptionUnreadableError(f"The PDF could not be opened ({exc}).") from exc
        try:
            page_texts = []
            for page in pdf:
                textpage = page.get_textpage()
                page_texts.append(textpage.get_text_range())
                textpage.close()
                page.close()
            text = "\n".join(page_texts).replace("\r\n", "\n").replace("\r", "\n")
            usable = sum(ch.isalnum() for ch in text) >= self.settings.pdf_min_text_chars
            if usable:
                clean = parser.normalize_text(preclean_ocr_text(text))
                records = parser.extract_medications(clean, self.abbrev, self.known_name_lookup)
                result = PrescriptionResult(source_file=display_name, input_type="pdf_text", ocr_text=clean)
                result.items = self._to_items(records)
                result.messages.append("Text was read directly from the PDF (no OCR needed).")
                return result

            # [120] Scanned PDF Fallback — No usable text layer: each page is rendered at 300 dpi,
            #     quality-checked and read with OCR.
            result = PrescriptionResult(source_file=display_name, input_type="pdf_ocr")
            result.messages.append("The PDF has no usable text layer; pages were rendered and read with OCR.")
            all_records: list[dict] = []
            texts: list[str] = []
            scale = self.settings.pdf_render_dpi / 72.0
            for index in range(len(pdf)):
                page = pdf[index]
                image = page.render(scale=scale).to_pil().convert("RGB")
                page.close()
                bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                with tempfile.TemporaryDirectory() as tmp:
                    page_path = Path(tmp) / f"page_{index + 1}.png"
                    cv2.imwrite(str(page_path), bgr)
                    quality = assess_image(page_path, "prescription", self.settings)
                if quality.status == "rejected":
                    result.messages.append(f"Page {index + 1} skipped: " + " ".join(quality.issues))
                    continue
                records, page_text = self._records_from_image(bgr, f"{display_name}#page{index + 1}")
                all_records.extend(records)
                texts.append(page_text)
            result.ocr_text = "\n\n".join(texts)
            result.items = self._to_items(all_records)
            return result
        finally:
            pdf.close()

    # [121] Image OCR and Layout Repair — Preprocess -> Tesseract -> clean -> rule parsers -> merge with
    #     column-layout records -> fill durations.
    def _records_from_image(self, bgr: np.ndarray, image_name: str) -> tuple[list[dict], str]:
        processed = parser.preprocess_prescription(bgr)
        raw_text = parser.run_ocr(processed, ocr_timeout=self.settings.prescription_ocr_timeout_s, psm_modes=(6, 4, 11))
        clean = parser.normalize_text(preclean_ocr_text(raw_text))
        records = parser.extract_medications(clean, self.abbrev, self.known_name_lookup)
        for record in records:
            record["source_image"] = image_name

        lines_df = layout.tesseract_lines_for_layout(processed, ocr_timeout=self.settings.prescription_ocr_timeout_s)
        layout_records = layout.extract_layout_records(lines_df, image_name, self.abbrev, self.known_name_lookup)
        for record in layout_records:
            record["source_image"] = image_name
        if layout_records:
            merged = layout.merge_ocr_with_layout_repairs(pd.DataFrame(records), pd.DataFrame(layout_records))
            records = merged.to_dict("records")
        layout.repair_missing_durations(records, layout.extract_visual_durations(lines_df))
        return records, clean

    # ---------------------------------------------------------------- shaping
    # [122] Records to Prescription Items — Cleans each parsed record and converts it into a
    #     PrescriptionItem (name, strength, form, schedule).
    @staticmethod
    def _clean(value: Any) -> str | None:
        text = layout.clean_cell(value)
        return None if layout.is_blank_cell(text) else text

    def _to_items(self, records: list[dict]) -> list[PrescriptionItem]:
        items: list[PrescriptionItem] = []
        for record in records:
            name = self._clean(record.get("medicine_name"))
            if name:
                name = re.sub(r"[\[\]|_{}=]+", " ", name)
                name = re.sub(r"\s+[0-2](?:\s*[-\s]\s*[0-2]){1,3}.*$", "", re.sub(r"\s+", " ", name))
                name = trim_ocr_fragments(name.strip(" -:;,."))
            if not name or looks_like_field_label(name):
                continue
            strength_text = self._clean(record.get("strength"))
            form_text = self._clean(record.get("dosage_form_meaning")) or self._clean(record.get("dosage_form"))
            freq = self._clean(record.get("dose_frequency_abbreviation")) or self._clean(record.get("dose_frequency"))
            instructions = self._clean(record.get("instruction_meaning")) or self._clean(record.get("instructions"))
            items.append(
                PrescriptionItem(
                    record_number=len(items) + 1,
                    medicine_name=name,
                    normalized_name=self._clean(record.get("medicine_name_normalized")),
                    dosage_form=canonical_dosage_form(form_text) or canonical_dosage_form(record.get("raw_medicine_text")),
                    strength_text=strength_text,
                    strengths=[s.label() for s in parse_strengths(strength_text)],
                    dose_pattern=self._clean(record.get("dose_pattern")),
                    dose_pattern_meaning=self._clean(record.get("dose_pattern_meaning")),
                    frequency=freq,
                    frequency_meaning=self._clean(record.get("dose_frequency_meaning")),
                    duration=self._clean(record.get("duration")),
                    instructions=instructions,
                    raw_text=self._clean(record.get("raw_record_text")),
                )
            )
        return items


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is not None:
        return image
    return cv2.cvtColor(np.array(load_image_rgb(path).convert("RGB")), cv2.COLOR_RGB2BGR)

