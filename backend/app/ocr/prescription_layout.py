"""
File: backend/app/ocr/prescription_layout.py

Purpose:
Layout repair for wide prescriptions whose NAME / DOSE / DURATION /
INSTRUCTIONS fields sit in separate visual columns. Uses Tesseract word
positions to rebuild rows.

Some prescriptions place NAME / DOSE / DURATION / INSTRUCTIONS in separate visual
columns; plain Tesseract text order then merges or drops rows. These helpers
use Tesseract word boxes (PSM 11) to rebuild the rows and fill missing fields.

The PSM-11 line boxes are computed once per image and shared by the record
parser and the duration repair.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd
import pytesseract

from app.ocr.prescription_parser import build_record, dedupe_records

logger = logging.getLogger(__name__)


# [143] Cell and Label Helpers — Safe string conversion, token normalisation and removal of
#     NAME:/DOSE:/INSTRUCTIONS: labels.
def clean_cell(value: Any) -> str:
    """Return a safe stripped string for CSV cell values."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


def normalize_token(value: Any) -> str:
    """Normalize OCR tokens for robust label matching."""
    text = clean_cell(value).upper()
    return re.sub(r"[^A-Z0-9:+\-/]", "", text)


def normalize_for_dedupe(value: Any) -> str:
    """Normalize a row/text value for duplicate detection."""
    text = clean_cell(value).lower()
    return re.sub(r"[^a-z0-9]+", "", text)


def strip_label(text: str, label: str) -> str:
    """Remove a leading OCR label such as NAME:, DOSE:, or INSTRUCTIONS:."""
    if label == "name":
        pattern = r"^\s*(?:N\s*)?A?M?E\s*[:;.-]?\s*|^\s*NAME\s*[:;.-]?\s*"
    elif label == "dose":
        pattern = r"^\s*DOSE\s*[:;.-]?\s*"
    elif label == "duration":
        pattern = r"^\s*DURATION\s*[:;.-]?\s*"
    elif label == "instructions":
        pattern = r"^\s*INSTRUCTIONS?\s*[:;.-]?\s*"
    else:
        pattern = rf"^\s*{re.escape(label)}\s*[:;.-]?\s*"
    return re.sub(pattern, "", clean_cell(text), flags=re.IGNORECASE).strip(" -:;|,.")


def clean_medicine_label_text(text: str) -> str:
    """Clean the visual NAME column before sending it to build_record()."""
    cleaned = clean_cell(text)
    cleaned = re.sub(r"^\s*(?:NAME|NME|AME|NAE|NAM)\s*[:;.-]?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*(?:Rx|R/x)\s*[:;.-]?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:;|,.")
    return cleaned


def clean_instruction_text(text: str) -> str:
    cleaned = strip_label(text, "instructions")
    cleaned = re.sub(r"\bIF\s+FEVER\b", "if fever", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -:;|,.")
    return cleaned


def build_line_text(group: pd.DataFrame) -> str:
    """Join OCR words in left-to-right order."""
    return " ".join(clean_cell(x) for x in group.sort_values("left")["text"].tolist() if clean_cell(x))


# ---------------------------------------------------------------------------
# Layout-aware NAME / DOSE / DURATION / INSTRUCTIONS parser
# ---------------------------------------------------------------------------


# [144] Word Boxes to Lines — Tesseract (PSM 11) word boxes grouped into text lines with their page
#     coordinates.
def tesseract_lines_for_layout(processed, ocr_timeout: int = 60) -> pd.DataFrame:
    """
    Return line-level OCR boxes from Tesseract sparse text mode.

    PSM 11 keeps separated visual columns as separate lines on the provided image,
    which is exactly what is needed for the NAME / DOSE / DURATION layout.
    """
    all_lines: List[Dict[str, Any]] = []

    # PSM 11 is best for this wide prescription layout and is much faster than
    # running several page-segmentation modes again after the main OCR pass.
    for psm in (11,):
        try:
            data = pytesseract.image_to_data(
                processed,
                config=f"--oem 3 --psm {psm} -l eng",
                output_type=pytesseract.Output.DATAFRAME,
                timeout=ocr_timeout,
            )
        except Exception:
            continue

        if data is None or data.empty or "text" not in data.columns:
            continue

        data = data.dropna(subset=["text"]).copy()
        data["text"] = data["text"].astype(str).str.strip()
        data = data[data["text"] != ""].copy()
        if data.empty:
            continue

        required_cols = {"block_num", "par_num", "line_num", "left", "top", "width", "height"}
        if not required_cols.issubset(data.columns):
            continue

        data["right"] = data["left"].astype(float) + data["width"].astype(float)
        data["bottom"] = data["top"].astype(float) + data["height"].astype(float)
        data["cx"] = data["left"].astype(float) + data["width"].astype(float) / 2.0
        data["cy"] = data["top"].astype(float) + data["height"].astype(float) / 2.0

        for _, group in data.groupby(["block_num", "par_num", "line_num"], sort=False):
            text = build_line_text(group)
            if not text:
                continue
            all_lines.append(
                {
                    "text": text,
                    "norm": normalize_token(text),
                    "left": float(group["left"].min()),
                    "top": float(group["top"].min()),
                    "right": float(group["right"].max()),
                    "bottom": float(group["bottom"].max()),
                    "cy": float(group["cy"].mean()),
                    "psm": psm,
                }
            )

    if not all_lines:
        return pd.DataFrame()

    lines = pd.DataFrame(all_lines)

    # Deduplicate repeated PSM readings. Keep the first/best occurrence for each
    # similar text and visual y coordinate.
    kept: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int]] = set()
    for row in lines.sort_values(["psm", "cy", "left"]).to_dict("records"):
        key = (normalize_for_dedupe(row["text"]), int(round(float(row["cy"]) / 8.0)))
        if key in seen:
            continue
        seen.add(key)
        kept.append(row)

    return pd.DataFrame(kept).sort_values(["cy", "left"]).reset_index(drop=True)


# [145] Medicine Row Detection — Recognises medicine NAME rows and skips clinic, doctor and patient
#     lines.
def is_rx_medicine_name_line(line: Dict[str, Any], advice_y: float) -> bool:
    """Detect visual medicine rows, not header/patient/doctor NAME lines."""
    text = clean_cell(line.get("text"))
    upper = text.upper()
    left = float(line.get("left", 0.0))
    cy = float(line.get("cy", 0.0))

    if not text or cy >= advice_y:
        return False
    if left > 650:
        return False

    blocked = (
        "CLINIC NAME",
        "DOCTOR NAME",
        "PATIENT NAME",
        "QUALIFICATION",
        "REGISTRATION",
        "PRESCRIPTION DATE",
        "DIAGNOSIS",
    )
    if any(bad in upper for bad in blocked):
        return False

    # Handle normal NAME: and common OCR variants such as AME:.
    if not re.match(r"^\s*(?:NAME|NME|AME|NAE|NAM)\s*[:;.-]", upper):
        return False

    # A real medicine row almost always contains a dosage form or a strength.
    has_form = bool(re.search(r"\b(?:TAB|TABLET|CAP|CAPSULE|SYP|SYRUP|INJ|OINT|CREAM|GEL|DROPS?)\b", upper))
    has_strength = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:MG|MCG|G|GM|ML|IU|%)\b", upper))
    has_brandish_name = len(strip_label(text, "name")) >= 4
    return has_brandish_name and (has_form or has_strength or left < 260)


def value_after_label(text: str, label_regex: str) -> str:
    """Extract text after a label if present."""
    match = re.search(label_regex + r"\s*[:;.-]?\s*(.+)$", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip(" -:;|,.")
    return ""


# [146] Layout Record Extraction — Finds the ADVICE boundary and the medicine rows on the page.
def extract_layout_records(
    lines_df: pd.DataFrame,
    image_name: str,
    abbrev: Dict[str, Any],
    known_name_lookup: Optional[Callable[[str], Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    """
    Extract records from coordinate-based wide prescription layouts.

    This specifically fixes cases where plain OCR returns only a partial table,
    e.g. the supplied image where the four visual rows are spread across three
    columns.
    """
    if lines_df is None or lines_df.empty:
        return []

    lines = lines_df.to_dict("records")
    advice_y = float("inf")
    for line in lines:
        if re.match(r"^\s*ADVICE\b", clean_cell(line.get("text")), flags=re.IGNORECASE):
            advice_y = min(advice_y, float(line.get("cy", 0.0)))
    if advice_y == float("inf"):
        # Allow a generous bottom if ADVICE was not detected.
        advice_y = float(lines_df["cy"].max()) + 100.0

    medicine_lines = [line for line in lines if is_rx_medicine_name_line(line, advice_y)]
    medicine_lines = sorted(medicine_lines, key=lambda item: (float(item["cy"]), float(item["left"])))

    # Deduplicate the same medicine row detected by multiple PSMs.
    deduped_medicine_lines: List[Dict[str, Any]] = []
    for line in medicine_lines:
        if deduped_medicine_lines and abs(float(line["cy"]) - float(deduped_medicine_lines[-1]["cy"])) < 16:
            # Prefer the cleaner line: usually one with NAME: and more words.
            old = deduped_medicine_lines[-1]
            if len(clean_cell(line["text"])) > len(clean_cell(old["text"])):
                deduped_medicine_lines[-1] = line
        else:
            deduped_medicine_lines.append(line)
    medicine_lines = deduped_medicine_lines

    if len(medicine_lines) < 2:
        return []

    records: List[Dict[str, Any]] = []

    # [147] Row Band Collection — For each medicine row, gathers nearby lines and pulls out DOSE,
    #     DURATION and INSTRUCTIONS.
    for idx, med_line in enumerate(medicine_lines):
        med_y = float(med_line["cy"])
        prev_y = float(medicine_lines[idx - 1]["cy"]) if idx > 0 else med_y - 90.0
        next_y = float(medicine_lines[idx + 1]["cy"]) if idx + 1 < len(medicine_lines) else min(advice_y, med_y + 95.0)

        upper_y = max(0.0, (prev_y + med_y) / 2.0 if idx > 0 else med_y - 45.0)
        lower_y = (med_y + next_y) / 2.0 if idx + 1 < len(medicine_lines) else min(advice_y, med_y + 95.0)

        row_lines = [
            line for line in lines
            if upper_y <= float(line.get("cy", 0.0)) <= lower_y
            and float(line.get("cy", 0.0)) < advice_y
        ]

        # Include lines slightly above the medicine name when they are clearly in
        # the right-side dose/duration columns, which happens in the supplied image.
        row_lines.extend(
            line for line in lines
            if med_y - 35.0 <= float(line.get("cy", 0.0)) < upper_y
            and float(line.get("left", 0.0)) >= 650.0
            and float(line.get("cy", 0.0)) < advice_y
        )

        # Deduplicate row lines by text/y.
        unique_row_lines: List[Dict[str, Any]] = []
        row_seen: set[Tuple[str, int]] = set()
        for line in sorted(row_lines, key=lambda item: (float(item["cy"]), float(item["left"]))):
            key = (normalize_for_dedupe(line["text"]), int(round(float(line["cy"]) / 8.0)))
            if key not in row_seen:
                row_seen.add(key)
                unique_row_lines.append(line)

        medicine_text = clean_medicine_label_text(clean_cell(med_line["text"]))

        dose_bits: List[str] = []
        duration_bits: List[str] = []
        instruction_bits: List[str] = []

        # Also scan the medicine line itself because some Tesseract modes merge
        # NAME + DOSE + DURATION into one line.
        for line in unique_row_lines:
            text = clean_cell(line.get("text"))
            if not text:
                continue
            upper = text.upper()

            dose_value = value_after_label(text, r"\bDOSE\b")
            if dose_value or re.search(r"\b[0-9OoIl|]{1,2}\s*-\s*[0-9OoIl|]{1,2}\s*-\s*[0-9OoIl|]{1,2}\b", text):
                dose_bits.append("DOSE: " + (dose_value or text))

            duration_value = value_after_label(text, r"\bDURATION\b")
            if duration_value or "DURATION" in upper:
                duration_bits.append("DURATION: " + (duration_value or text))

            instruction_value = value_after_label(text, r"\bINSTRUCTIONS?\b")
            if instruction_value or "INSTRUCTION" in upper:
                instruction_bits.append(clean_instruction_text(instruction_value or text))

        # If the medicine line accidentally contains merged right-side labels, cut
        # them out after extracting their values.
        if re.search(r"\bDOSE\b", medicine_text, flags=re.IGNORECASE):
            dose_value = value_after_label(medicine_text, r"\bDOSE\b")
            if dose_value:
                dose_bits.append("DOSE: " + dose_value)
            medicine_text = re.split(r"\bDOSE\b", medicine_text, maxsplit=1, flags=re.IGNORECASE)[0].strip(" -:;|,.")
        if re.search(r"\bDURATION\b", medicine_text, flags=re.IGNORECASE):
            duration_value = value_after_label(medicine_text, r"\bDURATION\b")
            if duration_value:
                duration_bits.append("DURATION: " + duration_value)
            medicine_text = re.split(r"\bDURATION\b", medicine_text, maxsplit=1, flags=re.IGNORECASE)[0].strip(" -:;|,.")
        if re.search(r"\bINSTRUCTIONS?\b", medicine_text, flags=re.IGNORECASE):
            instruction_value = value_after_label(medicine_text, r"\bINSTRUCTIONS?\b")
            if instruction_value:
                instruction_bits.append(clean_instruction_text(instruction_value))
            medicine_text = re.split(r"\bINSTRUCTIONS?\b", medicine_text, maxsplit=1, flags=re.IGNORECASE)[0].strip(" -:;|,.")

        dose_line = " ".join(dict.fromkeys(bit for bit in dose_bits if bit))
        duration_line = " ".join(dict.fromkeys(bit for bit in duration_bits if bit))
        instruction_line = "; ".join(dict.fromkeys(bit for bit in instruction_bits if bit))
        details_line = " ".join(x for x in [dose_line, duration_line] if x)
        raw_record_text = " ".join(x for x in [medicine_text, details_line, instruction_line] if x)

        if not medicine_text:
            continue

        record = build_record(
            medicine_line=medicine_text,
            dose_line=details_line,
            instruction_line=instruction_line,
            raw_record_text=raw_record_text,
            abbrev=abbrev,
        )
        if not record:
            continue

        record["source_image"] = image_name
        record["record_number_in_image"] = len(records) + 1
        record["ocr_text"] = "\n".join(clean_cell(line.get("text")) for line in lines)
        record["error"] = ""
        records.append(record)

    return dedupe_records(records, known_name_lookup)


# [148] Completeness Scoring — Counts medicine rows and filled fields to compare two extraction results.
def usable_record_count(df: pd.DataFrame) -> int:
    """Count rows that contain a medicine name."""
    if df is None or df.empty or "medicine_name" not in df.columns:
        return 0
    return int(df["medicine_name"].fillna("").astype(str).str.strip().ne("").sum())



def is_blank_cell(value: Any) -> bool:
    """Return True for empty/None/NaN/None-like OCR cells."""
    text = clean_cell(value)
    return text == "" or text.lower() in {"none", "nan", "null", "na", "n/a"}


def dataframe_field_score(df: pd.DataFrame) -> int:
    """
    Score how complete a prescription extraction dataframe is.

    This is used because the normal OCR and the layout-aware OCR can both find
    the same number of medicines, but one may miss fields like duration. The
    older code only compared row counts, which is why one duration could stay
    blank for this prescription format.
    """
    if df is None or df.empty:
        return 0

    important_columns = [
        "medicine_name",
        "strength",
        "dose_pattern",
        "dose_pattern_meaning",
        "dose_frequency_abbreviation",
        "dose_frequency",
        "dose_frequency_meaning",
        "duration",
        "instruction_meaning",
    ]

    score = 0
    for column in important_columns:
        if column not in df.columns:
            continue
        score += int(df[column].apply(lambda value: not is_blank_cell(value)).sum())
    return score


# [149] Fill Missing Fields — Keeps the normal OCR rows and fills their blank fields from the layout
#     rows.
def fill_missing_fields_from_layout(ocr_part: pd.DataFrame, layout_part: pd.DataFrame) -> pd.DataFrame:
    """
    Keep the normal OCR rows, but fill blank fields from layout-aware rows.

    This is safer than always replacing the whole OCR result. It fixes cases
    like Aceclo-plus where normal OCR found the medicine and instruction but
    missed the duration, while the layout parser can read the visual duration
    column.
    """
    if ocr_part is None or ocr_part.empty:
        return layout_part
    if layout_part is None or layout_part.empty:
        return ocr_part

    output = ocr_part.reset_index(drop=True).copy()
    layout = layout_part.reset_index(drop=True).copy()

    fill_columns = [
        "medicine_name",
        "medicine_name_normalized",
        "raw_medicine_text",
        "dosage_form_meaning",
        "strength",
        "dose_pattern",
        "dose_pattern_meaning",
        "times_per_day_from_pattern",
        "dose_frequency_abbreviation",
        "dose_frequency",
        "dose_frequency_meaning",
        "dose_frequency_safe_check",
        "duration",
        "instruction_meaning",
    ]

    row_count = min(len(output), len(layout))
    for row_idx in range(row_count):
        for column in fill_columns:
            if column not in layout.columns:
                continue
            if column not in output.columns:
                output[column] = ""
            if is_blank_cell(output.at[row_idx, column]) and not is_blank_cell(layout.at[row_idx, column]):
                output.at[row_idx, column] = layout.at[row_idx, column]

    return output


# [150] Merge OCR and Layout Results — Chooses layout rows, merged rows or normal rows depending on rows
#     found and fields filled.
def merge_ocr_with_layout_repairs(ocr_df: pd.DataFrame, layout_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge normal OCR rows with layout-aware repairs.

    Old behavior:
        Use layout parser only when it finds more medicine rows.

    Corrected behavior:
        1. Use layout parser when it finds more medicine rows.
        2. When both parsers find the same number of rows, keep the normal OCR
           result but fill missing fields such as duration/instruction from the
           layout-aware result.
    """
    if layout_df is None or layout_df.empty:
        return ocr_df
    if ocr_df is None or ocr_df.empty:
        return layout_df

    output_parts: List[pd.DataFrame] = []
    all_images = sorted(
        set(ocr_df.get("source_image", pd.Series(dtype=str)).astype(str))
        | set(layout_df.get("source_image", pd.Series(dtype=str)).astype(str))
    )

    for image_name in all_images:
        ocr_part = (
            ocr_df[ocr_df["source_image"].astype(str) == image_name].copy()
            if "source_image" in ocr_df.columns else pd.DataFrame()
        )
        layout_part = (
            layout_df[layout_df["source_image"].astype(str) == image_name].copy()
            if "source_image" in layout_df.columns else pd.DataFrame()
        )

        ocr_count = usable_record_count(ocr_part)
        layout_count = usable_record_count(layout_part)
        ocr_score = dataframe_field_score(ocr_part)
        layout_score = dataframe_field_score(layout_part)

        if layout_count > ocr_count:
            chosen = layout_part
            logger.info("Layout-aware parser used for %s: %s rows instead of %s", image_name, layout_count, ocr_count)
        elif layout_count == ocr_count and layout_count > 0:
            chosen = fill_missing_fields_from_layout(ocr_part, layout_part)
            if dataframe_field_score(chosen) > ocr_score:
                logger.info("Layout-aware fields merged for %s", image_name)
        elif layout_score > ocr_score:
            chosen = layout_part
            logger.info("Layout-aware parser used for %s (field score %s > %s)", image_name, layout_score, ocr_score)
        else:
            chosen = ocr_part

        if not chosen.empty:
            chosen = chosen.reset_index(drop=True)
            chosen["record_number_in_image"] = range(1, len(chosen) + 1)
            output_parts.append(chosen)

    if not output_parts:
        return ocr_df
    return pd.concat(output_parts, ignore_index=True, sort=False)


# [151] Visual Duration Column — Reads durations from the right-hand DURATION column in medicine-row
#     order.
def extract_duration_value(text: str) -> str:
    """Extract a clean duration value such as '5 days' from OCR text."""
    text = clean_cell(text)
    text = re.sub(r"\s+", " ", text).strip()

    # Remove the label but keep the value.
    text = re.sub(r"^\s*DURATION\s*[:;.-]?\s*", "", text, flags=re.IGNORECASE)

    # OCR may produce DAY/DAYS, WEEK/WEEKS, MONTH/MONTHS.
    match = re.search(
        r"\b(\d{1,3})\s*(DAY|DAYS|WEEK|WEEKS|MONTH|MONTHS)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return ""

    number = match.group(1)
    unit = match.group(2).lower()
    if number == "1":
        unit = unit.rstrip("s")
    elif not unit.endswith("s"):
        unit += "s"
    return f"{number} {unit}"


def extract_visual_durations(lines_df: pd.DataFrame) -> List[str]:
    """
    Read durations directly from the visual DURATION column and return them in
    medicine-row order.

    This is a focused fallback for printed prescriptions with columns:
        NAME ...  DOSE ...  DURATION ...
                  ...       INSTRUCTIONS ...
    """
    if lines_df is None or lines_df.empty:
        return []

    lines = lines_df.to_dict("records")

    advice_y = float("inf")
    for line in lines:
        if re.match(r"^\s*ADVICE\b", clean_cell(line.get("text")), flags=re.IGNORECASE):
            advice_y = min(advice_y, float(line.get("cy", 0.0)))
    if advice_y == float("inf"):
        advice_y = float(lines_df["cy"].max()) + 100.0

    medicine_lines = [line for line in lines if is_rx_medicine_name_line(line, advice_y)]
    medicine_lines = sorted(medicine_lines, key=lambda item: (float(item["cy"]), float(item["left"])))

    # Deduplicate near-identical medicine rows.
    deduped_medicine_lines: List[Dict[str, Any]] = []
    for line in medicine_lines:
        if deduped_medicine_lines and abs(float(line["cy"]) - float(deduped_medicine_lines[-1]["cy"])) < 16:
            old = deduped_medicine_lines[-1]
            if len(clean_cell(line["text"])) > len(clean_cell(old["text"])):
                deduped_medicine_lines[-1] = line
        else:
            deduped_medicine_lines.append(line)
    medicine_lines = deduped_medicine_lines

    if not medicine_lines:
        return []

    duration_lines: List[Dict[str, Any]] = []
    seen_duration_keys: set[Tuple[str, int]] = set()
    for line in lines:
        text = clean_cell(line.get("text"))
        upper = text.upper()
        if float(line.get("cy", 0.0)) >= advice_y:
            continue

        # Duration is normally in the right column. Keep this loose enough for
        # resized or slightly shifted images.
        is_right_side = float(line.get("left", 0.0)) >= 500.0
        has_duration = "DURATION" in upper or bool(extract_duration_value(text))
        if is_right_side and has_duration:
            duration = extract_duration_value(text)
            if not duration:
                continue
            key = (duration.lower(), int(round(float(line.get("cy", 0.0)) / 8.0)))
            if key in seen_duration_keys:
                continue
            seen_duration_keys.add(key)
            line_copy = dict(line)
            line_copy["duration_value"] = duration
            duration_lines.append(line_copy)

    duration_lines = sorted(duration_lines, key=lambda item: (float(item["cy"]), float(item["left"])))

    durations_by_row: List[str] = []
    for idx, med_line in enumerate(medicine_lines):
        med_y = float(med_line["cy"])
        prev_y = float(medicine_lines[idx - 1]["cy"]) if idx > 0 else med_y - 90.0
        next_y = float(medicine_lines[idx + 1]["cy"]) if idx + 1 < len(medicine_lines) else min(advice_y, med_y + 95.0)

        upper_y = max(0.0, (prev_y + med_y) / 2.0 if idx > 0 else med_y - 45.0)
        lower_y = (med_y + next_y) / 2.0 if idx + 1 < len(medicine_lines) else min(advice_y, med_y + 95.0)

        candidates = [
            line for line in duration_lines
            if upper_y - 20.0 <= float(line.get("cy", 0.0)) <= lower_y + 20.0
        ]
        if not candidates:
            durations_by_row.append("")
            continue

        best = min(candidates, key=lambda line: abs(float(line.get("cy", 0.0)) - med_y))
        durations_by_row.append(clean_cell(best.get("duration_value")))

    return durations_by_row


# [152] Duration Repair — Fills blank durations from the visual column.
def repair_missing_durations(records: List[Dict[str, Any]], durations: List[str]) -> None:
    """Fill blank ``duration`` cells (in place) from the visual DURATION column."""
    for position, record in enumerate(records):
        if position >= len(durations):
            break
        value = clean_cell(durations[position])
        if value and is_blank_cell(record.get("duration")):
            record["duration"] = value
