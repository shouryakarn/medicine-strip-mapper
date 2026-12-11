"""
File: backend/app/utils/text_normalizer.py

Purpose:
Text helpers shared by the strip and prescription pipelines: normalisation, OCR
spelling tolerance and dosage-form words.

"""

from __future__ import annotations

import re
import unicodedata

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_SPACES = re.compile(r"\s+")


# [108] Text Normalisation — Lower-case ASCII text with only letters, digits and single spaces.
def normalize_text(value: object) -> str:
    """Lower-case, strip accents and keep only ``[a-z0-9 ]`` single-spaced."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = _NON_ALNUM.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


# [109] OCR Spelling Tolerance — How many letter mistakes are allowed for a word of a given length
#     (strict and relaxed).
def allowed_edit_distance(length: int) -> int:
    """OCR edit tolerance for a word of ``length`` characters (strict tier).

    Short words must match exactly; longer words tolerate a few OCR slips such as
    ``Pantoprazoie`` -> ``pantoprazole``.
    """
    if length <= 4:
        return 0
    if length <= 7:
        return 1
    if length <= 11:
        return 2
    return 3


def relaxed_edit_distance(length: int) -> int:
    """Looser tolerance used only when the strict tier finds nothing."""
    if length < 8:
        return allowed_edit_distance(length)
    return max(allowed_edit_distance(length), int(length * 0.34))


# [110] Dosage-Form Detection — Maps words such as Tab/Caps/Syp to a form category and counts them in
#     strip text.
DOSAGE_FORM_PATTERNS: list[tuple[str, str]] = [
    ("tablet", r"\b(?:tab|tabs|tablet|tablets|tablete?s?)\b"),
    ("capsule", r"\b(?:cap|caps|capsule|capsules)\b"),
    ("syrup", r"\b(?:syp|syr|syrup|suspension|susp|oral solution|liquid)\b"),
    ("injection", r"\b(?:inj|injection|vial|ampoule)\b"),
    ("topical", r"\b(?:cream|gel|ointment|oint|lotion)\b"),
    ("drops", r"\b(?:drop|drops)\b"),
    ("spray", r"\b(?:spray|nasal spray)\b"),
    ("sachet", r"\b(?:sachet|powder)\b"),
    ("inhaler", r"\b(?:inhaler|rotacap|respule)\b"),
]


def canonical_dosage_form(text: object) -> str | None:
    """Map a free-text dosage form (``Tab``, ``Capsules`` ...) to a category."""
    norm = normalize_text(text)
    if not norm:
        return None
    for name, pattern in DOSAGE_FORM_PATTERNS:
        if re.search(pattern, norm):
            return name
    return None


def count_dosage_forms(text: object) -> dict[str, int]:
    """Count dosage-form words in OCR text (used for strips)."""
    norm = normalize_text(text)
    counts: dict[str, int] = {}
    for name, pattern in DOSAGE_FORM_PATTERNS:
        hits = len(re.findall(pattern, norm))
        if hits:
            counts[name] = hits
    return counts
