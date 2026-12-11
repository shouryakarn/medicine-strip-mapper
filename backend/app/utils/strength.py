"""
File: backend/app/utils/strength.py

Purpose:
Parses medicine strengths (500 mg, 0.5 g, 60000 IU) and compares prescribed
strengths with those read from a strip.

"""

from __future__ import annotations

import re
from dataclasses import dataclass

# [111] Strength Parsing — Finds number + unit pairs and converts g/mcg to mg and units to IU.
_STRENGTH_RE = re.compile(
    r"(?<![\w.])(\d{1,6}(?:\.\d{1,3})?)\s*(mg|mcg|ug|g|gm|gms|iu|i\.u\.|units?|ml|%)(?![a-z])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Strength:
    value: float
    unit: str  # one of: mg, iu, ml, %

    def label(self) -> str:
        value = int(self.value) if float(self.value).is_integer() else round(self.value, 3)
        return f"{value} {self.unit}"


def _normalise(value: float, unit: str) -> Strength:
    unit = unit.lower().replace(".", "")
    if unit in {"g", "gm", "gms"}:
        return Strength(value * 1000.0, "mg")
    if unit in {"mcg", "ug"}:
        return Strength(value / 1000.0, "mg")
    if unit in {"iu", "unit", "units"}:
        return Strength(value, "iu")
    return Strength(value, unit)


def parse_strengths(text: object) -> list[Strength]:
    """Return every strength mentioned in ``text`` (duplicates removed, order kept)."""
    if text is None:
        return []
    found: list[Strength] = []
    for match in _STRENGTH_RE.finditer(str(text)):
        try:
            strength = _normalise(float(match.group(1)), match.group(2))
        except ValueError:
            continue
        if strength.value > 0 and strength not in found:
            found.append(strength)
    return found


# [112] Strength Comparison — Returns match, partial, mismatch or unknown; also accepts unit-less
#     numbers and combined totals.
def _close(a: Strength, b: Strength, tolerance: float) -> bool:
    if a.unit != b.unit:
        return False
    return abs(a.value - b.value) <= max(a.value, b.value) * tolerance


def compare_strengths(
    prescribed: list[Strength],
    observed: list[Strength],
    observed_numbers: list[float] | None = None,
    tolerance: float = 0.02,
) -> tuple[float | None, str]:
    """Compare prescribed strengths with those seen on a strip.

    Returns ``(score, verdict)`` where score is ``None`` when either side is
    unknown. Verdicts: ``match``, ``partial``, ``mismatch``, ``unknown``.

    ``observed_numbers`` are unit-less numbers judged to be plausible strengths
    (next to the brand name, or a known strength of the ingredient:
    ``Dolo 650``, ``Atorva 40``).
    """
    if not prescribed:
        return None, "unknown"
    if not observed and not observed_numbers:
        return None, "unknown"

    def seen(p: Strength) -> bool:
        if any(_close(p, o, tolerance) for o in observed):
            return True
        return p.unit == "mg" and any(abs(p.value - n) <= max(p.value, n) * tolerance for n in (observed_numbers or []))

    hits = sum(1 for p in prescribed if seen(p))
    if hits == len(prescribed):
        return 1.0, "match"
    # A combined strength such as "625 mg" for 500 mg + 125 mg also counts.
    if len(observed) >= 2 and len(prescribed) == 1:
        total = sum(o.value for o in observed if o.unit == prescribed[0].unit)
        if _close(prescribed[0], Strength(total, prescribed[0].unit), tolerance):
            return 1.0, "match"
    if hits:
        return 0.5, "partial"
    # Something strength-like is readable on the strip but none of it is the
    # prescribed strength (e.g. prescribed 500 mg, strip shows "Mox 250").
    return 0.0, "mismatch"
