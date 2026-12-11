"""
File: backend/app/services/strip_service.py

Purpose:
Turns one medicine strip image into a StripProfile: quality check, orientation,
OCR, then ingredients, brand, strength and dosage form.

Steps: quality check -> orientation -> OCR (adaptive rotations) -> ingredient,
brand, strength and dosage-form extraction -> composition decision.

Composition precedence (safest first):
1. ingredient names printed on the strip (strict OCR match), completed by a
   targeted search for a missing combination partner;
2. a dataset brand found in the text whose composition *contains* the printed
   ingredients (fills in a partner OCR missed);
3. brand only, when no ingredient name was readable.
A brand whose composition conflicts with the printed ingredients is ignored.
"""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import cv2

from app.core.config import Settings
from app.models.schemas import IngredientEvidenceModel, QualityReportModel, StripProfile
from app.ocr.strip_ocr import StripOcrEngine
from app.services.medicine_service import BrandHit, IngredientEvidence, MedicineResolver
from app.utils.image_validation import assess_image, assess_ocr_text
from app.utils.strength import parse_strengths
from app.utils.text_normalizer import count_dosage_forms, normalize_text

logger = logging.getLogger(__name__)


# [65] OCR Digit Fixes — Pack-count words to ignore, and fixing digits misread as letters ("5OO" ->
#     "500").
PACK_COUNT_WORDS = {"tablet", "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps", "strip", "strips", "x", "s"}


def _fix_ocr_digits(token: str) -> str:
    """'5OO' / '5oo' / '1O0' -> digits when the token starts with a digit."""
    if token[:1].isdigit() and re.fullmatch(r"\d[\doOlI]*", token):
        return token.translate(str.maketrans("oOlI", "0011"))
    return token


# [66] Unit-less Strength Numbers — Finds numbers such as "Dolo 650" or "Atorva 40" that are likely
#     strengths, skipping pack counts.
def strength_numbers(texts: list[str], stems: list[str], known: set[float]) -> list[float]:
    """Unit-less numbers on the strip that are plausible strengths.

    * a number right after a detected brand (``Paracip-650`` -> 650), or
    * a number that is a known strength of a detected ingredient in the
      database (``Atorva 40`` -> 40 for atorvastatin), unless it is a pack
      count (``10 tablets``, ``x 10``).
    """
    numbers: list[float] = []

    def add(value: float) -> None:
        if value > 0 and value not in numbers:
            numbers.append(value)

    for text in texts:
        tokens = [_fix_ocr_digits(t) for t in normalize_text(text).split()]
        norm = " ".join(tokens)
        for stem in stems:
            for match in re.finditer(rf"\b{re.escape(stem)}\s+(\d{{1,5}}(?:\.\d+)?)\b", norm):
                add(float(match.group(1)))
        for i, token in enumerate(tokens):
            if not re.fullmatch(r"\d{1,5}(?:\.\d+)?", token):
                continue
            value = float(token)
            if value not in known:
                continue
            following = tokens[i + 1] if i + 1 < len(tokens) else ""
            previous = tokens[i - 1] if i > 0 else ""
            if following in PACK_COUNT_WORDS or previous == "x":
                continue
            add(value)
    return numbers


# [67] Composition Decision: Unclear Spellings — An OCR spelling equally close to two ingredients is
#     settled by a brand on the strip, else flagged.
def decide_composition(
    resolver: MedicineResolver,
    evidence: dict[str, IngredientEvidence],
    brands: list[BrandHit],
) -> tuple[list[str], str, BrandHit | None, list[str]]:
    """Combine ingredient evidence and brand hits into one composition."""
    notes: list[str] = []
    usable_brands = [b for b in brands if len(b.compositions) == 1]
    chosen_brand: BrandHit | None = None

    # An OCR spelling equally close to two ingredients (pantoprazole/lansoprazole
    # for "fenioprazole") is settled by a brand printed on the same strip;
    # otherwise the evidence is downgraded and flagged.
    for name in [n for n, e in evidence.items() if e.alternatives]:
        ev = evidence[name]
        for brand in usable_brands:
            composition = set(brand.compositions[0])
            if name in composition:
                ev.alternatives = set()
                break
            options = ev.alternatives & (composition - set(evidence))
            if len(options) == 1:
                replacement = options.pop()
                notes.append(
                    f"OCR spelling '{ev.samples[0] if ev.samples else name}' is equally close to {name} and "
                    f"{replacement}; brand '{brand.stem}' on the strip indicates {replacement}."
                )
                evidence.pop(name)
                evidence[replacement] = IngredientEvidence(
                    ingredient=replacement, count=ev.count, best_distance=ev.best_distance, tier=ev.tier, samples=ev.samples
                )
                break
        else:
            ev.tier = "relaxed"
            notes.append(
                f"OCR spelling '{ev.samples[0] if ev.samples else name}' is equally close to {name} and "
                f"{', '.join(sorted(ev.alternatives))}; please verify."
            )
    detected = set(evidence)

    # [68] Composition Decision: Ingredients Found — Printed ingredients are used; a brand containing
    #     them may add a missed partner; conflicting brands are ignored.
    if detected:
        source = "ocr_with_partner" if any(e.tier == "partner" for e in evidence.values()) else "ocr"
        for brand in usable_brands:
            composition = set(brand.compositions[0])
            if composition == detected:
                chosen_brand = brand
                break
            if detected < composition:
                # The brand explains the printed ingredients and adds the missing ones.
                missing = sorted(composition - detected)
                notes.append(
                    f"Brand '{brand.stem}' indicates additional ingredient(s) {', '.join(missing)} not read by OCR."
                )
                for ingredient in missing:
                    evidence[ingredient] = IngredientEvidence(ingredient=ingredient, count=brand.count, tier="brand")
                chosen_brand = brand
                source = "ocr_with_brand"
                break
        if chosen_brand is None:
            conflicting = [b.stem for b in usable_brands if not set(b.compositions[0]) & detected]
            if conflicting:
                notes.append(f"Ignored brand name(s) inconsistent with printed ingredients: {', '.join(conflicting[:3])}.")
        return sorted(evidence), source, chosen_brand, notes

    # [69] Composition Decision: Brand Only — With no readable ingredient, a brand's composition is used
    #     only with strong (exact, repeated or long) evidence.
    # No ingredient name readable: accept a brand only with repeated or exact evidence.
    for brand in usable_brands:
        if brand.exact and (brand.count >= 2 or len(brand.stem) >= 6):
            for ingredient in brand.compositions[0]:
                evidence[ingredient] = IngredientEvidence(ingredient=ingredient, count=brand.count, tier="brand")
            notes.append(f"Ingredients inferred from brand name '{brand.stem}' (no ingredient name was legible).")
            return sorted(evidence), "brand", brand, notes
    return [], "none", None, notes


# [70] Strip Service Setup — Keeps the OCR engine, the medicine resolver and the settings.
class StripService:
    def __init__(self, engine: StripOcrEngine, resolver: MedicineResolver, settings: Settings) -> None:
        self.engine = engine
        self.resolver = resolver
        self.settings = settings

    # [71] Strip Image Validation — Runs the image quality check; rejected images stop here with a
    #     request for a better photo.
    def process(self, image_path: Path, image_name: str, work_dir: Path) -> StripProfile:
        started = time.perf_counter()
        profile = StripProfile(image_name=image_name, stored_name=image_path.name)
        try:
            quality = assess_image(image_path, "strip", self.settings)
        except Exception as exc:
            profile.status = "error"
            profile.messages.append(f"The file could not be opened as an image ({exc}).")
            return profile
        profile.quality = QualityReportModel(**quality.to_dict())
        if quality.status == "rejected":
            profile.status = "rejected"
            profile.messages.extend(quality.issues)
            profile.messages.append("Please upload a clearer, closer photo of this strip.")
            return profile

        # [72] Orientation Correction — Background removal, de-skew and VGG16 rotation; saves the
        #     oriented image for the results page.
        oriented = self.engine.orient(image_path)
        profile.fine_angle = round(oriented.fine_angle, 2)
        profile.vgg_angle = oriented.vgg_angle
        oriented_name = f"{image_path.stem}_oriented.png"
        cv2.imwrite(str(work_dir / oriented_name), oriented.image_bgr)
        profile.oriented_name = oriented_name

        # [73] Adaptive Rotation OCR — Reads rotations in turn and stops early once a clear ingredient
        #     or exact brand is found.
        order = [0, 180, 90, 270]
        texts: dict[int, str] = {}
        evidence: dict[str, IngredientEvidence] = {}
        brands: list[BrandHit] = []
        for angle in order:
            text, _boxes = self.engine.read_rotation(oriented.image_bgr, angle)
            texts[angle] = text
            if self.settings.strip_ocr_rotations == "adaptive":
                evidence = self.resolver.detect_ingredients(list(texts.values()))
                strict_found = any(e.tier == "strict" for e in evidence.values())
                if strict_found:
                    break
                brands = self.resolver.detect_brands(list(texts.values()))
                if any(b.exact and len(b.compositions) == 1 for b in brands) and angle in (0, 180) and len(texts) >= 2:
                    break
        profile.rotations_read = list(texts.keys())
        profile.ocr_texts = {str(a): t for a, t in texts.items()}
        self.interpret(profile, quality.warnings)
        profile.processing_seconds = round(time.perf_counter() - started, 2)
        return profile

    # [74] OCR Readability Check — Stops with "ocr_failed" when OCR produced too little real text.
    def interpret(self, profile: StripProfile, quality_warnings: list[str] | None = None) -> StripProfile:
        """Turn the OCR texts of a strip into ingredients, brand, strengths and form."""
        all_texts = list(profile.ocr_texts.values())
        ocr = assess_ocr_text(all_texts, self.settings.min_ocr_chars)
        profile.ocr_readable = ocr.readable
        profile.ocr_quality = ocr.quality
        if not ocr.readable:
            profile.status = "ocr_failed"
            profile.messages.append(f"{ocr.message} Please upload a clearer photo showing the printed side of the strip.")
            return profile

        # [75] Ingredient and Brand Detection — Finds ingredients, searches for a missing combination
        #     partner, finds brands and decides the composition.
        evidence = self.resolver.detect_ingredients(all_texts)
        if evidence:
            self.resolver.complete_with_partners(evidence, all_texts)
        brands = self.resolver.detect_brands(all_texts)
        ingredients, source, brand, notes = decide_composition(self.resolver, evidence, brands)
        profile.ingredients = ingredients
        profile.composition_source = source
        profile.composition_in_database = bool(ingredients) and self.resolver.repo.is_known_composition(tuple(ingredients))
        profile.ingredient_evidence = [
            IngredientEvidenceModel(ingredient=e.ingredient, count=e.count, tier=e.tier, samples=e.samples)
            for e in sorted(evidence.values(), key=lambda e: e.ingredient)
        ]
        profile.messages.extend(notes)
        if brand:
            profile.brand = brand.stem
            profile.brand_products = brand.product_names
        # [76] Strength and Dosage Form Extraction — Parses strengths with units, unit-less strength
        #     numbers and the most frequent form word; adds notes.
        profile.strengths = [s.label() for s in parse_strengths(" ".join(all_texts))]
        known: set[float] = set()
        for ingredient in ingredients:
            known |= self.resolver.known_strengths(ingredient)
        profile.strength_numbers = strength_numbers(all_texts, [b.stem for b in brands], known)
        forms = count_dosage_forms(" ".join(all_texts))
        if forms:
            profile.dosage_form = max(forms.items(), key=lambda kv: kv[1])[0]
        if not ingredients:
            profile.messages.append("No active ingredient or known brand could be read from this strip.")
        elif not profile.composition_in_database:
            profile.messages.append("This ingredient combination does not appear in the medicine database.")
        if quality_warnings:
            profile.messages.extend(quality_warnings)
        return profile
