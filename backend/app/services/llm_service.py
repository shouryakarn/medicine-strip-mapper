"""
File: backend/app/services/llm_service.py

Purpose:
Optional Google Gemini fallback. Called only when the rule-based steps are
stuck; every proposal is verified against the medicine database and the OCR
text before use.

The LLM is *not* the OCR engine and *not* the medicine database. It is called
only when the deterministic pipeline is stuck:

* a prescription medicine name cannot be resolved from the database,
* a strip's OCR text yields no recognisable ingredient or brand,
* the prescription parser finds no medicine lines in otherwise readable text.

Every call is batched per analysis, capped by ``llm_max_calls_per_analysis``,
cached on disk by content hash, and returns *proposals only*. The callers verify
each proposal against the medicine database and the original OCR text before
using it (``verify_proposal`` / ``verify_prescription_line`` below); unverifiable
proposals are discarded and the item is marked for manual verification.

The LLM may only *read* what is in the text. A proposal is accepted when:

* a proposed brand name is (a) visible in the OCR text and (b) maps to exactly
  one composition in the medicine database -> the database composition is used;
* or every proposed ingredient (a) is a known canonical ingredient in the
  database vocabulary and (b) is visible in the OCR text.

Strengths proposed by the LLM are never used; strengths always come from the
rule-based parsers.

Gemini is asked for JSON that follows the Pydantic schema of each task
(``response_mime_type="application/json"`` + ``response_json_schema``) and the
reply is validated with that same Pydantic model.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path

from pydantic import BaseModel, ValidationError
from rapidfuzz import fuzz

from app.core.config import Settings
from app.database import brand_stem
from app.models.schemas import IngredientEvidenceModel, PrescriptionItem, PrescriptionResult, StripProfile
from app.services.medicine_service import MedicineResolver
from app.utils.strength import parse_strengths
from app.utils.text_normalizer import canonical_dosage_form, normalize_text

logger = logging.getLogger(__name__)

# [153] Prompt and Reply Schemas — Rules given to Gemini and the Pydantic schemas its JSON replies must
#     follow.
SYSTEM_PROMPT = (
    "You help a pharmacy tool read noisy OCR text from printed prescriptions and "
    "medicine strip packaging. Your answers are checked against a medicine database "
    "and the OCR text, so precision matters more than recall.\n"
    "Rules:\n"
    "- Report only names that are actually written in the given text, correcting "
    "obvious OCR misspellings (e.g. 'Pantoprazoie' -> 'Pantoprazole').\n"
    "- Never add an active ingredient, strength or composition from general "
    "knowledge that is not visible in the text. If only a brand name is visible, "
    "return the brand name and leave the ingredient list empty.\n"
    "- If you are not sure, return empty fields rather than guessing.\n"
    "- Reply with JSON only, following the given schema."
)


class MedicineNameProposal(BaseModel):
    id: str
    brand_name: str | None = None
    active_ingredients: list[str] = []
    strengths: list[str] = []
    note: str | None = None


class MedicineNameProposals(BaseModel):
    items: list[MedicineNameProposal]


class PrescriptionLine(BaseModel):
    medicine_name: str
    strength: str | None = None
    dosage_form: str | None = None
    frequency: str | None = None
    duration: str | None = None
    instructions: str | None = None


class PrescriptionLines(BaseModel):
    lines: list[PrescriptionLine]


# [154] Call Budget — Caps the number of Gemini calls per analysis.
class CallBudget:
    """Per-analysis cap on LLM calls."""

    def __init__(self, max_calls: int) -> None:
        self.remaining = max_calls
        self.used = 0

    def take(self) -> bool:
        if self.remaining <= 0:
            return False
        self.remaining -= 1
        self.used += 1
        return True


# [155] Gemini Client Setup — Holds the settings, cache folder and (lazily created) Gemini client.
class LLMService:
    """Gemini client wrapper. ``client`` can be injected (tests use a fake)."""

    provider = "Google Gemini"

    def __init__(self, settings: Settings, client=None) -> None:
        self.settings = settings
        self._client = client
        self._cache_dir = Path(settings.cache_dir) / "llm"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.last_error: str | None = None

    @property
    def available(self) -> bool:
        return self._client is not None or self.settings.llm_available

    @property
    def model(self) -> str:
        return self.settings.gemini_model

    def _get_client(self):
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=int(self.settings.llm_timeout_s * 1000)),
            )
        return self._client

    # ------------------------------------------------------------- plumbing
    # [156] Response Cache — Cache file name from a hash of task, model and input, so repeated inputs
    #     cost no call.
    def _cache_path(self, task: str, payload: dict) -> Path:
        digest = hashlib.sha256(
            json.dumps({"task": task, "model": self.model, "payload": payload}, sort_keys=True).encode()
        ).hexdigest()[:24]
        return self._cache_dir / f"{task}_{digest}.json"

    # [157] Gemini Request and Error Handling — Checks cache and budget, asks for schema-shaped JSON,
    #     handles API errors and validates the reply.
    def _call(self, task: str, prompt: str, schema: type[BaseModel], payload: dict, budget: CallBudget):
        if not self.available:
            return None
        cache_path = self._cache_path(task, payload)
        if cache_path.exists():
            try:
                return schema.model_validate_json(cache_path.read_text(encoding="utf-8"))
            except ValidationError:
                cache_path.unlink(missing_ok=True)
        if not budget.take():
            logger.info("LLM call budget exhausted; skipping %s", task)
            return None

        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
            temperature=0.0,
            max_output_tokens=8000,
        )
        try:
            response = self._get_client().models.generate_content(model=self.model, contents=prompt, config=config)
        except errors.ClientError as exc:  # 4xx: bad key, quota, unknown model, ...
            if exc.code in (401, 403):
                self.last_error = "Gemini API key was rejected."
            elif exc.code == 429:
                self.last_error = "Gemini API quota or rate limit reached."
            elif exc.code == 404:
                self.last_error = f"Gemini model '{self.model}' was not found; check MEDMAP_GEMINI_MODEL."
            else:
                self.last_error = f"Gemini API error {exc.code}."
            logger.warning("%s %s", self.last_error, exc.message or "")
            return None
        except errors.APIError as exc:  # 5xx and other API failures
            self.last_error = f"Gemini API error {exc.code}."
            logger.warning("%s %s", self.last_error, exc.message or "")
            return None
        except Exception as exc:  # network errors, timeouts
            self.last_error = "Could not reach the Gemini API."
            logger.warning("%s (%s)", self.last_error, exc)
            return None

        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            logger.warning("Gemini blocked the %s request (%s)", task, feedback.block_reason)
            return None
        text = getattr(response, "text", None)
        if not text:
            finish = response.candidates[0].finish_reason if getattr(response, "candidates", None) else None
            logger.warning("Gemini returned no text for %s (finish_reason=%s)", task, finish)
            return None
        try:
            parsed = schema.model_validate_json(text)
        except ValidationError as exc:
            logger.warning("Gemini reply for %s did not match the schema: %s", task, exc.errors()[:2])
            return None
        with self._lock:
            cache_path.write_text(parsed.model_dump_json(), encoding="utf-8")
        logger.info("Gemini %s call completed (model %s)", task, self.model)
        return parsed

    # ---------------------------------------------------------------- tasks
    # [158] Gemini Tasks — Three prompts: unresolved prescription names, unreadable strip text,
    #     prescription lines.
    def interpret_medicine_names(self, items: list[dict], budget: CallBudget) -> list[MedicineNameProposal]:
        """``items``: ``[{"id", "text", "context"}]`` with unresolved prescription names."""
        if not items:
            return []
        payload = {"items": items}
        prompt = (
            "These medicine lines were read by OCR from a digitally generated prescription "
            "but could not be matched to a medicine database. For each item, give the brand "
            "name (if the text is a brand) and the active ingredient names that are written "
            "in the text, with OCR spelling corrected. Use the same id.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=1)
        )
        result = self._call("names", prompt, MedicineNameProposals, payload, budget)
        return list(result.items) if result else []

    def interpret_strip_texts(self, strips: list[dict], budget: CallBudget) -> list[MedicineNameProposal]:
        """``strips``: ``[{"id", "ocr_text"}]``; OCR from several rotations of one strip."""
        if not strips:
            return []
        payload = {"strips": strips}
        prompt = (
            "Each entry is OCR output from a photo of a medicine blister strip, read at several "
            "rotations (separated by ' || '); most of it is noise. Identify the brand name and "
            "the active ingredient names (with strengths) that are printed on the strip, "
            "correcting OCR misspellings. Use the same id; return empty fields if nothing "
            "is legible.\n\n" + json.dumps(payload, ensure_ascii=False, indent=1)
        )
        result = self._call("strips", prompt, MedicineNameProposals, payload, budget)
        return list(result.items) if result else []

    def extract_prescription_lines(self, ocr_text: str, budget: CallBudget) -> list[PrescriptionLine]:
        """Fallback when the rule-based parser finds no medicine lines."""
        if not ocr_text.strip():
            return []
        payload = {"ocr_text": ocr_text[:6000]}
        prompt = (
            "Below is OCR text from a digitally generated prescription. List every prescribed "
            "medicine line exactly as written (medicine name, strength, dosage form, frequency, "
            "duration, instructions). Ignore clinic, doctor, patient, diagnosis and advice "
            "text.\n\n" + payload["ocr_text"]
        )
        result = self._call("prescription", prompt, PrescriptionLines, payload, budget)
        return list(result.lines) if result else []


    # ------------------------------------------- apply verified proposals
    # Called by the analysis service only for items the deterministic steps
    # could not handle. Each proposal is verified before anything is changed.
    # [159] Strip Fallback — For readable strips with no ingredients: asks Gemini, verifies, then fills
    #     the strip's ingredients.
    def fill_strip_ingredients(self, strips: list[StripProfile], resolver: MedicineResolver, budget: CallBudget) -> None:
        """Readable strips with no recognised ingredient or brand."""
        pending = [s for s in strips if s.status == "ok" and not s.ingredients]
        if not pending or not self.available:
            return
        payload = [{"id": s.stored_name, "ocr_text": " || ".join(s.ocr_texts.values())[:3000]} for s in pending]
        proposals = {p.id: p for p in self.interpret_strip_texts(payload, budget)}
        for strip in pending:
            proposal = proposals.get(strip.stored_name)
            if not proposal:
                continue
            text = " ".join(strip.ocr_texts.values())
            verified = verify_proposal(proposal, text, resolver, ingredient_threshold=75, brand_threshold=85)
            strip.llm_used = True
            if not verified:
                strip.messages.append("Gemini's reading of this strip could not be verified and was discarded.")
                continue
            ingredients, explanation = verified
            strip.ingredients = list(ingredients)
            strip.composition_source = "llm_verified"
            strip.composition_in_database = resolver.repo.is_known_composition(ingredients)
            strip.ingredient_evidence = [IngredientEvidenceModel(ingredient=i, count=1, tier="llm") for i in ingredients]
            strip.messages = [m for m in strip.messages if not m.startswith("No active ingredient")]
            strip.messages.append(f"Ingredients identified from the {explanation}.")

    # [160] Prescription Name Fallback — For unresolved prescription names: asks Gemini, verifies, then
    #     fills the item's ingredients.
    def fill_item_ingredients(self, items: list[PrescriptionItem], resolver: MedicineResolver, budget: CallBudget) -> None:
        """Prescription items whose name was not found in the database."""
        pending = [i for i in items if not i.ingredients]
        if not pending or not self.available:
            return
        payload = [
            {"id": str(i.record_number), "text": i.medicine_name, "context": (i.raw_text or "")[:300]} for i in pending
        ]
        proposals = {p.id: p for p in self.interpret_medicine_names(payload, budget)}
        for item in pending:
            proposal = proposals.get(str(item.record_number))
            if not proposal:
                continue
            source_text = f"{item.medicine_name} {item.raw_text or ''}"
            verified = verify_proposal(proposal, source_text, resolver, ingredient_threshold=85, brand_threshold=90)
            if not verified:
                item.notes.append("Gemini's interpretation could not be verified against the database and was discarded.")
                continue
            ingredients, explanation = verified
            item.ingredients = list(ingredients)
            item.resolution_source = "llm_verified"
            item.resolution_verified = True
            item.notes = [n for n in item.notes if not n.startswith("Medicine not found")]
            item.notes.append(f"Identified from the {explanation}.")

    # [161] Prescription Line Fallback — When parsing found no lines: asks Gemini for lines and keeps
    #     those visible in the OCR text.
    def fill_prescription_lines(self, prescription: PrescriptionResult, budget: CallBudget) -> None:
        """Readable prescription text in which the rule-based parser found no medicine lines."""
        if not self.available:
            return
        lines = self.extract_prescription_lines(prescription.ocr_text, budget)
        for line in lines:
            fields = verify_prescription_line(line, prescription.ocr_text)
            if not fields:
                continue
            item = PrescriptionItem(
                record_number=len(prescription.items) + 1,
                medicine_name=fields["medicine_name"],
                strength_text=fields["strength"],
                strengths=[s.label() for s in parse_strengths(fields["strength"])],
                dosage_form=fields["dosage_form"] or canonical_dosage_form(line.medicine_name),
                frequency=fields["frequency"],
                duration=fields["duration"],
                instructions=fields["instructions"],
                notes=["Line located with Gemini assistance (rule-based parser found no medicine lines)."],
            )
            prescription.items.append(item)
        if prescription.items:
            prescription.llm_used = True
            prescription.messages.append("Medicine lines were located with Gemini assistance and checked against the OCR text.")


# ============================================================== verification

# [162] Visibility Checks — Checks that a proposed term really appears in the OCR text (fuzzy or exact).
def _visible(term: str, text: str, threshold: float) -> bool:
    term_n, text_n = normalize_text(term), normalize_text(text)
    if len(term_n) < 4 or not text_n:
        return False
    return fuzz.partial_ratio(term_n, text_n) >= threshold


def _present(term: str | None, text: str) -> str | None:
    """Short fields (``BD``, ``5 days``) must appear verbatim (after normalisation)."""
    if not term:
        return None
    term_n = normalize_text(term)
    return term.strip() if term_n and f" {term_n} " in f" {normalize_text(text)} " else None


# [163] Proposal Verification — Accepts a brand visible in the text with one database composition, or
#     known visible ingredients.
def verify_proposal(
    proposal: MedicineNameProposal,
    source_text: str,
    resolver: MedicineResolver,
    *,
    ingredient_threshold: float,
    brand_threshold: float,
) -> tuple[tuple[str, ...], str] | None:
    """Return ``(ingredients, explanation)`` for an acceptable proposal, else ``None``."""
    repo = resolver.repo
    if proposal.brand_name:
        stem = brand_stem(proposal.brand_name)
        if stem and _visible(stem, source_text, brand_threshold):
            compositions = repo.compositions_for_stem(stem)
            if len(compositions) == 1:
                ingredients = next(iter(compositions))
                return ingredients, f"brand '{stem}' read with Gemini assistance, composition from the medicine database"

    if proposal.active_ingredients:
        canonical: list[str] = []
        for name in proposal.active_ingredients:
            ingredient = repo.canonical_ingredient(name)
            if ingredient is None or not _visible(name, source_text, ingredient_threshold):
                return None
            if ingredient not in canonical:
                canonical.append(ingredient)
        if canonical:
            return tuple(sorted(canonical)), "ingredient names read with Gemini assistance and found in the database vocabulary"
    return None


# [164] Line Verification — Keeps a proposed line only if its name is visible; strength kept only if
#     found in the text.
def verify_prescription_line(line: PrescriptionLine, ocr_text: str) -> dict | None:
    """Keep an LLM-extracted prescription line only if it is visible in the OCR text."""
    if not line.medicine_name or not _visible(line.medicine_name, ocr_text, 85):
        return None
    strength = None
    if line.strength:
        proposed = parse_strengths(line.strength)
        present = parse_strengths(ocr_text)
        if proposed and all(p in present for p in proposed):
            strength = line.strength
    return {
        "medicine_name": line.medicine_name.strip(),
        "strength": strength,
        "dosage_form": canonical_dosage_form(line.dosage_form) if line.dosage_form else None,
        "frequency": _present(line.frequency, ocr_text),
        "duration": _present(line.duration, ocr_text),
        "instructions": line.instructions if line.instructions and _visible(line.instructions, ocr_text, 70) else None,
    }


# [165] Service Singleton — Creates one LLMService per process.
_service: LLMService | None = None


def get_llm_service() -> LLMService:
    global _service
    if _service is None:
        from app.core.config import get_settings

        _service = LLMService(get_settings())
    return _service
