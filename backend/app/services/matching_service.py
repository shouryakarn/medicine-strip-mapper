"""
File: backend/app/services/matching_service.py

Purpose:
Compares every strip with every prescription line, assigns strips to lines one-
to-one with the Hungarian algorithm and decides each status and confidence.

Part 1 - pair scoring
---------------------
Field-by-field comparison of one strip with one prescription item.

Each pair gets four component scores in ``[0, 1]``:

* **ingredients** - Jaccard overlap of the canonical ingredient sets;
* **name** - fuzzy presence of the prescribed name in the strip OCR text;
* **strength** - prescribed strengths found on the strip (``0.5`` if unknown);
* **dosage form** - same form (``1``), unknown (``0.5``) or conflict (``0``).

The weighted total uses the weights from ``Settings`` (initially 50/20/20/10).
A pair whose ingredient sets are *disjoint* is incompatible and can never be
assigned, however similar the names look. When either side has no ingredients
the ingredient component is 0, so such a pair can at most reach "Needs
Verification".

Part 2 - assignment
-------------------
One-to-one assignment of strips to prescription items and status decisions.

1. Every usable strip is scored against every prescription item
   (:func:`score_pair`).
2. The Hungarian algorithm (``scipy.optimize.linear_sum_assignment``) finds the
   assignment with the highest total score. Incompatible pairs get a prohibitive
   cost and are discarded if the solver still selects them, so a strip is never
   *forced* onto an unrelated medicine.
3. Each assigned pair receives a status:

   * **Matched** - identical ingredient set, total >= ``match_threshold``, no
     strength mismatch, no dosage-form conflict, not ambiguous, prescription
     name verified in the database, confidence >= 60;
   * **Needs Verification** - assigned, but at least one of the above fails
     (the reasons are listed);
   * **Unmatched** - no compatible item, unusable image, or the item was
     taken by a better-scoring strip.

Confidence is a heuristic 0-100 score: the pair's total score scaled by
evidence-quality factors (OCR quality, how the ingredients were obtained, how
the prescription name was resolved, strength agreement, ambiguity). It is not a
probability.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

from app.core.config import Settings
from app.models.schemas import (
    CandidateScore,
    MatchResult,
    PrescriptionItem,
    PrescriptionItemStatus,
    ScoreBreakdown,
    StripProfile,
)
from app.utils.strength import compare_strengths, parse_strengths
from app.utils.text_normalizer import normalize_text

NAME_NOISE_WORDS = {
    "tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syp", "syrup",
    "inj", "injection", "oint", "ointment", "susp", "suspension", "drops", "spray", "sachet",
    "mg", "mcg", "ml", "iu", "gm", "g", "sr", "er", "xr", "cr", "dt", "md",
}


# [166] Ingredient Relation — Classifies two ingredient sets: identical, subset, superset, overlap,
#     disjoint or unknown.
def ingredient_relation(strip_ingredients: list[str], item_ingredients: list[str]) -> str:
    strip_set, item_set = set(strip_ingredients), set(item_ingredients)
    if not strip_set or not item_set:
        return "unknown"
    if strip_set == item_set:
        return "identical"
    if strip_set < item_set:
        return "subset"  # strip has fewer ingredients than prescribed
    if strip_set > item_set:
        return "superset"  # strip has extra ingredients
    if strip_set & item_set:
        return "overlap"
    return "disjoint"


# [167] Name Score — How clearly the prescribed name is printed on the strip (fuzzy match, 0-1).
def _name_query(item: PrescriptionItem) -> str:
    tokens = [t for t in normalize_text(item.medicine_name).split() if t not in NAME_NOISE_WORDS and not t.isdigit()]
    return " ".join(t for t in tokens if len(t) > 2)


def name_score(item: PrescriptionItem, strip: StripProfile) -> float:
    """How clearly the prescribed name is printed on the strip (0-1)."""
    query = _name_query(item)
    if len(query) < 4:
        return 0.0
    best = 0.0
    for text in strip.ocr_texts.values():
        norm = normalize_text(text)
        if norm:
            best = max(best, fuzz.partial_ratio(query, norm) / 100.0)
    if strip.brand and item.matched_product:
        product = normalize_text(item.matched_product)
        if product.startswith(strip.brand):
            best = max(best, 1.0)
    return max(0.0, min(1.0, (best - 0.6) / 0.4))


# [168] Form and Strength Verdicts — Dosage form: match / unknown / conflict; strength compared with
#     utils/strength.py.
def form_verdict(item: PrescriptionItem, strip: StripProfile) -> tuple[float, str]:
    if not item.dosage_form or not strip.dosage_form:
        return 0.5, "unknown"
    if item.dosage_form == strip.dosage_form:
        return 1.0, "match"
    return 0.0, "conflict"


def strength_verdict(item: PrescriptionItem, strip: StripProfile, settings: Settings) -> tuple[float | None, str]:
    prescribed = parse_strengths(item.strength_text) or parse_strengths(" ".join(item.strengths))
    observed = parse_strengths(" ".join(strip.strengths))
    return compare_strengths(prescribed, observed, strip.strength_numbers, settings.strength_tolerance)


# [169] Candidate Scoring — Weighted total of ingredient overlap (Jaccard), name, strength and form
#     scores.
def score_pair(strip: StripProfile, item: PrescriptionItem, settings: Settings) -> CandidateScore:
    relation = ingredient_relation(strip.ingredients, item.ingredients)
    if relation == "unknown":
        ingredient_component = 0.0
        ingredient_value = None
    else:
        strip_set, item_set = set(strip.ingredients), set(item.ingredients)
        ingredient_value = len(strip_set & item_set) / len(strip_set | item_set)
        ingredient_component = ingredient_value

    name_value = name_score(item, strip)
    strength_value, strength_text = strength_verdict(item, strip, settings)
    form_value, form_text = form_verdict(item, strip)

    total = (
        settings.weight_ingredients * ingredient_component
        + settings.weight_name * name_value
        + settings.weight_strength * (0.5 if strength_value is None else strength_value)
        + settings.weight_form * form_value
    )
    weight_sum = settings.weight_ingredients + settings.weight_name + settings.weight_strength + settings.weight_form
    total = round(total / weight_sum, 4) if weight_sum else 0.0

    # [170] Compatibility Rules — Disjoint ingredients, unknown ingredients without a printed name, or a
    #     low score -> never assignable.
    compatible = True
    reason = None
    if relation == "disjoint":
        compatible, reason = False, "No active ingredient in common."
    elif relation == "unknown" and name_value < 0.75:
        compatible = False
        reason = (
            "Strip ingredients unknown and the prescribed name is not printed on the strip."
            if not strip.ingredients
            else "Prescription ingredients unknown and the name is not printed on the strip."
        )
    elif relation != "unknown" and total < settings.min_candidate_score:
        # (unknown-composition pairs are gated by the printed-name check above;
        #  without an ingredient score they can only ever reach "Needs Verification")
        compatible, reason = False, f"Score {total:.2f} is below the minimum of {settings.min_candidate_score:.2f}."

    return CandidateScore(
        record_number=item.record_number,
        medicine_name=item.medicine_name,
        compatible=compatible,
        rejection_reason=reason,
        scores=ScoreBreakdown(
            ingredients=None if ingredient_value is None else round(ingredient_value, 4),
            name=round(name_value, 4),
            strength=strength_value,
            dosage_form=None if form_text == "unknown" else form_value,
            total=total,
        ),
        strength_verdict=strength_text,
        form_verdict=form_text,
        ingredient_relation=relation,
    )


# ================================================================ assignment
# [171] Assignment Constants — Forbidden cost, confidence factors, AssignmentOutput and the
#     duplicate-line identity.
FORBIDDEN_COST = 1e6
MATCHED_MIN_CONFIDENCE = 60.0

EVIDENCE_TIER_FACTOR = {"strict": 1.0, "brand": 0.95, "partner": 0.85, "relaxed": 0.8, "llm": 0.8}
RESOLUTION_FACTOR = {
    "ingredient_vocabulary": 1.0,
    "brand_exact": 1.0,
    "ingredient_vocabulary_partial": 0.9,
    "brand_fuzzy": 0.85,
    "llm_verified": 0.85,
}
STRENGTH_FACTOR = {"match": 1.0, "unknown": 0.9, "partial": 0.8, "mismatch": 0.6}


@dataclass
class AssignmentOutput:
    matches: list[MatchResult]
    item_statuses: list[PrescriptionItemStatus]


def _identity(item: PrescriptionItem) -> tuple:
    """Two prescription records with the same identity are duplicates."""
    return (tuple(sorted(item.ingredients)) or (item.medicine_name.lower(),), tuple(item.strengths), item.dosage_form)


# [172] Hungarian Cost — Cost = 1 - score, plus penalties for a strength mismatch or form conflict.
STRENGTH_MISMATCH_PENALTY = 0.25
FORM_CONFLICT_PENALTY = 0.10


def assignment_cost(candidate: CandidateScore) -> float:
    """Cost used by the Hungarian solver.

    ``1 - total`` plus penalties for explicit conflicts, so that when two strips
    of the same medicine compete for one line, the strip whose strength agrees
    wins even if the other strip's name is printed more legibly. The reported
    scores are not changed.
    """
    cost = 1.0 - candidate.scores.total
    if candidate.strength_verdict == "mismatch":
        cost += STRENGTH_MISMATCH_PENALTY
    if candidate.form_verdict == "conflict":
        cost += FORM_CONFLICT_PENALTY
    return cost


# [173] Confidence Calculation — Score x 100 scaled by OCR quality, evidence type, name resolution,
#     strength and ambiguity; labels.
def confidence_for(strip: StripProfile, item: PrescriptionItem, candidate: CandidateScore, ambiguous: bool) -> float:
    factor = 0.85 + 0.15 * max(0.0, min(1.0, strip.ocr_quality))
    tiers = [e.tier for e in strip.ingredient_evidence]
    if tiers:
        factor *= min(EVIDENCE_TIER_FACTOR.get(t, 0.8) for t in tiers)
    else:
        factor *= 0.6
    factor *= RESOLUTION_FACTOR.get(item.resolution_source, 0.6)
    factor *= STRENGTH_FACTOR.get(candidate.strength_verdict, 0.9)
    if ambiguous:
        factor *= 0.8
    return round(max(0.0, min(100.0, candidate.scores.total * 100.0 * factor)), 1)


def confidence_label(confidence: float) -> str:
    if confidence >= 80:
        return "High"
    if confidence >= 60:
        return "Medium"
    if confidence > 0:
        return "Low"
    return "None"


# [174] Result Builders — Fill result fields from the strip and the prescription line, and write
#     readable reasons.
def _base_result(strip: StripProfile) -> MatchResult:
    return MatchResult(
        image_name=strip.image_name,
        stored_name=strip.stored_name,
        oriented_name=strip.oriented_name,
        extracted_text=strip.display_text,
        strip_ingredients=list(strip.ingredients),
        strip_strengths=list(strip.strengths),
        strip_dosage_form=strip.dosage_form,
        strip_brand=strip.brand,
    )


def _fill_item(result: MatchResult, item: PrescriptionItem) -> None:
    result.record_number = item.record_number
    result.prescription_medicine = item.medicine_name
    result.prescription_ingredients = list(item.ingredients)
    result.prescription_strength = item.strength_text or (", ".join(item.strengths) or None)
    result.prescription_dosage_form = item.dosage_form
    result.prescription_frequency = item.frequency_meaning or item.frequency
    result.prescription_duration = item.duration
    result.prescription_instructions = item.instructions


def _strip_strength_text(strip: StripProfile) -> str:
    if strip.strengths:
        return ", ".join(strip.strengths)
    if strip.strength_numbers:
        return ", ".join(f"{n:g}" for n in strip.strength_numbers) + " (number without unit)"
    return "no readable strength"


def _relation_reason(relation: str, strip: StripProfile, item: PrescriptionItem) -> str | None:
    if relation == "subset":
        missing = sorted(set(item.ingredients) - set(strip.ingredients))
        return f"Strip is missing prescribed ingredient(s): {', '.join(missing)}."
    if relation == "superset":
        extra = sorted(set(strip.ingredients) - set(item.ingredients))
        return f"Strip contains additional ingredient(s) not prescribed: {', '.join(extra)}."
    if relation == "overlap":
        return "Strip and prescription share only some ingredients."
    if relation == "unknown":
        return "Ingredients could not be compared (unknown on one side); matched on the printed name only."
    return None


# [175] Score All Pairs — Scores every usable strip against every prescription line.
def assign(
    strips: list[StripProfile],
    items: list[PrescriptionItem],
    settings: Settings,
) -> AssignmentOutput:
    usable = [s for s in strips if s.status == "ok"]
    candidates: dict[str, list[CandidateScore]] = {
        s.stored_name: [score_pair(s, item, settings) for item in items] for s in usable
    }

    # [176] Hungarian Algorithm — Builds the cost matrix and runs linear_sum_assignment; forbidden pairs
    #     are discarded.
    assigned: dict[str, int] = {}  # stored_name -> item index
    if usable and items:
        cost = np.full((len(usable), len(items)), FORBIDDEN_COST)
        for i, strip in enumerate(usable):
            for j, cand in enumerate(candidates[strip.stored_name]):
                if cand.compatible:
                    cost[i, j] = assignment_cost(cand)
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if cost[i, j] < FORBIDDEN_COST:
                assigned[usable[i].stored_name] = int(j)

    item_owner: dict[int, str] = {j: name for name, j in assigned.items()}
    index_of = {item.record_number: k for k, item in enumerate(items)}
    strip_by_name = {s.stored_name: s for s in strips}
    matches: list[MatchResult] = []

    for strip in strips:
        result = _base_result(strip)
        strip_candidates = candidates.get(strip.stored_name, [])
        result.candidates = strip_candidates

        # [177] Unusable Strips — Rejected or unreadable strips become Unmatched with their reasons.
        if strip.status != "ok":
            result.status = "Unmatched"
            result.reasons = list(strip.messages) or ["The strip image could not be processed."]
            matches.append(result)
            continue

        # [178] Unassigned Strips — Explains why no line was assigned; a duplicate strip of a matched
        #     medicine needs verification.
        if strip.stored_name not in assigned:
            result.status = "Unmatched"
            compatible = sorted(
                (c for c in strip_candidates if c.compatible), key=lambda c: c.scores.total, reverse=True
            )
            if not items:
                result.reasons.append("The prescription contains no medicine lines to match against.")
            elif not compatible:
                if not strip.ingredients:
                    result.reasons.append("No active ingredient could be identified on this strip.")
                result.reasons.append("No prescribed medicine is compatible with this strip.")
                if strip.ingredients:
                    result.reasons.append(f"Strip ingredients: {', '.join(strip.ingredients)}.")
            else:
                best = compatible[0]
                j = index_of[best.record_number]
                owner = item_owner.get(j)
                owner_name = strip_by_name[owner].image_name if owner else None
                same_medicine = owner and set(strip_by_name[owner].ingredients) == set(strip.ingredients)
                if same_medicine and best.ingredient_relation == "identical":
                    # Likely an extra strip of the same prescribed medicine.
                    _fill_item(result, items[j])
                    result.scores = best.scores
                    result.status = "Needs Verification"
                    result.confidence = 0.0
                    result.confidence_label = "None"
                    result.reasons.append(
                        f"Same medicine as '{owner_name}', which is already matched to record {best.record_number} "
                        "(prescribed once). Check whether an extra strip is intended."
                    )
                    if best.strength_verdict == "mismatch":
                        result.reasons.append(
                            f"Strength differs: prescribed {result.prescription_strength}, strip shows "
                            f"{_strip_strength_text(strip)}."
                        )
                else:
                    result.reasons.append(
                        f"Closest prescription record {best.record_number} ({best.medicine_name}) was assigned "
                        f"to '{owner_name}', which scored higher."
                    )
            matches.append(result)
            continue

        # [179] Assigned Strip — Copies the assigned prescription line and its scores onto the result.
        j = assigned[strip.stored_name]
        item = items[j]
        best = strip_candidates[j]
        _fill_item(result, item)
        result.scores = best.scores

        # [180] Ambiguity Check — Flags the match if another, different line scores almost as high.
        identity = _identity(item)
        others = sorted(
            (
                c
                for k, c in enumerate(strip_candidates)
                if k != j and c.compatible and _identity(items[k]) != identity
            ),
            key=lambda c: c.scores.total,
            reverse=True,
        )
        second = others[0] if others else None
        result.second_best = second
        ambiguous = bool(second and best.scores.total - second.scores.total < settings.ambiguity_margin)

        # [181] Confidence and Final Status — Collects every failed condition as a reason: none ->
        #     Matched, otherwise Needs Verification.
        confidence = confidence_for(strip, item, best, ambiguous)
        result.confidence = confidence
        result.confidence_label = confidence_label(confidence)

        reasons: list[str] = []
        relation_reason = _relation_reason(best.ingredient_relation, strip, item)
        if relation_reason:
            reasons.append(relation_reason)
        if best.scores.total < settings.match_threshold:
            reasons.append(f"Overall score {best.scores.total:.2f} is below the match threshold {settings.match_threshold:.2f}.")
        if best.strength_verdict == "mismatch":
            reasons.append(
                f"Strength differs: prescribed {result.prescription_strength}, strip shows "
                f"{_strip_strength_text(strip)}."
            )
        elif best.strength_verdict == "partial":
            reasons.append("Only some of the prescribed strengths were found on the strip.")
        elif (
            best.strength_verdict == "unknown"
            and settings.require_strength_confirmation
            and item.strengths
        ):
            reasons.append(
                f"Prescribed strength {result.prescription_strength} could not be confirmed: no strength is readable on the strip."
            )
        if best.form_verdict == "conflict":
            reasons.append(f"Dosage form differs: prescribed {item.dosage_form}, strip appears to be {strip.dosage_form}.")
        if ambiguous and second:
            reasons.append(
                f"Ambiguous: record {second.record_number} ({second.medicine_name}) scores almost as high "
                f"({second.scores.total:.2f} vs {best.scores.total:.2f})."
            )
        if not item.resolution_verified:
            reasons.append("The prescribed medicine name was not verified in the medicine database.")
        if strip.ingredients and not strip.composition_in_database:
            reasons.append("The strip's ingredient combination is not in the medicine database.")
        if confidence < MATCHED_MIN_CONFIDENCE and not reasons:
            reasons.append(f"Confidence {confidence:.1f} is below {MATCHED_MIN_CONFIDENCE:.0f} (weak OCR evidence).")

        if reasons:
            result.status = "Needs Verification"
            result.reasons = reasons
        else:
            result.status = "Matched"
            evidence = "ingredients, strength" if best.strength_verdict == "match" else "ingredients"
            result.reasons = [f"Identical active ingredients; {evidence} confirmed."]
            if best.strength_verdict == "unknown":
                result.reasons.append("Strength could not be compared (not readable on one side).")
        matches.append(result)

    # [182] Prescription Line Summary — Status per prescription line: Matched, Needs Verification or No
    #     Strip.
    statuses: list[PrescriptionItemStatus] = []
    for j, item in enumerate(items):
        related = [m for m in matches if m.record_number == item.record_number]
        status = PrescriptionItemStatus(
            record_number=item.record_number,
            medicine_name=item.medicine_name,
            ingredients=list(item.ingredients),
            strength=item.strength_text or (", ".join(item.strengths) or None),
            matched_strips=[m.image_name for m in related],
            notes=list(item.notes),
        )
        if any(m.status == "Matched" for m in related):
            status.status = "Matched"
        elif related:
            status.status = "Needs Verification"
        else:
            status.status = "No Strip"
            status.notes.append("No uploaded strip was matched to this prescription item.")
        statuses.append(status)

    return AssignmentOutput(matches=matches, item_statuses=statuses)
