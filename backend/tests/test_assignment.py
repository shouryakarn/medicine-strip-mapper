"""Hungarian assignment, thresholds, ambiguity, duplicates and statuses."""

from app.services.matching_service import assign
from tests.conftest import make_item, make_strip


def _by_image(output):
    return {m.image_name: m for m in output.matches}


def test_exact_matches_are_matched(settings):
    strips = [
        make_strip("azi.png", ["azithromycin"], strengths=["500 mg"]),
        make_strip("pan.png", ["pantoprazole"], strengths=["40 mg"]),
    ]
    items = [
        make_item(1, "Azithromycin", ["azithromycin"], strength="500 mg"),
        make_item(2, "Pantoprazole", ["pantoprazole"], strength="40 mg"),
    ]
    out = _by_image(assign(strips, items, settings))
    assert out["azi.png"].status == "Matched" and out["azi.png"].record_number == 1
    assert out["pan.png"].status == "Matched" and out["pan.png"].record_number == 2
    assert out["azi.png"].confidence_label == "High"


def test_hungarian_finds_global_optimum(settings):
    # Strip A fits both items, strip B fits only item 1; greedy A->1 would strand B.
    strips = [
        make_strip("A", ["domperidone", "pantoprazole"], strengths=["40 mg"]),
        make_strip("B", ["pantoprazole"], strengths=["40 mg"]),
    ]
    items = [
        make_item(1, "Pantoprazole", ["pantoprazole"], strength="40 mg"),
        make_item(2, "Pantoprazole Domperidone", ["domperidone", "pantoprazole"]),
    ]
    out = _by_image(assign(strips, items, settings))
    assert out["B"].record_number == 1 and out["B"].status == "Matched"
    assert out["A"].record_number == 2


def test_no_forced_match_for_unrelated_strip(settings):
    strips = [make_strip("ros.png", ["rosuvastatin"], strengths=["10 mg"])]
    items = [make_item(1, "Levocetirizine", ["levocetirizine"], strength="5 mg")]
    out = _by_image(assign(strips, items, settings))
    assert out["ros.png"].status == "Unmatched"
    assert out["ros.png"].record_number is None
    assert out["ros.png"].reasons


def test_combination_strip_is_not_matched_to_single_ingredient(settings):
    strips = [make_strip("pant7.png", ["domperidone", "pantoprazole"], strengths=["40 mg", "30 mg"])]
    items = [make_item(1, "Pantoprazole", ["pantoprazole"], strength="40 mg")]
    result = _by_image(assign(strips, items, settings))["pant7.png"]
    assert result.status != "Matched"
    assert any("additional ingredient" in r for r in result.reasons)


def test_strength_mismatch_needs_verification(settings):
    strips = [make_strip("amox250.png", ["amoxicillin"], strengths=["250 mg"], form="capsule")]
    items = [make_item(1, "Amoxicillin", ["amoxicillin"], strength="500 mg", form="capsule")]
    result = _by_image(assign(strips, items, settings))["amox250.png"]
    assert result.status == "Needs Verification"
    assert any("Strength differs" in r for r in result.reasons)


def test_duplicate_strips_for_one_prescription_line(settings):
    strips = [
        make_strip("ator10.png", ["atorvastatin"], strengths=["10 mg"]),
        make_strip("ator10_b.png", ["atorvastatin"], strengths=["10 mg"]),
    ]
    items = [make_item(1, "Atorvastatin", ["atorvastatin"], strength="10 mg")]
    out = assign(strips, items, settings)
    statuses = sorted(m.status for m in out.matches)
    assert statuses == ["Matched", "Needs Verification"]
    extra = next(m for m in out.matches if m.status == "Needs Verification")
    assert any("already matched" in r for r in extra.reasons)


def test_duplicate_prescription_lines_take_two_strips(settings):
    strips = [make_strip("p1", ["paracetamol"], strengths=["650 mg"]), make_strip("p2", ["paracetamol"], strengths=["650 mg"])]
    items = [
        make_item(1, "Paracetamol", ["paracetamol"], strength="650 mg"),
        make_item(2, "Paracetamol", ["paracetamol"], strength="650 mg"),
    ]
    out = assign(strips, items, settings)
    assert {m.record_number for m in out.matches} == {1, 2}
    assert all(m.status == "Matched" for m in out.matches)  # duplicates are not "ambiguous"


def test_ambiguity_between_close_candidates(settings):
    # Strip shows amoxicillin only (no strength). Two different lines contain amoxicillin.
    strips = [make_strip("amox.png", ["amoxicillin"], strengths=[], form=None, text="amoxicillin")]
    items = [
        make_item(1, "Amoxicillin", ["amoxicillin"], form=None),
        make_item(2, "Amoxicillin Clavulanic", ["amoxicillin", "clavulanic acid"], form=None),
    ]
    settings_wide = settings.model_copy(update={"ambiguity_margin": 0.6})
    result = assign(strips, items, settings_wide).matches[0]
    assert result.status == "Needs Verification"
    assert any("Ambiguous" in r for r in result.reasons)
    assert result.second_best is not None


def test_low_confidence_evidence_is_not_matched(settings):
    strips = [make_strip("w.png", ["paracetamol"], strengths=["650 mg"], tier="relaxed", ocr_quality=0.0)]
    items = [make_item(1, "Paracetamol", ["paracetamol"], strength="650 mg", source="brand_fuzzy", verified=False)]
    result = assign(strips, items, settings).matches[0]
    assert result.status == "Needs Verification"
    assert result.confidence < 80


def test_rejected_strip_is_unmatched_with_reason(settings):
    bad = make_strip("blurry.png", [], status="rejected")
    bad.messages = ["The image is too blurred."]
    items = [make_item(1, "Paracetamol", ["paracetamol"], strength="650 mg")]
    out = assign([bad], items, settings)
    assert out.matches[0].status == "Unmatched"
    assert "blurred" in out.matches[0].reasons[0]
    assert out.item_statuses[0].status == "No Strip"


def test_item_statuses(settings):
    strips = [make_strip("azi.png", ["azithromycin"], strengths=["500 mg"])]
    items = [
        make_item(1, "Azithromycin", ["azithromycin"], strength="500 mg"),
        make_item(2, "Paracetamol", ["paracetamol"], strength="650 mg"),
    ]
    statuses = {s.record_number: s for s in assign(strips, items, settings).item_statuses}
    assert statuses[1].status == "Matched" and statuses[1].matched_strips == ["azi.png"]
    assert statuses[2].status == "No Strip"


def test_strength_consistent_strip_wins_the_line(settings):
    # ator40 has a more legible name, but ator10 has the prescribed strength.
    strong_name = make_strip("ator40.png", ["atorvastatin"], text="Atorvastatin Tablets IP Atorva 40", strengths=[])
    strong_name.strength_numbers = [40.0]
    right_strength = make_strip("ator10.png", ["atorvastatin"], text="Atcrvstn Atocor 10", strengths=[], form=None)
    right_strength.strength_numbers = [10.0]
    items = [make_item(1, "Atorvastatin", ["atorvastatin"], strength="10 mg")]
    out = {m.image_name: m for m in assign([strong_name, right_strength], items, settings).matches}
    assert out["ator10.png"].record_number == 1
    assert out["ator40.png"].status != "Matched"
    assert any("Strength differs" in r for r in out["ator40.png"].reasons)


def test_unreadable_strength_requires_verification_by_default(settings):
    strips = [make_strip("azi.png", ["azithromycin"], strengths=[])]
    items = [make_item(1, "Azithromycin", ["azithromycin"], strength="500 mg")]
    strict = assign(strips, items, settings).matches[0]
    assert strict.status == "Needs Verification"
    assert any("could not be confirmed" in r for r in strict.reasons)
    lenient = assign(strips, items, settings.model_copy(update={"require_strength_confirmation": False})).matches[0]
    assert lenient.status == "Matched"
