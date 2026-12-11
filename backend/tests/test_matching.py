"""Pair scoring (ingredients 50 / name 20 / strength 20 / form 10)."""

from app.services.matching_service import ingredient_relation, score_pair
from tests.conftest import make_item, make_strip


def test_relations():
    assert ingredient_relation(["a"], ["a"]) == "identical"
    assert ingredient_relation(["a"], ["a", "b"]) == "subset"
    assert ingredient_relation(["a", "b"], ["a"]) == "superset"
    assert ingredient_relation(["a", "c"], ["a", "b"]) == "overlap"
    assert ingredient_relation(["c"], ["a"]) == "disjoint"
    assert ingredient_relation([], ["a"]) == "unknown"


def test_identical_ingredients_and_strength_score_high(settings):
    strip = make_strip("p.png", ["pantoprazole"], strengths=["40 mg"])
    item = make_item(1, "Pantoprazole", ["pantoprazole"], strength="40 mg")
    cand = score_pair(strip, item, settings)
    assert cand.compatible
    assert cand.ingredient_relation == "identical"
    assert cand.strength_verdict == "match"
    assert cand.form_verdict == "match"
    assert cand.scores.total >= 0.95


def test_combination_completeness_lowers_score(settings):
    item = make_item(1, "Pantoprazole", ["pantoprazole"], strength="40 mg")
    single = score_pair(make_strip("a", ["pantoprazole"], strengths=["40 mg"]), item, settings)
    combo = score_pair(make_strip("b", ["domperidone", "pantoprazole"], strengths=["40 mg", "30 mg"]), item, settings)
    assert combo.ingredient_relation == "superset"
    assert combo.scores.ingredients == 0.5
    assert combo.scores.total < single.scores.total


def test_disjoint_ingredients_are_incompatible_even_with_similar_text(settings):
    strip = make_strip("r.png", ["rosuvastatin"], text="Rosuvastatin tablets 10 mg levocetirizine-like noise")
    item = make_item(1, "Levocetirizine", ["levocetirizine"], strength="5 mg")
    cand = score_pair(strip, item, settings)
    assert not cand.compatible
    assert cand.ingredient_relation == "disjoint"


def test_strength_mismatch_and_form_conflict(settings):
    strip = make_strip("a.png", ["amoxicillin"], strengths=["250 mg"], form="capsule")
    item = make_item(1, "Amoxicillin", ["amoxicillin"], strength="500 mg", form="tablet")
    cand = score_pair(strip, item, settings)
    assert cand.strength_verdict == "mismatch"
    assert cand.form_verdict == "conflict"
    assert cand.scores.strength == 0.0
    assert cand.scores.dosage_form == 0.0


def test_unknown_strip_composition_only_compatible_when_name_printed(settings):
    item = make_item(1, "Probiotic", [], source="unresolved", verified=False)
    printed = make_strip("x.png", [], text="PROBIOTIC capsules lactic acid bacillus")
    absent = make_strip("y.png", [], text="random packaging words only")
    assert score_pair(printed, item, settings).compatible
    assert not score_pair(absent, item, settings).compatible
