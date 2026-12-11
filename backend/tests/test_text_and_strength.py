from app.utils.strength import Strength, compare_strengths, parse_strengths
from app.utils.text_normalizer import canonical_dosage_form, count_dosage_forms, normalize_text


def test_normalize_text_strips_accents_case_and_punctuation():
    assert normalize_text("  Pantoprazole-40 (Paracétamol) ") == "pantoprazole 40 paracetamol"
    assert normalize_text(None) == ""


def test_parse_strengths_normalises_units():
    found = parse_strengths("Amoxicillin 0.5 g + Clavulanic Acid 125mg, Vit D3 60,000 IU 60000 IU, 500mcg")
    assert Strength(500.0, "mg") in found
    assert Strength(125.0, "mg") in found
    assert Strength(60000.0, "iu") in found
    assert Strength(0.5, "mg") in found  # 500 mcg
    assert len(found) == len(set(found))


def test_parse_strengths_ignores_numbers_without_units():
    assert parse_strengths("Batch 12345 Exp 2026") == []


def test_compare_strengths_verdicts():
    mg = lambda v: Strength(float(v), "mg")  # noqa: E731
    assert compare_strengths([mg(650)], [mg(650)]) == (1.0, "match")
    assert compare_strengths([mg(500)], [mg(250)]) == (0.0, "mismatch")
    assert compare_strengths([], [mg(500)]) == (None, "unknown")
    assert compare_strengths([mg(500)], []) == (None, "unknown")
    # number printed next to the brand (Dolo 650) supports the strength
    assert compare_strengths([mg(650)], [], [650.0]) == (1.0, "match")
    # combined total: 500 mg + 125 mg = 625 mg
    assert compare_strengths([mg(625)], [mg(500), mg(125)]) == (1.0, "match")
    assert compare_strengths([mg(500), mg(125)], [mg(500)]) == (0.5, "partial")


def test_dosage_forms():
    assert canonical_dosage_form("Tab") == "tablet"
    assert canonical_dosage_form("Capsules") == "capsule"
    assert canonical_dosage_form("Syp") == "syrup"
    assert canonical_dosage_form("something else") is None
    counts = count_dosage_forms("10 tablets. Each film coated tablet contains")
    assert max(counts, key=counts.get) == "tablet"
