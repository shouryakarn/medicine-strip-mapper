"""Unified medicine database and name resolution (real dataset)."""


def test_repository_keeps_all_ingredients_of_combinations(repo):
    products = repo.products_for_key("Augmentin 625 Duo")
    assert products, "expected Augmentin 625 Duo in the dataset"
    assert set(products[0].ingredients) == {"amoxicillin", "clavulanic acid"}


def test_ingredient_synonyms(repo):
    assert repo.canonical_ingredient("Amoxycillin") == "amoxicillin"
    assert repo.canonical_ingredient("Potassium Clavulanate") == "clavulanic acid"
    assert repo.canonical_ingredient("Cholecalciferol") == "vitamin d3"
    assert repo.canonical_ingredient("Potassium Citrate") != "potassium"
    assert repo.canonical_ingredient("definitely not a drug") is None


def test_generic_combination_resolves_all_ingredients(resolver):
    result = resolver.resolve_name("Montelukast Levocetirizine")
    assert result.resolved
    assert set(result.ingredients) == {"montelukast", "levocetirizine"}
    assert result.source == "ingredient_vocabulary"


def test_generic_with_ocr_noise(resolver):
    result = resolver.resolve_name("Tab Pantoprazole 40mg")
    assert result.ingredients == ("pantoprazole",)


def test_brand_resolves_from_database(resolver):
    result = resolver.resolve_name("Dolo 650")
    assert result.resolved
    assert result.ingredients == ("paracetamol",)
    assert result.source.startswith("brand")


def test_unknown_names_are_not_given_a_composition(resolver):
    for name in ("Probiotic", "Saline", "Urinary Alkaliser"):
        result = resolver.resolve_name(name)
        assert not result.resolved, f"{name} must stay unresolved, got {result.ingredients}"


def test_detect_ingredients_from_noisy_strip_text(resolver):
    texts = ["Each film coated tablet contains Pantoprazole Sodium IP eq. to Pantoprazole 40 mg", "zx 1 qq"]
    evidence = resolver.detect_ingredients(texts)
    assert set(evidence) == {"pantoprazole"}


def test_counter_ion_is_not_reported_as_ingredient(resolver):
    texts = ["Amoxycillin Trihydrate IP eq. to Amoxycillin 500 mg Potassium Clavulanate diluted IP eq. to Clavulanic Acid 125 mg"]
    evidence = resolver.detect_ingredients(texts)
    assert "potassium" not in evidence
    assert {"amoxicillin", "clavulanic acid"} <= set(evidence)
