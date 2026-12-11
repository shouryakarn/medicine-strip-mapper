"""Strip OCR output handling with a fake OCR engine (no models loaded)."""

import numpy as np

from app.ocr.strip_ocr import OrientationResult
from app.services.medicine_service import BrandHit, IngredientEvidence
from app.services.strip_service import StripService, decide_composition
from tests.conftest import text_image


class FakeEngine:
    loaded = True

    def __init__(self, texts_by_angle):
        self.texts = texts_by_angle
        self.read = []

    def ensure_loaded(self):
        pass

    def orient(self, path):
        return OrientationResult(image_bgr=np.full((400, 600, 3), 255, np.uint8), fine_angle=0.0, vgg_angle=0,
                                 background_removed=False)

    def read_rotation(self, image, angle):
        self.read.append(angle)
        return self.texts.get(angle, ""), 3


def test_adaptive_rotation_stops_once_ingredient_found(tmp_path, resolver, settings):
    image = text_image(tmp_path / "s.png", ["Pantoprazole 40 mg"])
    engine = FakeEngine({0: "Pantoprazole Gastro-resistant Tablets IP 40 mg 10 tablets"})
    profile = StripService(engine, resolver, settings).process(image, "s.png", tmp_path)
    assert engine.read == [0]
    assert profile.status == "ok"
    assert profile.ingredients == ["pantoprazole"]
    assert "40 mg" in profile.strengths
    assert profile.dosage_form == "tablet"


def test_all_rotation_mode_reads_four(tmp_path, resolver, settings):
    image = text_image(tmp_path / "s.png", ["x"])
    engine = FakeEngine({0: "Pantoprazole Tablets IP 40 mg"})
    StripService(engine, resolver, settings.model_copy(update={"strip_ocr_rotations": "all"})).process(image, "s.png", tmp_path)
    assert engine.read == [0, 180, 90, 270]


def test_unreadable_ocr_is_reported(tmp_path, resolver, settings):
    image = text_image(tmp_path / "s.png", ["x"])
    profile = StripService(FakeEngine({}), resolver, settings).process(image, "s.png", tmp_path)
    assert profile.status == "ocr_failed"
    assert profile.ingredients == []
    assert any("clearer" in m for m in profile.messages)


def test_brand_fills_missing_partner_but_conflicting_brand_ignored(resolver):
    evidence = {"amoxicillin": IngredientEvidence("amoxicillin", count=2)}
    brand = BrandHit(stem="augmentin", compositions=[("amoxicillin", "clavulanic acid")], count=1, exact=True, product_names=["Augmentin 625"])
    ingredients, source, chosen, _ = decide_composition(resolver, dict(evidence), [brand])
    assert ingredients == ["amoxicillin", "clavulanic acid"] and source == "ocr_with_brand" and chosen is brand

    other = BrandHit(stem="dolo", compositions=[("paracetamol",)], count=1, exact=True, product_names=["Dolo 650"])
    ingredients, _, chosen, notes = decide_composition(resolver, dict(evidence), [other])
    assert ingredients == ["amoxicillin"] and chosen is None and notes


def test_equally_close_spelling_is_settled_by_brand_or_flagged(resolver):
    # "fenioprazole" is 3 edits from both pantoprazole and lansoprazole
    text = ["Fenioprazole Gastro-resistant Domperidone Prolonged-release Capsules"]
    evidence = resolver.detect_ingredients(text)
    tied = next(e for e in evidence.values() if e.alternatives)
    assert {tied.ingredient} | tied.alternatives >= {"pantoprazole", "lansoprazole"}

    brand = BrandHit(stem="pantafol dsr", compositions=[("domperidone", "pantoprazole")], count=1, exact=True, product_names=[])
    ingredients, _, _, notes = decide_composition(resolver, resolver.detect_ingredients(text), [brand])
    assert ingredients == ["domperidone", "pantoprazole"]
    assert any("equally close" in n for n in notes)

    evidence = resolver.detect_ingredients(text)
    _, _, _, notes = decide_composition(resolver, evidence, [])
    assert any("please verify" in n for n in notes)
    assert any(e.tier == "relaxed" for e in evidence.values())
