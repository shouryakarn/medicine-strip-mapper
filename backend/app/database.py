"""
File: backend/app/database.py

Purpose:
Medicine database. Builds one in-memory lookup of products, brand names and
canonical ingredients from filtered_medicines_cleaned.csv, cached on disk.

The dataset has two columns, ``name`` (brand/product, sometimes with strength
and form, e.g. ``Augmentin 625 Duo``) and ``composition`` (comma-separated
active ingredients, *without* per-ingredient strengths). It is the single
source of truth for both the prescription and the strip side. Every distinct
composition of a product name is preserved. The built index is cached as a
pickle in ``storage/cache`` and rebuilt automatically when the CSV changes.

Nothing outside this file is invented: if a name or ingredient is not in the
dataset, callers receive "not found" and must handle it.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
import threading
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.utils.text_normalizer import normalize_text

logger = logging.getLogger(__name__)

# [19] Cache Version and Ingredient Synonyms — Cache format version; spelling variants mapped to one
#     name (amoxycillin -> amoxicillin).
BUILD_VERSION = "7"  # bump when the cached structure or its module path changes

# Spelling variants and salt-form names that refer to the same active moiety.
INGREDIENT_SYNONYMS: dict[str, str] = {
    "amoxycillin": "amoxicillin",
    "clavulanate": "clavulanic acid",
    "potassium clavulanate": "clavulanic acid",
    "clavulanate potassium": "clavulanic acid",
    "diluted potassium clavulanate": "clavulanic acid",
    "paracetamol acetaminophen": "paracetamol",
    "acetaminophen": "paracetamol",
    "chlorpheniramine maleate": "chlorpheniramine",
    "chlorphenamine": "chlorpheniramine",
    "chlorphenamine maleate": "chlorpheniramine",
    "dextromethorphan hydrobromide": "dextromethorphan",
    "cholecalciferol": "vitamin d3",
    "sulphamethoxazole": "sulfamethoxazole",
    "levocetrizine": "levocetirizine",
    "cetrizine": "cetirizine",
}

# [20] Salt-Form and Mineral Words — Salt words removed from ingredient names ("Pantoprazole Sodium" ->
#     pantoprazole), except for real minerals.
# Trailing salt/hydrate words removed when the remaining base is a known ingredient.
SALT_FORM_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride", "maleate", "hydrobromide", "trihydrate",
    "dihydrate", "monohydrate", "sesquihydrate", "besylate", "besilate", "succinate",
    "tartrate", "bitartrate", "mesylate", "sulphate", "sulfate", "fumarate", "sodium",
    "potassium", "magnesium", "calcium", "citrate", "phosphate", "acetate", "anhydrous",
    "ip", "bp", "usp", "dihydrate", "hyclate", "dipropionate", "propionate",
}

# Bases that are themselves ions/minerals: "potassium citrate" must stay intact.
MINERAL_BASES = {"potassium", "sodium", "calcium", "magnesium", "iron", "zinc", "ferrous", "ferric", "aluminium", "aluminum", "lithium"}

# [21] Words Ignored During Detection — Generic aliases, brand stop words and dosage-form words that are
#     never treated as medicine names.
# Ingredient aliases that are too generic to be detected in free OCR text.
# Counter-ions ("Potassium" in "Potassium Clavulanate") are excluded on their own;
# multi-word aliases such as "potassium clavulanate" are still detected.
DETECTION_EXCLUDED_ALIASES = {"plain", "acid", "sodium", "water", "potassium", "calcium", "magnesium"}

# Words that appear on almost every strip/prescription and must never be
# treated as brand names.
BRAND_STOPWORDS = {
    "tablet", "tablets", "tab", "tabs", "capsule", "capsules", "cap", "caps", "syrup", "each",
    "contains", "film", "coated", "store", "protect", "light", "moisture", "dosage", "directed",
    "physician", "manufactured", "marketed", "schedule", "drug", "warning", "keep", "reach",
    "children", "prolonged", "release", "gastro", "resistant", "sustained", "enteric",
    "dispersible", "batch", "price", "taxes", "india", "limited", "ltd", "pvt", "laboratories",
    "pharmaceuticals", "pharma", "healthcare", "cipla", "mankind", "torrent", "zydus", "alkem",
    "lupin", "abbott", "sun", "glaxo", "pfizer", "dr", "reddy", "reddys", "lab", "labs", "colour",
    "color", "titanium", "dioxide", "excipients", "temperature", "exceeding", "below", "dry",
    "place", "dark", "strip", "strips", "registered", "trade", "mark", "regd", "medicine",
    "doctor", "patient", "date", "clinic", "hospital", "advice", "after", "before", "food",
    "daily", "night", "morning", "days", "dose", "the", "and", "for", "with", "use", "only",
    "plus", "forte", "tablets ip", "capsules ip", "only by", "retail", "mrp", "exp", "mfg",
}

FORM_AND_RELEASE_WORDS = {
    "tab", "tabs", "tablet", "tablets", "cap", "caps", "capsule", "capsules", "syrup", "syp",
    "suspension", "susp", "inj", "injection", "cream", "gel", "ointment", "drops", "drop",
    "dt", "md", "er", "xr", "xl", "cr", "mr", "od", "ec", "ds", "sr", "dr", "ir", "lotion",
    "spray", "sachet", "ip", "bp", "usp", "mg", "ml", "gm", "g", "mcg", "iu", "kid", "kids",
    "junior", "strip", "vial", "s", "es", "pr",
}

_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")
_NUM_UNIT_RE = re.compile(r"^\d+(?:\.\d+)?(?:mg|ml|gm|g|mcg|iu|s)?$")


# [22] Product and Repository Structures — Product is one dataset row; MedicineRepository holds every
#     lookup index.
@dataclass(frozen=True)
class Product:
    name: str
    key: str
    ingredients: tuple[str, ...]
    name_numbers: tuple[float, ...]


@dataclass
class MedicineRepository:
    products: list[Product]
    by_key: dict[str, list[int]]
    by_stem: dict[str, list[int]]
    canonical_ingredients: set[str]
    alias_to_canonical: dict[str, str]
    detection_aliases: list[tuple[tuple[str, ...], str]]
    known_compositions: set[tuple[str, ...]]
    source_rows: int

    # ---------------------------------------------------------------- build
    # [23] Load with Cache — Fingerprints the CSV; loads the cached pickle if present, otherwise builds
    #     and caches the index.
    @classmethod
    def load(cls, csv_path: Path, cache_dir: Path) -> "MedicineRepository":
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Medicine dataset not found: {csv_path}")
        stat = csv_path.stat()
        fingerprint = hashlib.sha1(
            f"{BUILD_VERSION}|{stat.st_size}|{int(stat.st_mtime)}|{csv_path.name}".encode()
        ).hexdigest()[:16]
        cache_path = Path(cache_dir) / f"medicine_repository_{fingerprint}.pkl"
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as fh:
                    payload = pickle.load(fh)
                logger.info("Loaded medicine repository cache (%d products)", len(payload["products"]))
                return cls(**payload)
            except Exception as exc:  # corrupt cache -> rebuild
                logger.warning("Ignoring unreadable repository cache %s: %s", cache_path, exc)

        payload = cls._build_payload(csv_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Built medicine repository (%d products) -> %s", len(payload["products"]), cache_path.name)
        return cls(**payload)

    # [24] Build Ingredient Aliases — Reads the CSV and maps every raw ingredient spelling to one
    #     canonical ingredient.
    @staticmethod
    def _build_payload(csv_path: Path) -> dict:
        df = pd.read_csv(csv_path, dtype=str).fillna("")
        if not {"name", "composition"}.issubset(df.columns):
            raise ValueError("Medicine CSV must contain 'name' and 'composition' columns")

        raw_salts: set[str] = set()
        for comp in df["composition"]:
            for part in comp.split(","):
                norm = normalize_text(part)
                if norm:
                    raw_salts.add(norm)

        alias_to_canonical: dict[str, str] = {}
        for raw in raw_salts:
            alias_to_canonical[raw] = _canonicalize(raw, raw_salts)
        for alias, target in INGREDIENT_SYNONYMS.items():
            alias_to_canonical[alias] = target
        canonical = set(alias_to_canonical.values())
        for name in canonical:
            alias_to_canonical.setdefault(name, name)

        # [25] Build Products — One Product per distinct name + composition; every ingredient of a
        #     combination is kept.
        products: list[Product] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()
        for name, comp in zip(df["name"], df["composition"]):
            key = normalize_text(name)
            if not key:
                continue
            ingredients = tuple(
                sorted({alias_to_canonical[n] for n in (normalize_text(p) for p in comp.split(",")) if n})
            )
            if not ingredients or (key, ingredients) in seen:
                continue
            seen.add((key, ingredients))
            numbers = tuple(float(t) for t in key.split() if _NUMBER_RE.match(t))
            products.append(Product(name=name.strip(" /"), key=key, ingredients=ingredients, name_numbers=numbers))

        # [26] Build Lookup Indexes — Indexes products by full name and brand stem, and prepares the
        #     aliases used for OCR detection.
        by_key: dict[str, list[int]] = defaultdict(list)
        by_stem: dict[str, list[int]] = defaultdict(list)
        for idx, product in enumerate(products):
            by_key[product.key].append(idx)
            stem = brand_stem(product.key)
            if stem:
                by_stem[stem].append(idx)

        detection_aliases = sorted(
            {
                (tuple(alias.split()), target)
                for alias, target in alias_to_canonical.items()
                if alias not in DETECTION_EXCLUDED_ALIASES and len(alias) >= 4
            },
            key=lambda item: (-len(item[0]), item[0]),
        )

        return {
            "products": products,
            "by_key": dict(by_key),
            "by_stem": dict(by_stem),
            "canonical_ingredients": canonical,
            "alias_to_canonical": alias_to_canonical,
            "detection_aliases": detection_aliases,
            "known_compositions": {p.ingredients for p in products},
            "source_rows": int(len(df)),
        }

    # -------------------------------------------------------------- queries
    # [27] Repository Queries — Lookups used by the services: canonical ingredient, products by name or
    #     stem, known compositions, statistics.
    def canonical_ingredient(self, raw: str) -> str | None:
        """Return the canonical ingredient for ``raw`` or ``None`` if unknown."""
        norm = normalize_text(raw)
        if not norm:
            return None
        if norm in self.alias_to_canonical:
            return self.alias_to_canonical[norm]
        candidate = _canonicalize(norm, self.canonical_ingredients)
        return candidate if candidate in self.canonical_ingredients else None

    def products_for_key(self, key: str) -> list[Product]:
        return [self.products[i] for i in self.by_key.get(normalize_text(key), [])]

    def products_for_stem(self, stem: str) -> list[Product]:
        return [self.products[i] for i in self.by_stem.get(stem, [])]

    def compositions_for_stem(self, stem: str) -> set[tuple[str, ...]]:
        return {p.ingredients for p in self.products_for_stem(stem)}

    def is_known_composition(self, ingredients: tuple[str, ...]) -> bool:
        return tuple(sorted(ingredients)) in self.known_compositions

    def stats(self) -> dict[str, int]:
        return {
            "source_rows": self.source_rows,
            "products": len(self.products),
            "unique_names": len(self.by_key),
            "brand_stems": len(self.by_stem),
            "ingredients": len(self.canonical_ingredients),
            "compositions": len(self.known_compositions),
        }


# [28] Ingredient Canonicalisation — Applies synonyms and strips trailing salt words to get the base
#     ingredient name.
def _canonicalize(raw: str, vocabulary: set[str]) -> str:
    """Map a raw ingredient string to its canonical base name."""
    text = INGREDIENT_SYNONYMS.get(raw, raw)
    tokens = text.split()
    # Remove trailing salt-form words while the remaining base is a known ingredient.
    while len(tokens) > 1 and tokens[-1] in SALT_FORM_WORDS:
        base = " ".join(tokens[:-1])
        base = INGREDIENT_SYNONYMS.get(base, base)
        if base not in MINERAL_BASES and (base in vocabulary or base in INGREDIENT_SYNONYMS.values()):
            tokens = base.split()
        else:
            break
    text = " ".join(tokens)
    return INGREDIENT_SYNONYMS.get(text, text)


# [29] Brand Stem — Removes numbers, units and form words from a product name ("Pantop 40" -> "pantop").
def brand_stem(key: str) -> str:
    """Brand name without numbers, strength units and dosage-form words.

    ``pantop 40`` -> ``pantop``; ``pantocid dsr`` -> ``pantocid dsr``;
    ``augmentin 625 duo`` -> ``augmentin duo``.
    """
    tokens = [
        t for t in normalize_text(key).split()
        if not _NUM_UNIT_RE.match(t) and t not in FORM_AND_RELEASE_WORDS
    ]
    stem = " ".join(tokens)
    if len(stem.replace(" ", "")) < 4:
        return ""
    return stem


# [30] Repository Singleton — Builds the repository once per process and reuses it.
_repository: MedicineRepository | None = None
_repository_lock = threading.Lock()


def get_repository() -> MedicineRepository:
    """Process-wide repository singleton (built on first use, then cached on disk)."""
    global _repository
    if _repository is None:
        with _repository_lock:
            if _repository is None:
                from app.core.config import get_settings

                settings = get_settings()
                _repository = MedicineRepository.load(settings.medicine_csv, settings.cache_dir)
    return _repository
