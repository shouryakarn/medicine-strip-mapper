"""
File: backend/app/services/medicine_service.py

Purpose:
Medicine name and ingredient resolution against the medicine database: finds
ingredients and brands in strip OCR text and resolves prescription names to
ingredients.

* :meth:`MedicineResolver.detect_ingredients` / :meth:`detect_brands` read noisy
  strip OCR text and find active-ingredient and brand names, tolerating OCR
  slips (``Pantoprazoie``) but never inventing names outside the dataset.
* :meth:`MedicineResolver.resolve_name` turns a prescription medicine name
  (generic, combination or brand) into a set of canonical ingredients.
* :func:`resolve_items` applies that resolution to every prescription item.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process
from rapidfuzz.distance import Levenshtein

from app.database import BRAND_STOPWORDS, FORM_AND_RELEASE_WORDS, MedicineRepository, brand_stem
from app.models.schemas import PrescriptionItem
from app.utils.text_normalizer import allowed_edit_distance, normalize_text, relaxed_edit_distance

logger = logging.getLogger(__name__)

# [91] Constants and Result Types — Excipient and filler words; IngredientEvidence, BrandHit and
#     NameResolution data classes.
# Inactive ingredients printed on strips that also exist as "ingredients" in the
# dataset (e.g. "red oxide of iron" colourant). They are ignored when detected.
EXCIPIENT_INGREDIENTS = {"iron", "titanium dioxide", "lactose", "sucrose", "talc", "starch", "sorbitol", "mannitol"}

NAME_FILLER_WORDS = {"and", "plus", "with", "w", "combination", "combo", "of", "ip", "bp", "usp"}


@dataclass
class IngredientEvidence:
    ingredient: str
    count: int = 0
    best_distance: int = 99
    tier: str = "strict"  # strict | relaxed
    samples: list[str] = field(default_factory=list)
    # other ingredients whose names are exactly as close to the OCR spelling
    # (e.g. "fenioprazole" is 3 edits from both pantoprazole and lansoprazole)
    alternatives: set[str] = field(default_factory=set)


@dataclass
class BrandHit:
    stem: str
    compositions: list[tuple[str, ...]]
    count: int
    exact: bool
    product_names: list[str]


@dataclass
class NameResolution:
    query: str
    ingredients: tuple[str, ...] = ()
    source: str = "unresolved"  # ingredient_vocabulary | brand_exact | brand_fuzzy | unresolved
    matched_name: str | None = None
    score: float = 0.0
    candidates: list[dict] = field(default_factory=list)
    ambiguous: bool = False
    unresolved_terms: list[str] = field(default_factory=list)

    @property
    def resolved(self) -> bool:
        return bool(self.ingredients) and not self.ambiguous


# [92] Resolver Setup — Builds a first-word index of ingredient aliases for fast fuzzy lookup.
class MedicineResolver:
    def __init__(self, repository: MedicineRepository) -> None:
        self.repo = repository
        index: dict[str, list[tuple[tuple[str, ...], str]]] = defaultdict(list)
        for alias_tokens, canonical in repository.detection_aliases:
            index[alias_tokens[0]].append((alias_tokens, canonical))
        self._first_word_index = dict(index)
        self._first_words = list(index.keys())
        self._stems = list(repository.by_stem.keys())
        self._known_strengths: dict[str, set[float]] | None = None

    # [93] Known Strengths — Strength numbers that appear in product names for an ingredient (e.g.
    #     atorvastatin 10, 20, 40).
    def known_strengths(self, ingredient: str) -> set[float]:
        """Strength numbers seen in >= 2 single-ingredient product names (e.g. atorvastatin: 5, 10, 20, 40, 80)."""
        if self._known_strengths is None:
            counts: dict[tuple[str, float], int] = defaultdict(int)
            for product in self.repo.products:
                if len(product.ingredients) == 1:
                    for number in set(product.name_numbers):
                        counts[(product.ingredients[0], number)] += 1
            table: dict[str, set[float]] = defaultdict(set)
            for (name, number), count in counts.items():
                if count >= 2:
                    table[name].add(number)
            self._known_strengths = dict(table)
        return self._known_strengths.get(ingredient, set())

    # ------------------------------------------------------------ ingredients
    # [94] Fuzzy Alias Matching — Edit-distance match of OCR words against ingredient aliases, including
    #     multi-word names.
    def _alias_candidates(self, tokens: list[str], start: int, relaxed: bool) -> list[tuple[int, str, int, str]]:
        """Aliases matching at ``tokens[start]``: (span, canonical, distance, tier)."""
        token = tokens[start]
        if len(token) < 4 or token.isdigit():
            return []
        tolerance = relaxed_edit_distance if relaxed else allowed_edit_distance
        cutoff = tolerance(len(token) + 3)
        hits = process.extract(token, self._first_words, scorer=Levenshtein.distance, score_cutoff=cutoff, limit=None)
        results: list[tuple[int, str, int, str]] = []
        for first_word, distance, _ in hits:
            if distance > tolerance(len(first_word)):
                continue
            for alias_tokens, canonical in self._first_word_index[first_word]:
                span = len(alias_tokens)
                if start + span > len(tokens):
                    continue
                total = distance
                ok = True
                for offset in range(1, span):
                    word, observed = alias_tokens[offset], tokens[start + offset]
                    d = Levenshtein.distance(word, observed)
                    if d > allowed_edit_distance(len(word)):
                        ok = False
                        break
                    total += d
                if ok:
                    tier = "strict" if total <= sum(allowed_edit_distance(len(w)) for w in alias_tokens) and not relaxed else "relaxed"
                    results.append((span, canonical, total, tier))
        return results

    # [95] Token Scan — Walks the OCR words, keeps the longest/closest alias and records equally close
    #     alternatives.
    def _scan(self, tokens: list[str], relaxed: bool) -> list[tuple[int, int, str, int, str, frozenset[str]]]:
        """Non-overlapping best alias matches: (start, span, canonical, distance, tier, alternatives)."""
        found: list[tuple[int, int, str, int, str, frozenset[str]]] = []
        i = 0
        while i < len(tokens):
            candidates = self._alias_candidates(tokens, i, relaxed)
            if candidates:
                # Prefer longest alias, then smallest normalised edit distance.
                def rank(c):
                    return (-c[0], c[2] / max(1, sum(len(t) for t in tokens[i:i + c[0]])))

                best = min(candidates, key=rank)
                span, canonical, distance, tier = best
                alternatives = frozenset(
                    c[1] for c in candidates if c[1] != canonical and rank(c) == rank(best) and distance > 0
                )
                found.append((i, span, canonical, distance, tier, alternatives))
                i += span
            else:
                i += 1
        return found

    # [96] Ingredient Detection — Strict matching first, relaxed only if nothing is found; excipients
    #     are dropped.
    def detect_ingredients(self, texts: list[str]) -> dict[str, IngredientEvidence]:
        """Find active ingredients in OCR texts (one text per rotation/reading).

        The strict tier is tried first on every text; the relaxed tier is used
        only if nothing at all was found strictly. Excipients are dropped.
        """
        token_lists = [normalize_text(t).split() for t in texts if t and t.strip()]
        for relaxed in (False, True):
            evidence: dict[str, IngredientEvidence] = {}
            for tokens in token_lists:
                for start, span, canonical, distance, tier, alternatives in self._scan(tokens, relaxed):
                    if canonical in EXCIPIENT_INGREDIENTS:
                        continue
                    ev = evidence.setdefault(canonical, IngredientEvidence(ingredient=canonical, tier=tier))
                    ev.count += 1
                    if distance < ev.best_distance:
                        ev.alternatives = set(alternatives)
                    elif distance == ev.best_distance:
                        ev.alternatives &= set(alternatives) if ev.alternatives else set()
                    ev.best_distance = min(ev.best_distance, distance)
                    if tier == "strict":
                        ev.tier = "strict"
                    sample = " ".join(tokens[start:start + span])
                    if sample not in ev.samples and len(ev.samples) < 3:
                        ev.samples.append(sample)
            if evidence:
                return evidence
        return {}

    # [97] Combination Partner Search — Looks for the missing partner of a known combination (e.g.
    #     clavulanic acid next to amoxicillin).
    def complete_with_partners(
        self,
        evidence: dict[str, IngredientEvidence],
        texts: list[str],
        min_similarity: float = 0.62,
        min_products: int = 20,
    ) -> list[str]:
        """Look for the missing partner of a detected ingredient in a known combination.

        Combination strips are the riskiest case: if OCR reads "Amoxycillin" but
        garbles "Clavulanate", the strip would look like plain amoxicillin. For
        every common dataset combination that contains a detected ingredient,
        the missing partner's names are searched with a looser, targeted
        tolerance. Hits are added as ``partner`` evidence (lower confidence).
        Returns the added ingredient names.
        """
        detected = set(evidence)
        if not detected:
            return []
        combo_counts: dict[tuple[str, ...], int] = defaultdict(int)
        for product in self.repo.products:
            if len(product.ingredients) > 1 and detected & set(product.ingredients):
                combo_counts[product.ingredients] += 1
        partners: set[str] = set()
        for combo, count in combo_counts.items():
            if count >= min_products and len(set(combo) - detected) == 1:
                partners |= set(combo) - detected
        if not partners:
            return []
        partner_aliases = [
            (alias, canonical)
            for alias, canonical in self.repo.alias_to_canonical.items()
            if canonical in partners and " " not in alias and len(alias) >= 7
        ]
        detected_aliases = [a for a, c in self.repo.alias_to_canonical.items() if c in detected and " " not in a]
        tokens = {t for text in texts for t in normalize_text(text).split() if len(t) >= 7}
        best: tuple[float, str, str] | None = None  # (similarity, canonical, token)
        for token in tokens:
            # A token that looks more like an already-detected ingredient is a
            # misread of that ingredient, not evidence for a partner.
            own = max((Levenshtein.normalized_similarity(token, a) for a in detected_aliases), default=0.0)
            for alias, canonical in partner_aliases:
                similarity = Levenshtein.normalized_similarity(token, alias)
                if similarity >= min_similarity and similarity > own and (best is None or similarity > best[0]):
                    best = (similarity, canonical, token)
        if best is None:
            return []
        _, canonical, token = best
        if not self.repo.is_known_composition(tuple(sorted(detected | {canonical}))):
            return []
        evidence[canonical] = IngredientEvidence(
            ingredient=canonical, count=1, best_distance=99, tier="partner", samples=[token]
        )
        return [canonical]

    # ----------------------------------------------------------------- brands
    # [98] Brand Detection — Finds dataset brand names in OCR text (exact, or one edit for long names)
    #     and their compositions.
    def detect_brands(self, texts: list[str]) -> list[BrandHit]:
        """Find dataset brand names in OCR text (exact stems, or 1 edit for long ones)."""
        counts: dict[str, int] = defaultdict(int)
        exact_flags: dict[str, bool] = {}
        for text in texts:
            tokens = normalize_text(text).split()
            # Split letter/number joins such as "paracip650" are already separated by normalisation of "-".
            i = 0
            while i < len(tokens):
                matched = False
                for size in (3, 2, 1):
                    gram_tokens = [t for t in tokens[i:i + size] if not t.isdigit()]
                    if len(gram_tokens) != size:
                        continue
                    gram = " ".join(gram_tokens)
                    if size == 1 and (len(gram) < 5 or gram in BRAND_STOPWORDS or gram in FORM_AND_RELEASE_WORDS):
                        continue
                    if self.repo.canonical_ingredient(gram):
                        continue  # ingredient names are handled by detect_ingredients
                    if gram in self.repo.by_stem:
                        counts[gram] += 1
                        exact_flags[gram] = True
                        i += size
                        matched = True
                        break
                    if size == 1 and len(gram) >= 7:
                        close = process.extractOne(gram, self._stems, scorer=Levenshtein.distance, score_cutoff=1)
                        if close and " " not in close[0] and close[0] not in BRAND_STOPWORDS:
                            counts[close[0]] += 1
                            exact_flags.setdefault(close[0], False)
                            i += 1
                            matched = True
                            break
                if not matched:
                    i += 1
        hits: list[BrandHit] = []
        for stem, count in counts.items():
            products = self.repo.products_for_stem(stem)
            compositions = sorted({p.ingredients for p in products})
            hits.append(
                BrandHit(
                    stem=stem,
                    compositions=compositions,
                    count=count,
                    exact=exact_flags.get(stem, False),
                    product_names=sorted({p.name for p in products})[:5],
                )
            )
        # Multi-word stems are more specific; then frequency.
        hits.sort(key=lambda h: (-len(h.stem.split()), -h.count, h.stem))
        return hits

    # ------------------------------------------------------------- prescriptions
    # [99] Generic Name Parsing — Covers a prescription name with ingredient names and reports the words
    #     left over.
    def _generic_parse(self, tokens: list[str]) -> tuple[list[str], list[str]]:
        """Cover tokens with ingredient aliases. Returns (ingredients, uncovered tokens)."""
        # One/two-letter tokens are OCR noise or filler ("SS", "iV") in names.
        content = [t for t in tokens if t not in NAME_FILLER_WORDS and (len(t) > 2 or t[-1].isdigit())]
        ingredients: list[str] = []
        covered: set[int] = set()
        for start, span, canonical, _distance, _tier, _alternatives in self._scan(content, relaxed=False):
            if canonical not in ingredients:
                ingredients.append(canonical)
            covered.update(range(start, start + span))
        uncovered = [t for idx, t in enumerate(content) if idx not in covered]
        return ingredients, uncovered

    # [100] Name Resolution Entry — Tries each spelling of a prescribed name and returns the first
    #     confident result.
    def resolve_name(self, *names: str | None) -> NameResolution:
        """Resolve prescription medicine name(s) to canonical ingredients.

        Several spellings of the same medicine may be passed (e.g. the OCR name
        and the abbreviation-expanded name); the first confident result wins.
        """
        queries = [q for q in dict.fromkeys(n for n in names if n and normalize_text(n))]
        best: NameResolution | None = None
        for query in queries:
            result = self._resolve_one(query)
            if result.resolved:
                return result
            if best is None or (result.candidates and not best.candidates):
                best = result
        return best or NameResolution(query=queries[0] if queries else "")

    # [101] Name Clean-up — Removes dosage-form words and numbers before resolving.
    def _resolve_one(self, query: str) -> NameResolution:
        norm = normalize_text(query)
        tokens = [
            t for t in norm.split()
            if t not in FORM_AND_RELEASE_WORDS or t in {"d", "ds"}
        ]
        tokens = [t for t in tokens if not any(ch.isdigit() for ch in t) or t in {"d3", "b12", "k2"}]
        if not tokens:
            return NameResolution(query=query)

        # [102] Resolution Step 1: Ingredient Names — Names written as ingredients ("Montelukast
        #     Levocetirizine") resolve directly.
        ingredients, uncovered = self._generic_parse(tokens)
        if ingredients and not uncovered:
            return NameResolution(
                query=query,
                ingredients=tuple(sorted(ingredients)),
                source="ingredient_vocabulary",
                matched_name=" + ".join(i.title() for i in ingredients),
                score=1.0,
            )

        # [103] Resolution Step 2: Brand Lookup — Exact product name, then exact brand stem, then a
        #     close brand stem (guarded against lookalikes).
        products = self.repo.products_for_key(norm)
        source = "brand_exact"
        score = 1.0
        if not products:
            stem = brand_stem(norm)
            products = self.repo.products_for_stem(stem) if stem else []
        if not products:
            stem = brand_stem(norm)
            if stem and len(stem) >= 5:
                matches = process.extract(stem, self._stems, scorer=fuzz.ratio, score_cutoff=88, limit=10)
                # Guard against lookalikes ("saline" -> "aline", "probiotic" ->
                # "ciprobiotic"): same first letter and a small absolute edit distance.
                matches = [
                    m for m in matches
                    if m[0][0] == stem[0]
                    and Levenshtein.distance(m[0], stem) <= allowed_edit_distance(len(stem))
                ]
                if matches:
                    top_score = matches[0][1]
                    top = [m for m in matches if m[1] >= top_score - 0.5]
                    products = [p for m in top for p in self.repo.products_for_stem(m[0])]
                    source, score = "brand_fuzzy", round(top_score / 100.0, 3)

        # [104] Composition Check and Ambiguity — One composition -> resolved; several different
        #     compositions -> marked ambiguous.
        if products:
            compositions: dict[tuple[str, ...], list[str]] = defaultdict(list)
            for p in products:
                compositions[p.ingredients].append(p.name)
            candidates = [
                {"ingredients": list(comp), "products": sorted(set(names))[:5]}
                for comp, names in sorted(compositions.items(), key=lambda kv: -len(kv[1]))
            ]
            if len(compositions) == 1:
                comp = next(iter(compositions))
                return NameResolution(
                    query=query,
                    ingredients=comp,
                    source=source,
                    matched_name=products[0].name,
                    score=score,
                    candidates=candidates,
                )
            return NameResolution(
                query=query,
                source=source,
                matched_name=products[0].name,
                score=score,
                candidates=candidates,
                ambiguous=True,
            )

        # [105] Resolution Step 3: Partial Generic Name — Some words are ingredients ("Cough Syrup
        #     Dextromethorphan"); otherwise the name stays unresolved.
        if ingredients:
            return NameResolution(
                query=query,
                ingredients=tuple(sorted(ingredients)),
                source="ingredient_vocabulary_partial",
                matched_name=" + ".join(i.title() for i in ingredients),
                score=0.7,
                unresolved_terms=uncovered,
            )
        return NameResolution(query=query, unresolved_terms=tokens)


# ======================================================= prescription items
# [106] Apply Resolution to an Item — Writes ingredients, source, verified flag and explanatory notes
#     onto one prescription item.
def apply_resolution(item: PrescriptionItem, resolver: MedicineResolver) -> None:
    """Fill one prescription item's ingredients (or notes explaining why not)."""
    result = resolver.resolve_name(item.medicine_name, item.normalized_name)
    item.resolution_candidates = result.candidates
    item.matched_product = result.matched_name
    item.ambiguous = result.ambiguous
    if result.resolved:
        item.ingredients = list(result.ingredients)
        item.resolution_source = result.source
        item.resolution_verified = result.source in {"ingredient_vocabulary", "brand_exact"}
        if result.source == "brand_fuzzy":
            item.notes.append(f"Name matched approximately to '{result.matched_name}' in the database.")
        if result.source == "ingredient_vocabulary_partial":
            item.notes.append(
                "Some words were not recognised as ingredients: " + ", ".join(result.unresolved_terms) + "."
            )
    elif result.ambiguous:
        item.resolution_source = "ambiguous"
        compositions = ["+".join(c["ingredients"]) for c in result.candidates[:3]]
        item.notes.append("Name matches products with different compositions: " + "; ".join(compositions) + ".")
    else:
        item.resolution_source = "unresolved"
        item.notes.append("Medicine not found in the medicine database; manual verification required.")


# [107] Resolve All Items — Resolves every prescription item; called by stage 4 of the analysis.
def resolve_items(items: list[PrescriptionItem], resolver: MedicineResolver) -> list[PrescriptionItem]:
    """Resolve every prescription item's ingredients from the medicine database."""
    for item in items:
        apply_resolution(item, resolver)
    return items
