"""Arabic/Levantine normalization and deterministic menu & delivery zone matching."""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from contracts.schemas import (
    DeliveryZone,
    ExtractedItem,
    MatchedOrderLine,
    MenuCatalogItem,
)
from src.engine.money import quantize_jod, to_decimal

DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
PUNCT_RE = re.compile(r"[^\w\s\u0600-\u06FF]")
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

COLLOQUIAL_REPLACEMENTS: list[tuple[str, str]] = [
    ("صواني", "صينيه"),
    ("فانيليا", "فانيلا"),
    ("بسبوسه", "هريسه"),
    ("تيرامسو", "تيراميسو"),
    ("سينامون", "سينابون"),
    ("تورته", "كيكه"),
    ("عشرين نفر", "20 شخص"),
    ("عشر اشخاص", "10 اشخاص"),
    ("خمسطاعش نفر", "15 شخص"),
]

WHOLE_WORD_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\S)شوكو(?!\S)"), "شوكولاته"),
    (re.compile(r"(?<!\S)شوكولاته(?!\S)"), "شوكولاته"),
    (re.compile(r"(?<!\S)بكره(?!\S)"), "بكرا"),
]


@lru_cache(maxsize=4096)
def normalize_arabic(text: str) -> str:
    """Normalize Arabic/Levantine text for deterministic matching (memoized pure function)."""
    if not text:
        return ""
    cleaned = text.translate(ARABIC_DIGITS).strip().lower()
    cleaned = DIACRITICS_RE.sub("", cleaned)
    cleaned = re.sub(r"([\u0600-\u06FF])\1{2,}", r"\1", cleaned)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ؤ", "و")
        .replace("ئ", "ي")
    )
    cleaned = PUNCT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    for pat, dst in WHOLE_WORD_REPLACEMENTS:
        cleaned = pat.sub(dst, cleaned)
    for src, dst in COLLOQUIAL_REPLACEMENTS:
        cleaned = cleaned.replace(src, dst)
    return re.sub(r"\s+", " ", cleaned).strip()


@lru_cache(maxsize=64)
def _norm_markers(markers: tuple[str, ...]) -> tuple[str, ...]:
    """Normalise marker phrases the same way as queries so ئ/ة/أ spellings still match."""
    return tuple(dict.fromkeys((*markers, *(normalize_arabic(m) for m in markers))))


AMBIGUOUS_CAKE_QUERIES: frozenset[str] = frozenset(
    {
        "كيك",
        "كيكه",
        "كيكات",
        "تورته",
        "cake",
        "cakes",
        "custom cake",
        "custom cakes",
        "birthday cake",
    }
)

AMBIGUOUS_SWEETS_QUERIES: frozenset[str] = frozenset(
    {
        "حلو",
        "حلويات",
        "حلويات عربيه",
        "شي حلو",
        "اشي حلو",
        "حاجه حلوه",
        "sweets",
        "sweet",
        "dessert",
        "desserts",
        "arabic sweets",
    }
)

AMBIGUOUS_FOOD_QUERIES: frozenset[str] = frozenset(
    {
        "مخبوزات",
        "اكل",
        "طبخ",
        "bakery",
        "food",
        "menu",
        "قائمه",
        "قائمه الطعام",
    }
)

# Character-level fuzzy scoring between unrelated Arabic words is noisy ("باستا" is a
# substring of "سيباستيان", "ستيك" resembles "فستق"). A catalog match must therefore clear
# a strict floor, and read-only inquiries additionally need a shared content token.
MATCH_ACCEPT_SCORE = 80.0
INQUIRY_ACCEPT_SCORE = 80.0

# Units, containers, request words and generic dish words carry no SKU identity on their own.
_GENERIC_TOKENS: frozenset[str] = frozenset(
    {
        "صينيه",
        "صواني",
        "بوكس",
        "كيلو",
        "قطعه",
        "قطع",
        "حبه",
        "حبات",
        "شخص",
        "اشخاص",
        "نفر",
        "رول",
        "رولات",
        "كوب",
        "علبه",
        "طبق",
        "طنجره",
        "حجم",
        "كبير",
        "كبيره",
        "صغير",
        "صغيره",
        "وسط",
        "كيك",
        "كيكه",
        "كيكات",
        "حلو",
        "حلويات",
        "معجنات",
        "مخبوزات",
        "اكل",
        "طبخ",
        "كم",
        "قديش",
        "بكم",
        "بكام",
        "سعر",
        "سعره",
        "سعرها",
        "اسعار",
        "منيو",
        "قائمه",
        "توصيل",
        "توصيله",
        "بدي",
        "بدنا",
        "بدكم",
        "اريد",
        "ابغي",
        "ابغى",
        "ممكن",
        "هل",
        "في",
        "عندكم",
        "عندكو",
        "عندك",
        "شو",
        "ايش",
        "من",
        "على",
        "عن",
        "الى",
        "الي",
        "مع",
        "بدون",
        "لو",
        "سمحت",
        "فضلك",
        "how",
        "much",
        "many",
        "is",
        "are",
        "the",
        "and",
        "for",
        "you",
        "your",
        "have",
        "has",
        "do",
        "does",
        "can",
        "i",
        "we",
        "want",
        "need",
        "would",
        "like",
        "buy",
        "order",
        "price",
        "cost",
        "of",
        "to",
        "a",
        "an",
        "me",
        "get",
    }
)


def content_tokens(normalized_text: str) -> frozenset[str]:
    """Distinctive (non-unit, non-request) tokens used to ground a catalog mention."""
    tokens: set[str] = set()
    for token in normalized_text.split():
        if token.isdigit():
            continue
        core = token[2:] if token.startswith("ال") and len(token) >= 5 else token
        if len(core) < 3 or core in _GENERIC_TOKENS:
            continue
        tokens.add(core)
    return frozenset(tokens)


class MenuMatcher:
    """Deterministic catalog and delivery-zone matcher backed by authoritative JSON data."""

    def __init__(
        self,
        catalog_items: list[MenuCatalogItem],
        delivery_zones: list[DeliveryZone],
    ) -> None:
        self.catalog = catalog_items
        self.zones = delivery_zones
        self._catalog_by_id = {item.item_id: item for item in catalog_items}
        self._zones_by_id = {zone.zone_id: zone for zone in delivery_zones}
        # Normalization is the expensive part of fuzzy matching; do it once per catalog.
        self._catalog_candidates: list[tuple[MenuCatalogItem, list[str]]] = [
            (
                item,
                [
                    norm
                    for cand in (item.name_ar, item.name_en, *item.aliases)
                    if (norm := normalize_arabic(cand))
                ],
            )
            for item in catalog_items
        ]
        self._zone_candidates: list[tuple[DeliveryZone, list[str]]] = [
            (
                zone,
                [
                    norm
                    for cand in (zone.name_ar, zone.name_en, *zone.aliases)
                    if (norm := normalize_arabic(cand))
                ],
            )
            for zone in delivery_zones
        ]

    @classmethod
    def from_files(
        cls,
        catalog_path: str | Path,
        zones_path: str | Path,
    ) -> MenuMatcher:
        """Load authoritative catalog and delivery zones from JSON files."""
        catalog_raw = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        zones_raw = json.loads(Path(zones_path).read_text(encoding="utf-8"))
        return cls(
            catalog_items=[MenuCatalogItem.model_validate(item) for item in catalog_raw],
            delivery_zones=[DeliveryZone.model_validate(zone) for zone in zones_raw],
        )

    def get_item(self, item_id: str) -> MenuCatalogItem | None:
        """Return catalog item by ID."""
        return self._catalog_by_id.get(item_id)

    def get_zone(self, zone_id: str) -> DeliveryZone | None:
        """Return delivery zone by ID."""
        return self._zones_by_id.get(zone_id)

    def is_ambiguous_item_query(self, raw_name: str) -> list[MenuCatalogItem] | None:
        """Return candidate catalog options when `raw_name` is a generic category without SKU/flavor."""
        query = normalize_arabic(raw_name)
        for prefix in (
            "عاوز اشتري ",
            "عاوزه اشتري ",
            "بدي اشتري ",
            "اريد شراء ",
            "عاوز ",
            "عاوزه ",
            "عاوزها ",
            "اشتري ",
            "ابغي ",
            "ابغى ",
            "بدي ",
            "بدنا ",
            "اريد ",
            "اطلب ",
            "محتاج ",
            "محتاجه ",
            "لو سمحت ",
            "من فضلك ",
            "i would like to buy ",
            "i want to buy ",
            "i want ",
            "would like ",
            "to buy ",
            "buy ",
            "order ",
            "please ",
        ):
            p_norm = normalize_arabic(prefix)
            if query.startswith(f"{p_norm} "):
                query = query[len(p_norm) + 1 :].strip()
        if not query:
            return None
        if query in AMBIGUOUS_CAKE_QUERIES:
            cakes = [
                c
                for c in self.catalog
                if c.category in {"celebration_cakes", "custom_cakes"} or c.is_custom_cake
            ]
            preferred_ids = ["CAKE-CHOC-20", "CAKE-REDV-15", "CAKE-LOTUS-15", "CHEESE-SAN-SEB"]
            by_id = {c.item_id: c for c in cakes}
            ordered = [by_id[i] for i in preferred_ids if i in by_id]
            return ordered[:4] or cakes[:4]
        if query in AMBIGUOUS_SWEETS_QUERIES:
            sweets = [c for c in self.catalog if c.category == "arabic_sweets"]
            preferred_ids = [
                "KUNAFA-NABULSI-TRAY",
                "MAMOOL-DATE-KG",
                "BAKLAVA-PIST-KG",
                "WARBAT-CREAM-TRAY",
            ]
            ordered = [self._catalog_by_id[i] for i in preferred_ids if i in self._catalog_by_id]
            return ordered[:4] or sweets[:4] or self.catalog[:4]
        if query in AMBIGUOUS_FOOD_QUERIES:
            preferred_ids = [
                "CAKE-CHOC-20",
                "KUNAFA-NABULSI-TRAY",
                "TIRA-TRAY",
                "BROWNIE-BOX-12",
            ]
            ordered = [self._catalog_by_id[i] for i in preferred_ids if i in self._catalog_by_id]
            return ordered[:4] or self.catalog[:4]
        return None

    def match_item(self, extracted: ExtractedItem) -> MatchedOrderLine | None:
        """Match a single extracted item to an authoritative catalog entry."""
        if self.is_ambiguous_item_query(extracted.raw_name) is not None:
            return None
        query = normalize_arabic(extracted.raw_name)
        if not query:
            return None

        best_item: MenuCatalogItem | None = None
        best_score = -1.0

        for item, candidates in self._catalog_candidates:
            item_best = 0.0
            for cand_norm in candidates:
                if query == cand_norm:
                    score = 100.0
                elif (
                    min(len(query), len(cand_norm)) >= 3
                    and (query in cand_norm or cand_norm in query)
                ):
                    overlap = min(len(query), len(cand_norm)) / max(len(query), len(cand_norm))
                    score = 86.0 + (12.0 * overlap)
                else:
                    score = max(
                        float(fuzz.token_set_ratio(query, cand_norm)),
                        float(fuzz.WRatio(query, cand_norm)) * 0.92,
                    )
                if score > item_best:
                    item_best = score

            # Servings / size disambiguation bonus
            if extracted.servings is not None and item.is_custom_cake:
                if f"({extracted.servings}" in item.name_en or str(extracted.servings) in item.item_id:
                    item_best += 12.0
                elif (
                    extracted.servings >= 16
                    and "20" in item.item_id
                    or extracted.servings <= 15
                    and "15" in item.item_id
                ):
                    item_best += 8.0

            # Disambiguate kunafa coarse vs fine
            if "ناعم" in query and "NAEMA" in item.item_id or "خشن" in query and "KHISHNA" in item.item_id:
                item_best += 12.0

            # Disambiguate maamoul fillings
            if "جوز" in query and "WALNUT" in item.item_id or "فستق" in query and "PIST" in item.item_id or "مشكل" in query and "MIX" in item.item_id or "تمر" in query and "DATE" in item.item_id:
                item_best += 12.0

            if item_best > best_score:
                best_score = item_best
                best_item = item

        if best_item is None or best_score < MATCH_ACCEPT_SCORE:
            # Below the floor the wording is not evidenced as a catalog SKU. Never guess a SKU:
            # the caller must ask or refuse instead of pricing something the customer didn't order.
            return None

        qty = float(extracted.quantity)
        unit_price = float(best_item.price_jod)
        line_total = max(0.001, float(quantize_jod(to_decimal(unit_price) * to_decimal(qty))))
        return MatchedOrderLine(
            item_id=best_item.item_id,
            name_ar=best_item.name_ar,
            name_en=best_item.name_en,
            raw_query=extracted.raw_name,
            match_score=min(100.0, round(best_score, 2)),
            quantity=qty,
            unit=best_item.unit,
            unit_price_jod=unit_price,
            line_total_jod=line_total,
            is_custom_cake=best_item.is_custom_cake,
            servings=extracted.servings,
            custom_inscription=extracted.custom_inscription,
        )

    def match_items(self, items: list[ExtractedItem]) -> tuple[list[MatchedOrderLine], list[str]]:
        """Match a list of extracted items; returns (matched_lines, unmatched_raw_names)."""
        matched: list[MatchedOrderLine] = []
        unmatched: list[str] = []
        for item in items:
            m = self.match_item(item)
            if m is None:
                unmatched.append(item.raw_name)
            else:
                matched.append(m)
        return matched, unmatched

    def match_zone(self, raw_zone: str | None) -> DeliveryZone | None:
        """Match a delivery zone string in Arabic/English to an authoritative zone."""
        if not raw_zone:
            return None
        query = normalize_arabic(raw_zone)
        if not query:
            return None

        best_zone: DeliveryZone | None = None
        best_score = 0.0
        for zone, candidates in self._zone_candidates:
            for cand_norm in candidates:
                if query == cand_norm:
                    score = 98.0
                elif (
                    min(len(query), len(cand_norm)) >= 3
                    and (cand_norm in query or query in cand_norm)
                ):
                    score = 90.0
                else:
                    score = float(fuzz.token_set_ratio(query, cand_norm))
                if score > best_score:
                    best_score = score
                    best_zone = zone
        if best_score < 65.0:
            return None
        return best_zone

    @staticmethod
    def is_full_menu_request(query_text: str) -> bool:
        """True when the customer explicitly asks to see the complete/full menu."""
        norm_q = normalize_arabic(query_text)
        low_q = query_text.lower()
        markers = (
            "المنيو الكامل",
            "المنيو كامل",
            "منيو كامل",
            "القائمه الكامله",
            "القائمه كامله",
            "قائمه كامله",
            "كل القائمه",
            "كل الاصناف",
            "جميع الاصناف",
            "كل المنيو",
            "المنيو كله",
            "الاصناف كلها",
            "كل الاكلات",
            "كل الحلويات",
            "full menu",
            "all items",
            "entire menu",
            "complete menu",
            "whole menu",
        )
        return any(m in norm_q or m in low_q for m in _norm_markers(markers))

    @staticmethod
    def _has_specific_item_mention(norm_q: str, low_q: str) -> bool:
        """True when a query mentions a concrete bakery item (so don't swallow it as full menu)."""
        specific_terms = (
            "كيكه شوك",
            "كيك شوك",
            "ريد فيلفت",
            "لوتس",
            "سيباستيان",
            "تشيز كيك",
            "كنافه",
            "معمول",
            "بقلاوه",
            "وربات",
            "تيراميسو",
            "تيرامسو",
            "براونيز",
            "براوني",
            "سينابون",
            "سينامون",
            "كوكيز",
            "red velvet",
            "cheesecake",
            "kunafa",
            "maamoul",
            "baklava",
            "warbat",
            "tiramisu",
            "brownie",
            "cinnabon",
            "cookies",
            "lotus",
        )
        return any(normalize_arabic(t) in norm_q or t in low_q for t in specific_terms)

    @classmethod
    def is_menu_browse_request(cls, query_text: str) -> bool:
        """True when the customer asks to browse the menu generally (full or overview)."""
        if cls.is_full_menu_request(query_text):
            return True
        norm_q = normalize_arabic(query_text)
        low_q = (query_text or "").lower()
        if cls._has_specific_item_mention(norm_q, low_q):
            return False
        browse_markers = (
            "اصناف ايه",
            "ايه الاصناف",
            "عندكم اصناف",
            "عندكو اصناف",
            "شو عندكم",
            "شو في عندكم",
            "عندكم ايه",
            "عندكو ايه",
            "ايه عندكم",
            "ايش عندكم",
            "وش عندكم",
            "شو الاصناف",
            "الاصناف",
            "المنتجات",
            "الاسعار",
            "عرض الاسعار",
            "هات المنيو",
            "ابعت المنيو",
            "وريني المنيو",
            "عايز المنيو",
            "بدي المنيو",
            "المنيو",
            "منيو",
            "مينيو",
            "المينيو",
            "مينو",
            "المينو",
            "القائمه",
            "قائمه",
            "قايمه",
            "كاتالوج",
            "قائمه الاسعار",
            "وريني الاصناف",
            "اعرض الاصناف",
            "what do you have",
            "your menu",
            "show menu",
            "the menu",
            "menu please",
        )
        if any(m in norm_q or m in low_q for m in _norm_markers(browse_markers)):
            return True
        # Handle code-switched voice phrases like "الـ menu", "الـmenu", "الmenu", "al-menu"
        de_tatweel = re.sub(r"ـ+", "", low_q)
        de_prefixed = re.sub(r"(?:^|\s)(?:ال|al)[\s\-]*(?=(?:menu|catalog|catalogue)\b)", " ", de_tatweel)
        return bool(re.search(r"(?<![a-z])(?:menu|catalog|catalogue)(?![a-z])", de_prefixed))

    def search_menu_for_inquiry(self, query_text: str, top_k: int = 4) -> list[MenuCatalogItem]:
        """Return top matching catalog items for read-only customer price inquiries."""
        norm_q = normalize_arabic(query_text)

        if self.is_full_menu_request(query_text) or self.is_menu_browse_request(query_text):
            return list(self.catalog)

        amb = self.is_ambiguous_item_query(query_text)
        if amb is not None:
            return amb[:top_k]
        # Generic cake mention inside a longer phrase like "how much are your cakes?"
        if any(w in norm_q.split() for w in ("كيك", "كيكه", "كيكات", "cake", "cakes")) and not any(
            fl in norm_q
            for fl in (
                "شوكو",
                "شوكولاته",
                "فانيلا",
                "ريد فيلفت",
                "فستق",
                "لوتس",
                "تشيز",
                "سيباستيان",
                "chocolate",
                "vanilla",
                "velvet",
                "pistachio",
                "lotus",
                "cheese",
            )
        ):
            cakes = self.is_ambiguous_item_query("cake")
            if cakes:
                return cakes[:top_k]

        query_tokens = content_tokens(norm_q)
        scored: list[tuple[float, MenuCatalogItem]] = []
        for item, candidates in self._catalog_candidates:
            best = 0.0
            for cand_norm in candidates:
                best = max(best, self._inquiry_score(norm_q, query_tokens, cand_norm))
            if best >= INQUIRY_ACCEPT_SCORE:
                scored.append((best, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    @staticmethod
    def _inquiry_score(
        norm_q: str, query_tokens: frozenset[str], cand_norm: str
    ) -> float:
        """Score one catalog name for a read-only inquiry without substring noise.

        Unrelated Arabic words share characters ("باستا" inside "سيباستيان"), so a strong
        score requires an exact/containment hit or a shared distinctive token. Pure
        character similarity is only a typo-tolerance fallback and never rewards substrings.
        """
        if norm_q == cand_norm:
            return 100.0
        if min(len(norm_q), len(cand_norm)) >= 3 and (
            cand_norm in norm_q or norm_q in cand_norm
        ):
            return 95.0
        shared = query_tokens & content_tokens(cand_norm)
        if shared and query_tokens:
            return 85.0 + (15.0 * len(shared) / len(query_tokens))
        return max(float(fuzz.token_set_ratio(norm_q, cand_norm)), float(fuzz.ratio(norm_q, cand_norm)))

    def search_zones_for_inquiry(self, query_text: str) -> list[DeliveryZone]:
        """Return any delivery zones mentioned in an inquiry string."""
        norm_q = normalize_arabic(query_text)
        found: list[DeliveryZone] = []
        for zone, candidates in self._zone_candidates:
            if zone.zone_id == "PICKUP":
                continue
            for cand_norm in candidates:
                if cand_norm in norm_q:
                    found.append(zone)
                    break
        return found

    # ------------------------------------------------------------------
    # Deterministic Arabic Fuzzy Menu Similarity Engine (zero LLM calls)
    # ------------------------------------------------------------------
    def _ensure_fuzzy_index(self) -> tuple[
        list[tuple[MenuCatalogItem, list[str], list[str], list[str]]],
        dict[str, float],
    ]:
        cached = getattr(self, "_fuzzy_index_cache", None)
        if cached is not None:
            return cached

        entries: list[tuple[MenuCatalogItem, list[str], list[str], list[str]]] = []
        df: dict[str, int] = {}
        for item in self.catalog:
            # Build clean reference names (Arabic name + Arabic aliases)
            raw_names = [item.name_ar, *[a for a in (item.aliases or []) if any("\u0600" <= ch <= "\u06ff" for ch in a)]]
            norm_names: list[str] = []
            seen_n: set[str] = set()
            for nm in raw_names:
                n = normalize_arabic_for_matching(nm)
                if n and n not in seen_n:
                    seen_n.add(n)
                    norm_names.append(n)
            raw_toks = _item_content_tokens(item.name_ar)
            stem_toks = [strip_arabic_prefixes(t) for t in raw_toks]
            doc_set = set(stem_toks)
            for t in doc_set:
                df[t] = df.get(t, 0) + 1
            entries.append((item, norm_names, raw_toks, stem_toks))

        n_docs = max(1, len(self.catalog))
        idf = {t: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0 for t, count in df.items()}
        cached = (entries, idf)
        self._fuzzy_index_cache = cached
        return cached

    def _zone_strip_tokens(self) -> frozenset[str]:
        cached = getattr(self, "_zone_strip_cache", None)
        if cached is not None:
            return cached
        toks: set[str] = set()
        for zone in self.zones:
            if zone.zone_id == "PICKUP":
                continue
            for nm in (zone.name_ar, *(zone.aliases or [])):
                for t in normalize_arabic_for_matching(nm).split():
                    if len(t) >= 3:
                        toks.add(t)
                        toks.add(strip_arabic_prefixes(t))
        res = frozenset(toks)
        self._zone_strip_cache = res
        return res

    def match_menu_fuzzy(self, query_text: str) -> FuzzyMenuMatchResult:
        """Score a noisy Arabic voice/text utterance against the active tenant's catalog.

        Deterministic, zero-LLM, precision-first:
        - `direct`: score >= DIRECT_MATCH_THRESHOLD with exact core token alignment
        - `single_suggestion`: clear top-1 winner above SUGGESTION_MIN_THRESHOLD
        - `disambiguation`: top-2 within MARGIN_DELTA above SUGGESTION_MIN_THRESHOLD
        - `none`: empty query, unrelated noise, or below threshold / anchor floor
        """
        raw_q = (query_text or "").strip()
        if not raw_q:
            return FuzzyMenuMatchResult(mode="none", candidates=[], cleaned_query="")

        # Strip zone/address noise tokens when extracting item query tokens
        extra_strip = self._zone_strip_tokens()
        q_tokens = extract_query_content_tokens(raw_q, extra_stop_tokens=extra_strip)
        if not q_tokens:
            return FuzzyMenuMatchResult(mode="none", candidates=[], cleaned_query="")

        q_stems = [strip_arabic_prefixes(t) for t in q_tokens]
        cleaned_query = " ".join(q_stems)
        q_phon = [arabic_phonetic_skeleton(t) for t in q_stems]

        entries, idf = self._ensure_fuzzy_index()
        if not entries:
            return FuzzyMenuMatchResult(mode="none", candidates=[], cleaned_query=cleaned_query)

        scored: list[tuple[FuzzyMenuCandidate, bool]] = []
        q_tri_str = f" {cleaned_query} "
        for item, norm_names, raw_item_toks, stem_item_toks in entries:
            if not stem_item_toks:
                continue
            item_phon = [arabic_phonetic_skeleton(t) for t in stem_item_toks]

            # Signal 1: IDF-weighted soft token recall (0.60 q_cov + 0.40 i_cov)
            q_num = 0.0
            q_den = 0.0
            matched_toks: list[str] = []
            max_tok_sim = 0.0
            exact_stem_hits = 0
            for q_raw, q_st in zip(q_tokens, q_stems, strict=False):
                best_sim = 0.0
                best_idf = 1.0
                best_item_tok = ""
                best_exact = False
                for i_raw, i_st in zip(raw_item_toks, stem_item_toks, strict=False):
                    if q_raw == i_raw or q_st == i_st:
                        sim = 1.0
                        is_ex = True
                    else:
                        sim = _char_token_similarity(q_st, i_st)
                        is_ex = False
                    if sim > best_sim:
                        best_sim = sim
                        best_idf = idf.get(i_st, 1.0)
                        best_item_tok = i_st
                        best_exact = is_ex
                if best_sim >= FUZZY_TOKEN_NOISE_FLOOR:
                    q_num += best_idf * best_sim
                    q_den += max(best_idf, 1.0)
                    matched_toks.append(best_item_tok)
                    if best_sim > max_tok_sim:
                        max_tok_sim = best_sim
                    if best_exact:
                        exact_stem_hits += 1
                else:
                    q_den += max(best_idf, 1.0)
            q_cov = q_num / q_den if q_den > 0 else 0.0

            i_num = 0.0
            i_den = 0.0
            for i_st in stem_item_toks:
                w = idf.get(i_st, 1.0)
                i_den += w
                best_i_sim = max(
                    (1.0 if q_st == i_st else _char_token_similarity(q_st, i_st) for q_st in q_stems),
                    default=0.0,
                )
                if best_i_sim >= FUZZY_TOKEN_NOISE_FLOOR:
                    i_num += w * best_i_sim
            i_cov = i_num / i_den if i_den > 0 else 0.0
            s_tok = 0.60 * q_cov + 0.40 * i_cov

            # Minimum anchor rule: require >= 1 token with char sim >= 0.72
            if max_tok_sim < FUZZY_MIN_ANCHOR_SIM:
                continue

            # Signal 2: Character 3-gram Dice similarity (best across cleaned name + aliases)
            item_core_str = " ".join(stem_item_toks)
            ngram_candidates = [item_core_str, *norm_names]
            s_ngram = max(_trigram_dice(q_tri_str, f" {cand} ") for cand in ngram_candidates if cand)

            # Signal 3: Whole-phrase SequenceMatcher similarity
            s_seq = max(
                SequenceMatcher(None, cleaned_query, cand).ratio()
                for cand in ngram_candidates
                if cand
            )

            # Signal 4: Arabic phonetic-skeleton token match ratio
            phon_hits = 0
            for qp in q_phon:
                if not qp:
                    continue
                if any(
                    qp == ip or (min(len(qp), len(ip)) >= 3 and _char_token_similarity(qp, ip) >= 0.80)
                    for ip in item_phon
                    if ip
                ):
                    phon_hits += 1
            s_phon = phon_hits / len(q_phon) if q_phon else 0.0

            composite = round(
                0.55 * s_tok + 0.20 * s_ngram + 0.15 * s_seq + 0.10 * s_phon,
                4,
            )
            # Determine if this is an unambiguous direct match (no misheard primary noun)
            all_query_exact = exact_stem_hits == len(q_stems) and exact_stem_hits >= 1
            # Also allow direct match when every token matched exactly and core noun is present
            is_direct = composite >= FUZZY_DIRECT_MATCH_THRESHOLD and all_query_exact

            scored.append(
                (
                    FuzzyMenuCandidate(
                        item_id=item.item_id,
                        name_ar=item.name_ar,
                        price_jod=quantize_jod(to_decimal(item.price_jod)),
                        score=composite,
                        matched_tokens=list(dict.fromkeys(matched_toks)),
                        token_score=round(s_tok, 4),
                        ngram_score=round(s_ngram, 4),
                    ),
                    is_direct,
                )
            )

        if not scored:
            return FuzzyMenuMatchResult(mode="none", candidates=[], cleaned_query=cleaned_query)

        scored.sort(key=lambda pair: pair[0].score, reverse=True)
        top1, top1_direct = scored[0]
        s1 = top1.score
        s2 = scored[1][0].score if len(scored) > 1 else 0.0

        # Direct exact match (no typo friction)
        if top1_direct and (s1 - s2 >= FUZZY_MARGIN_DELTA or len(scored) == 1 or s1 >= 0.92):
            return FuzzyMenuMatchResult(
                mode="direct",
                candidates=[top1],
                cleaned_query=cleaned_query,
            )

        # Below suggestion threshold -> never guess wildly
        if s1 < FUZZY_SUGGESTION_MIN_THRESHOLD:
            return FuzzyMenuMatchResult(mode="none", candidates=[], cleaned_query=cleaned_query)

        # Ambiguous top-2 within margin
        if len(scored) > 1 and s2 >= FUZZY_SUGGESTION_MIN_THRESHOLD and (s1 - s2) < FUZZY_MARGIN_DELTA:
            return FuzzyMenuMatchResult(
                mode="disambiguation",
                candidates=[top1, scored[1][0]],
                cleaned_query=cleaned_query,
            )

        return FuzzyMenuMatchResult(
            mode="single_suggestion",
            candidates=[top1],
            cleaned_query=cleaned_query,
        )


# ---------------------------------------------------------------------------
# Fuzzy Arabic Normalization, Stop-word Filtering & Scoring Helpers
# ---------------------------------------------------------------------------

FUZZY_DIRECT_MATCH_THRESHOLD = 0.88
FUZZY_SUGGESTION_MIN_THRESHOLD = 0.52
FUZZY_TOKEN_NOISE_FLOOR = 0.62
FUZZY_MIN_ANCHOR_SIM = 0.72
FUZZY_MARGIN_DELTA = 0.08
FUZZY_HIGH_CONFIDENCE_SINGLE = 0.75

_MATCH_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_MATCH_PUNCT_RE = re.compile(r"[،؛؟۔«»…ـ.,!?\-()\"'/\\:+*#&|]+")
_MATCH_PREFIXES: tuple[str, ...] = ("وال", "بال", "كال", "فال", "لل", "ال")

_FUZZY_STOP_WORDS: frozenset[str] = frozenset(
    {
        # Colloquial order verbs & fillers (Egyptian + Levantine + MSA)
        "ماشي", "طيب", "اوكي", "اوك", "تمام", "اخد", "اخذ", "باخد", "هاخد", "باخذ", "هاخذ",
        "بدي", "بدنا", "عايز", "عاوزه", "عاوز", "ابغي", "ممكن", "لو", "سمحت", "سمحتي",
        "اعطيني", "عطيني", "هات", "هاتلي", "جيب", "جيبلي", "اطلب", "بطلب", "اريد", "نريد",
        "حب", "بحب", "احجز", "احجزلي", "احجزيلي", "من", "فضلك", "يا", "اسطي", "اسا", "باشا",
        "معلم", "بليز", "يلا", "خلص", "خلاص", "في", "علي", "على", "الي", "الى", "عند",
        "او", "ولا", "و", "بس", "يعني", "كده", "هيك", "شويه", "شو", "ايه", "ايش", "لي",
        "لك", "لنا", "هذا", "هاذا", "ده", "دي", "ابعت", "ابعتلي", "ابعث", "ابعثلي", "وصل",
        "وصللي", "ارسلي", "ارسل", "وريني",
        # Quantities & numbers
        "واحد", "واحده", "اثنين", "ثنتين", "اتنين", "تلاته", "ثلاثه", "تلات", "ثلاث",
        "اربعه", "اربع", "خمسه", "خمس", "سته", "ست", "سبعه", "سبع", "تمانيه", "ثمانيه",
        "تسعه", "تسع", "عشره", "عشر", "نص", "نصف", "ربع", "شخص", "نفر", "اشخاص", "قطع",
        # Packaging / unit tokens (stripped from query; also excluded from item denominator)
        "كيلو", "كيلوغرام", "كيلوجرام", "كغ", "غرام", "جرام", "صينيه", "صواني", "بوكس",
        "علبه", "علب", "قطعه", "حبه", "حبات", "دسته", "صحن", "سدر", "طرد", "كبيره", "صغيره",
        "وسط", "فاخر", "فاخره", "طازجه", "طازج", "ايطالي", "ايطاليه",
        # Fulfillment / timing filler words (preserved separately before stripping)
        "توصيل", "استلام", "دليفري", "ديليفري", "مطبخ", "فرع", "عنوان", "شارع", "عماره",
        "اليوم", "بكره", "بكرا", "غدا", "الساعه", "ساعه", "الصبح", "الظهر", "العصر", "المساء",
        "بليل", "مساء", "صباحا", "مساءا", "الخميس", "الجمعه", "السبت", "الاحد", "الاثنين",
        "الثلاثاء", "الاربعاء",
        # English order fillers
        "i", "want", "would", "like", "please", "give", "me", "get", "order", "delivery",
        "pickup", "to", "for", "a", "an", "the", "kg", "box", "tray", "of", "with", "tomorrow",
        "today",
    }
)

_PACKAGING_WORDS: frozenset[str] = frozenset(
    {
        "كيلو", "كيلوغرام", "كغ", "صينيه", "صواني", "بوكس", "علبه", "علب", "قطعه", "قطع",
        "حبه", "حبات", "دسته", "صحن", "شخص", "نفر", "اشخاص", "فاخر", "فاخره",
    }
)

_PHONETIC_TRANS = str.maketrans(
    {
        "ك": "ق",
        "غ": "ق",
        "ط": "ت",
        "ص": "س",
        "ث": "س",
        "ض": "د",
        "ذ": "د",
        "ظ": "د",
        "ه": "ح",
    }
)


class FuzzyMenuCandidate(BaseModel):
    """One deterministic fuzzy-matched menu candidate with component scores."""

    item_id: str
    name_ar: str
    price_jod: Decimal
    score: float
    matched_tokens: list[str]
    token_score: float
    ngram_score: float


class FuzzyMenuMatchResult(BaseModel):
    """Result of deterministic Arabic fuzzy menu similarity matching."""

    mode: Literal["direct", "single_suggestion", "disambiguation", "none"]
    candidates: list[FuzzyMenuCandidate] = Field(default_factory=list)
    cleaned_query: str = ""


class PendingItemConfirmation(BaseModel):
    """Tenant-scoped two-turn 'Did you mean...?' confirmation state with TTL."""

    thread_id: str
    tenant_id: str | None = None
    heard_text: str
    candidates: list[FuzzyMenuCandidate]
    preserved_quantity: float | int | None = None
    preserved_unit: str | None = None
    preserved_fulfillment: str | None = None
    preserved_zone_code: str | None = None
    preserved_time_text: str | None = None
    created_at_epoch: float
    ttl_seconds: int = 900


def normalize_arabic_for_matching(text: str) -> str:
    """Multi-layer Arabic normalizer unifying Egyptian, Levantine, and MSA spellings."""
    if not text:
        return ""
    cleaned = text.translate(ARABIC_DIGITS).strip().lower()
    cleaned = _MATCH_DIACRITICS_RE.sub("", cleaned)
    cleaned = _MATCH_PUNCT_RE.sub(" ", cleaned)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ٱ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("ئ", "ي")
        .replace("ؤ", "و")
    )
    # Collapse accidental character elongations (كناااافة -> كنافه)
    cleaned = re.sub(r"(.)\1{2,}", r"\1", cleaned)
    cleaned = re.sub(r"[^\w\u0600-\u06ff\s]+", " ", cleaned, flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def strip_arabic_prefixes(token: str) -> str:
    """Strip common definite/conjunction prefixes from tokens of length >= 4."""
    if len(token) < 4:
        return token
    for pref in _MATCH_PREFIXES:
        if token.startswith(pref) and len(token) - len(pref) >= 3:
            return token[len(pref) :]
    return token


def _item_content_tokens(name_ar: str) -> list[str]:
    norm = normalize_arabic_for_matching(name_ar)
    out: list[str] = []
    for tok in norm.split():
        if not tok or tok.isdigit():
            continue
        stem = strip_arabic_prefixes(tok)
        if tok in _PACKAGING_WORDS or stem in _PACKAGING_WORDS or len(stem) < 2:
            continue
        out.append(tok)
    return out


def extract_query_content_tokens(
    text: str,
    *,
    extra_stop_tokens: frozenset[str] = frozenset(),
) -> list[str]:
    """Strip colloquial order verbs, quantities, units, and filler words."""
    norm = normalize_arabic_for_matching(text)
    if not norm:
        return []
    stop_all = _FUZZY_STOP_WORDS | extra_stop_tokens
    out: list[str] = []
    for tok in norm.split():
        if not tok or tok.isdigit() or re.fullmatch(r"\d+", tok):
            continue
        stem = strip_arabic_prefixes(tok)
        if tok in stop_all or stem in stop_all:
            continue
        if len(stem) < 2:
            continue
        out.append(tok)
    return out


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _char_token_similarity(a: str, b: str) -> float:
    """Blend difflib SequenceMatcher ratio with normalized Levenshtein similarity."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    from difflib import SequenceMatcher

    seq = SequenceMatcher(None, a, b).ratio()
    max_len = max(len(a), len(b))
    lev = 1.0 - (_levenshtein_distance(a, b) / max_len)
    return 0.5 * (seq + lev)


def _trigram_dice(a: str, b: str) -> float:
    if len(a) < 3 or len(b) < 3:
        return 0.0
    tri_a = {a[i : i + 3] for i in range(len(a) - 2)}
    tri_b = {b[i : i + 3] for i in range(len(b) - 2)}
    if not tri_a or not tri_b:
        return 0.0
    return (2.0 * len(tri_a & tri_b)) / (len(tri_a) + len(tri_b))


def arabic_phonetic_skeleton(token: str) -> str:
    """Collapse common Arabic STT consonant confusions and internal long vowels."""
    if not token:
        return ""
    s = token.translate(_PHONETIC_TRANS)
    if len(s) >= 4:
        # Preserve first & last character, drop internal long vowels ا/و/ي
        mid = re.sub(r"[اوي]", "", s[1:-1])
        s = s[0] + mid + s[-1]
    return s
