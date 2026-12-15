"""Arabic/Levantine normalization and deterministic menu & delivery zone matching."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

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
