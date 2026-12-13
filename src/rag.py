"""Menu RAG: deterministic retrieval over the catalog, delivery zones and a knowledge file.

No embeddings or external services: Arabic normalisation, light stemming, typo-tolerant token
matching, synonym expansion and BM25 ranking. The result is a short, grounded context block that
is injected into the system prompt on every turn, so even a small LLM answers from the owner's
own data instead of guessing.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz, process

from src.engine.menu_matcher import normalize_arabic

ALLERGEN_AR = {
    "gluten": "جلوتين",
    "dairy": "ألبان",
    "eggs": "بيض",
    "soy": "صويا",
    "tree_nuts": "مكسرات",
    "pistachio": "فستق",
    "walnut": "جوز",
    "almond": "لوز",
    "hazelnut": "بندق",
    "sesame": "سمسم",
    "pine_nuts": "صنوبر",
}
CATEGORY_AR = {
    "custom_cakes": "كيكات مناسبات",
    "cakes_desserts": "حلويات وكيكات جاهزة",
    "arabic_sweets": "حلويات عربية",
    "pastries_baked": "مخبوزات وخبز",
    "savory_bakery": "معجنات مالحة",
    "savory_kitchen": "أكلات مطبخ ووجبات",
}
UNIT_AR = {"cake": "للكيكة", "tray": "للصينية", "box": "للبوكس", "kg": "للكيلو", "piece": "للحبة"}
UNIT_NOUN_AR = {"cake": "كيكة", "tray": "صينية", "box": "بوكس", "kg": "كيلو", "piece": "حبة"}

_STOP = {
    "بدي", "بدنا", "بدك", "عايز", "عاوز", "حابب", "اريد", "ابغي", "نفسي", "ممكن", "لو", "سمحت",
    "هل", "عندكم", "عندك", "في", "فيه", "يوجد", "كم", "قديش", "بكم", "شو", "ايش", "ما", "هو", "هي",
    "من", "الي", "على", "مع", "عن", "يا", "انا", "نا", "لي", "لنا", "او", "و", "ان", "اذا", "طيب",
    "تمام", "اوكي", "شكرا", "مرحبا", "هلا", "اهلا", "السلام", "عليكم", "صباح", "مساء", "الخير",
    "بكره", "بكرا", "اليوم", "العصر", "الصبح", "المغرب", "الظهر", "مساءا", "صباحا", "الساعه",
    "ساعه", "يوم", "نفر", "شخص", "اشخاص", "حبه", "حبات", "قطعه", "قطع", "واحد", "وحده", "اثنين",
    "ثلاث", "ثلاثه", "اربع", "اربعه", "خمس", "خمسه", "عشر", "عشره", "لل", "كل", "كلها", "هاي",
    "هاد", "هذا", "هذه", "ذلك", "هيك", "كمان", "بس", "بدون",
}
# Words that are intentionally kept even though they look like stop words.
_KEEP = {"بدون"}
_STOP -= _KEEP

_OVERVIEW_RE = re.compile(
    r"(منيو|قائمه|قايمه|الاصناف|اصناف|شو عندكم|ايش عندكم|شو في|ايش في|شو بتبيعو|وش عندكم|عندكم ايه)"
)
_PREFIXES = ("بال", "لل", "وال", "فال", "كال", "ال")
_SINGLE_PREFIXES = ("ب", "ل", "و", "ف")


def _hours_ar(h: float) -> str:
    n = int(h) if float(h).is_integer() else h
    if n == 1:
        return "ساعة"
    if n == 2:
        return "ساعتين"
    if isinstance(n, int) and 3 <= n <= 10:
        return f"{n} ساعات"
    return f"{n} ساعة"


def _stem(tok: str) -> str:
    for p in _PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 3:
            return tok[len(p) :]
    if tok[:1] in _SINGLE_PREFIXES and len(tok) >= 5:
        return tok[1:]
    return tok


_PUNCT = re.compile(r"[؟،؛!?.,:;()\[\]{}\"'«»\-–—_/\\]")


def tokenize(text: str, *, drop_stop: bool = False) -> list[str]:
    out: list[str] = []
    for raw in _PUNCT.sub(" ", normalize_arabic(text)).split():
        tok = _stem(raw)
        if len(tok) < 2 and not tok.isdigit():
            continue
        if drop_stop and (raw in _STOP or tok in _STOP):
            continue
        out.append(tok)
    return out


@dataclass
class Doc:
    doc_id: str
    kind: str  # "item" | "faq" | "zone"
    title: str
    text: str  # what is shown to the LLM
    tokens: list[str]
    phrases: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    doc: Doc
    score: float


@dataclass
class Retrieval:
    items: list[Hit]
    faqs: list[Hit]
    zones: list[Hit]
    overview: bool = False
    query_tokens: list[str] = field(default_factory=list)

    @property
    def confident(self) -> bool:
        return bool(self.items) or bool(self.faqs) or bool(self.zones) or self.overview


class MenuRAG:
    K1 = 1.4
    B = 0.7

    def __init__(self, docs: list[Doc], synonyms: dict[str, list[str]] | None = None) -> None:
        self.docs = docs
        self.synonyms = {
            normalize_arabic(k): [t for e in v for t in tokenize(e)] for k, v in (synonyms or {}).items()
        }
        self._df: Counter[str] = Counter()
        for d in docs:
            self._df.update(set(d.tokens))
        self._n = len(docs)
        self._avgdl = (sum(len(d.tokens) for d in docs) / self._n) if self._n else 1.0
        self._vocab = sorted(self._df)
        self._tf = [Counter(d.tokens) for d in docs]
        self._overview_items = [d for d in docs if d.kind == "item"]

    # ---------- construction ----------

    @classmethod
    def from_catalog(
        cls,
        items: Sequence[Any],
        zones: Sequence[Any],
        knowledge_path: Path | None = None,
    ) -> MenuRAG:
        knowledge: dict[str, Any] = {}
        if knowledge_path and knowledge_path.exists():
            knowledge = json.loads(knowledge_path.read_text(encoding="utf-8"))
        per_item: dict[str, Any] = knowledge.get("items", {})

        docs: list[Doc] = []
        for it in items:
            k = per_item.get(it.item_id, {})
            allergens = [ALLERGEN_AR.get(a, a) for a in it.contains_allergens]
            cat_ar = CATEGORY_AR.get(it.category, it.category)
            unit_noun = UNIT_NOUN_AR.get(it.unit, it.unit)
            serves = k.get("serves")
            parts = [
                f"{it.name_ar} ({it.name_en})",
                f"السعر {it.price_jod:.2f} د.أ {UNIT_AR.get(it.unit, it.unit)} (يُباع بال{unit_noun})",
                f"الفئة: {cat_ar}",
            ]
            if k.get("description_ar"):
                parts.append(k["description_ar"])
            if serves:
                parts.append(f"تكفي حوالي {serves} شخص")
            parts.append("تحضير حوالي " + _hours_ar(it.prep_hours))
            if it.is_custom_cake:
                parts.append("يمكن الكتابة عليها")
            parts.append("حساسية معلنة: " + ("، ".join(allergens) if allergens else "لا يوجد"))
            tags = k.get("tags", [])
            toks: list[str] = []
            toks += tokenize(it.name_ar) * 3
            toks += tokenize(it.name_en) * 2
            toks += tokenize(" ".join(it.aliases)) * 2
            toks += tokenize(cat_ar) + tokenize(" ".join(tags)) + tokenize(k.get("description_ar", ""))
            toks += tokenize(" ".join(allergens)) + tokenize(unit_noun)
            phrases = [p for s in (it.name_ar, it.name_en, *it.aliases) if (p := normalize_arabic(s))]
            docs.append(
                Doc(
                    doc_id=it.item_id,
                    kind="item",
                    title=it.name_ar,
                    text=" — ".join(parts),
                    tokens=toks,
                    phrases=phrases,
                    meta={
                        "category": it.category,
                        "unit": it.unit,
                        "price_jod": it.price_jod,
                        "name_ar": it.name_ar,
                        "name_en": it.name_en,
                    },
                )
            )

        for faq in knowledge.get("faqs", []):
            toks = tokenize(faq["q"]) + tokenize(faq["a"]) + tokenize(" ".join(faq.get("keywords", []))) * 3
            docs.append(
                Doc(
                    doc_id=f"faq:{faq['id']}",
                    kind="faq",
                    title=faq["q"],
                    text=f"{faq['q']} {faq['a']}",
                    tokens=toks,
                    phrases=[normalize_arabic(k) for k in faq.get("keywords", []) if len(k) > 3],
                )
            )

        for z in zones:
            fee = "مجاني" if z.fee_jod == 0 else f"رسوم التوصيل {z.fee_jod:.2f} د.أ"
            avail = "" if z.available else " (غير متاحة حاليًا)"
            mins = f"، حوالي {z.estimated_minutes} دقيقة" if z.estimated_minutes else ""
            docs.append(
                Doc(
                    doc_id=f"zone:{z.zone_id}",
                    kind="zone",
                    title=z.name_ar,
                    text=f"{z.name_ar}: {fee}{mins}{avail}",
                    tokens=tokenize(" ".join([z.name_ar, z.name_en, *z.aliases])) * 3
                    + tokenize("توصيل رسوم منطقه"),
                    phrases=[normalize_arabic(a) for a in (z.name_ar, *z.aliases) if len(a) > 2],
                )
            )
        return cls(docs, knowledge.get("synonyms"))

    # ---------- retrieval ----------

    def _fix_token(self, tok: str) -> str:
        if tok in self._df or len(tok) < 3:
            return tok
        match = process.extractOne(tok, self._vocab, scorer=fuzz.ratio, score_cutoff=80)
        return match[0] if match else tok

    def _query_tokens(self, query: str) -> list[str]:
        norm = normalize_arabic(query)
        toks = [self._fix_token(t) for t in tokenize(query, drop_stop=True)]
        for key, extra in self.synonyms.items():
            if key and key in norm:
                toks.extend(extra)
        return toks

    def _bm25(self, qtoks: list[str], idx: int) -> float:
        doc = self.docs[idx]
        dl = len(doc.tokens) or 1
        tf = self._tf[idx]
        score = 0.0
        for t in set(qtoks):
            f = tf.get(t, 0)
            if not f:
                continue
            idf = math.log(1 + (self._n - self._df[t] + 0.5) / (self._df[t] + 0.5))
            score += idf * f * (self.K1 + 1) / (f + self.K1 * (1 - self.B + self.B * dl / self._avgdl))
        return score

    @staticmethod
    def _phrase_bonus(norm_query: str, doc: Doc) -> float:
        padded = f" {norm_query} "
        bonus = 0.0
        for p in doc.phrases:
            if p and f" {p} " in padded:
                bonus = max(bonus, 4.0 + 0.4 * len(p.split()))
        return bonus

    def retrieve(self, query: str, *, max_items: int = 4) -> Retrieval:
        norm = normalize_arabic(query)
        qtoks = self._query_tokens(query)
        if _OVERVIEW_RE.search(norm) and not qtoks_hit_item(self, qtoks):
            return Retrieval([], [], [], overview=True, query_tokens=qtoks)
        if not qtoks:
            return Retrieval([], [], [], query_tokens=qtoks)

        scored: list[Hit] = []
        for i, d in enumerate(self.docs):
            s = self._bm25(qtoks, i) + self._phrase_bonus(norm, d)
            if s > 0:
                scored.append(Hit(d, s))
        scored.sort(key=lambda h: h.score, reverse=True)

        def pick(kind: str, limit: int, min_abs: float, rel: float) -> list[Hit]:
            hits = [h for h in scored if h.doc.kind == kind]
            if not hits or hits[0].score < min_abs:
                return []
            top = hits[0].score
            return [h for h in hits[:limit] if h.score >= rel * top]

        items = pick("item", max_items, 2.2, 0.6)
        faqs = pick("faq", 2, 3.0, 0.6)
        if items and faqs:
            # A confident item match should not drag in loosely related policy answers.
            floor = 0.5 * items[0].score
            faqs = [h for h in faqs if h.score >= floor]
        return Retrieval(items=items, faqs=faqs, zones=pick("zone", 2, 3.0, 0.6), query_tokens=qtoks)

    # ---------- structured knowledge for the verified-facts responder ----------

    def doc(self, doc_id: str) -> Doc | None:
        return next((d for d in self.docs if d.doc_id == doc_id), None)

    def knowledge_for(self, result: Retrieval, item_ids: Sequence[str]) -> dict[str, Any]:
        """Facts the responder may rely on: item notes, FAQ answers and a not-on-menu flag."""
        notes = []
        for iid in dict.fromkeys(item_ids):
            d = self.doc(iid)
            if d is not None:
                notes.append({"item_id": iid, "details": d.text})
        faqs = [{"question": h.doc.title, "answer": h.doc.text.split("؟", 1)[-1].strip()} for h in result.faqs]
        out: dict[str, Any] = {}
        if notes:
            out["item_notes"] = notes
        if faqs:
            out["policy_answers"] = faqs
        no_hit = not result.items and not result.faqs and not result.zones and not result.overview
        if no_hit and result.query_tokens and not item_ids:
            out["not_on_menu"] = True
            out["menu_categories"] = list(CATEGORY_AR.values())
        return out

    # ---------- formatting ----------

    def overview_text(self) -> str:
        by_cat: dict[str, list[Doc]] = {}
        for d in self._overview_items:
            by_cat.setdefault(d.meta["category"], []).append(d)
        lines: list[str] = []
        for cat, docs in by_cat.items():
            lines.append(f"{CATEGORY_AR.get(cat, cat)}:")
            for d in docs:
                unit = UNIT_AR.get(d.meta["unit"], d.meta["unit"])
                lines.append(f"- {d.meta['name_ar']} — {d.meta['price_jod']:.2f} د.أ {unit}")
        return "\n".join(lines)

    def context_for(self, query: str) -> str:
        """Prompt block with the most relevant menu knowledge for this customer message."""
        r = self.retrieve(query)
        if r.overview:
            return "Full menu (authoritative list; categories, items, list prices):\n" + self.overview_text()
        if not r.confident:
            if not r.query_tokens:
                return ""
            cats = "، ".join(CATEGORY_AR.values())
            return (
                "Menu knowledge: NO matching item was found for this message. If the customer asked for a "
                "product, tell them plainly it is not on the menu and suggest the closest categories "
                f"({cats}). Do not invent items."
            )
        lines = ["Menu knowledge retrieved for this message (authoritative; list prices only, totals come from quote_order):"]
        for h in r.items:
            lines.append(f"- [{h.doc.doc_id}] {h.doc.text}")
        for h in r.zones:
            lines.append(f"- توصيل: {h.doc.text}")
        for h in r.faqs:
            lines.append(f"- {h.doc.text}")
        return "\n".join(lines)


def qtoks_hit_item(rag: MenuRAG, qtoks: list[str]) -> bool:
    """True when the query names something specific (so it is not just 'show me the menu')."""
    item_vocab = {t for d in rag.docs if d.kind == "item" for t in d.tokens}
    generic = set(tokenize("منيو قائمه اصناف عندكم شو عندكم ايش"))
    return any(t in item_vocab and t not in generic for t in qtoks)
