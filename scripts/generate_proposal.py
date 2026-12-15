#!/usr/bin/env python3
"""Executive-grade 8-page A4 Landscape Arabic Technical Proposal generator for WASLA.

Uses fpdf2 + uharfbuzz (HarfBuzz OpenType Arabic shaping) with local IBM Plex Sans Arabic
TrueType fonts (weights 400, 500, 600, 700, merged Arabic+Latin) and uniform crisp inline
Lucide-style SVG vector icons.

Usage:
    PYTHONPATH=/tmp/pdfengine .venv/bin/python scripts/generate_proposal.py
"""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Literal

from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = ROOT / "WASLA_Technical_Proposal.pdf"
LOGO_PATH = ROOT / "docs" / "assets" / "wasla-icon.png"
FONT_SRC_DIR = ROOT / "web" / "node_modules" / "@fontsource" / "ibm-plex-sans-arabic" / "files"
FONT_CACHE_DIR = Path("/tmp/ibm_fonts")

# Page geometry: A4 Landscape (297 × 210 mm)
PW, PH = 297.0, 210.0
ML, MR = 15.0, 15.0
CW = PW - ML - MR  # 267 mm content width

# WASLA Brand Design Tokens
OBSIDIAN = "#0A0E13"
OBSIDIAN_2 = "#121923"
OBSIDIAN_3 = "#192331"
CANVAS = "#F8F9FB"
SURFACE = "#FFFFFF"
BORDER = "#E1E8EF"
BORDER_STRONG = "#CBD5E1"

GOLD = "#E8A239"
GOLD_DARK = "#9A640E"
GOLD_BG = "#FCF4E2"
GOLD_BD = "#EED091"

NAVY = "#1E395F"
NAVY_BG = "#EAF0F8"
NAVY_BD = "#A7BDD9"

EMERALD = "#14946F"
EMERALD_DARK = "#0D6A4E"
EMERALD_BG = "#E6F6F0"
EMERALD_BD = "#8FD4BE"

PURPLE = "#5B4A9E"
PURPLE_BG = "#EFECF9"
PURPLE_BD = "#C2B6E8"

TEAL = "#0D6D89"
TEAL_BG = "#E7F5F8"
TEAL_BD = "#8EC6D6"

ROSE = "#C2414B"
ROSE_BG = "#FDF2F2"
ROSE_BD = "#EAB3B7"

SLATE = "#334155"
SLATE_BG = "#F1F5F9"
INK = "#0F172A"
TEXT_SEC = "#475569"
MUTED = "#64748B"
ON_DARK = "#F8FAFC"
ON_DARK_MUTED = "#94A3B8"
ON_DARK_BODY = "#CBD5E1"


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def clean_ar(text: str) -> str:
    """Normalize Persian variants to pure Arabic and sanitize stray formatting."""
    return (
        text.replace("\u06a9", "\u0643")  # ک -> ك
        .replace("\u06cc", "\u064a")  # ی -> ي
        .replace("نابسية", "نابلسية")
        .replace("مشقر", "مشفّر")
        .replace("تلقائياً", "تلقائيا")
        .replace("دائماً", "دائما")
        .replace("تماماً", "تماما")
        .replace("مباشرةً", "مباشرة")
        .replace("فعلياً", "فعليا")
        .replace("آلياً", "آليا")
        .replace("صريحاً", "صريحا")
        .replace("رقمياً", "رقميا")
        .replace("يومياً", "يوميا")
        .replace("حرفياً", "حرفيا")
        .replace("بسيطاً", "بسيطا")
        .replace("سريعاً", "سريعا")
        .replace("يدوياً", "يدويا")
        .replace("فوراً", "فورا")
        .replace("كتابياً", "كتابيا")
        .replace("صوتياً", "صوتيا")
        .replace("برمجياً", "برمجيا")
        .replace("حتمياً", "حتميا")
        .replace("سحابياً", "سحابيا")
        .replace("محلياً", "محليا")
        .replace("داخلياً", "داخليا")
        .replace("عشرياً", "عشريا")
        .replace("أولياً", "أوليا")
        .replace("حقيقياً", "حقيقيا")
        .replace("خالياً", "خاليا")
        .replace("خاماً", "خاما")
        .replace("مكوّناً", "مكوّنا")
        .replace("صنفاً", "صنفا")
        .replace("رداً", "ردا")
        .replace("حدثاً", "حدثا")
        .replace("أولاً", "أولا")
        .replace("ثانياً", "ثانيا")
        .replace("تلقائياً", "تلقائيا")
        .replace("خصيصاً", "خصيصا")
        .replace("مروراً", "مرورا")
        .replace("مؤقتاً", "مؤقتا")
        .replace("مباشراً", "مباشرا")
    )


def ltr(text: str) -> str:
    """Wrap English / numeric / technical spans with Unicode LTR isolate marks."""
    return f"\u2066{text}\u2069"


# ---------------------------------------------------------------------------
# Crisp Lucide-style Stroke SVG Vector Icons (Zero Unicode Emojis!)
# ---------------------------------------------------------------------------
SVG_PATHS: dict[str, str] = {
    "mic": (
        '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3z"/>'
        '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
        '<line x1="12" y1="19" x2="12" y2="22"/>'
        '<line x1="8" y1="22" x2="16" y2="22"/>'
    ),
    "message": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    ),
    "phone": (
        '<rect x="5" y="2" width="14" height="20" rx="2" ry="2"/>'
        '<line x1="12" y1="18" x2="12.01" y2="18"/>'
    ),
    "cpu": (
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>'
        '<line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/>'
        '<line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>'
    ),
    "calculator": (
        '<rect x="4" y="2" width="16" height="20" rx="2"/>'
        '<line x1="8" y1="6" x2="16" y2="6"/>'
        '<line x1="8" y1="10" x2="8.01" y2="10"/><line x1="12" y1="10" x2="12.01" y2="10"/><line x1="16" y1="10" x2="16.01" y2="10"/>'
        '<line x1="8" y1="14" x2="8.01" y2="14"/><line x1="12" y1="14" x2="12.01" y2="14"/><line x1="16" y1="14" x2="16.01" y2="14"/>'
        '<line x1="8" y1="18" x2="8.01" y2="18"/><line x1="12" y1="18" x2="16" y2="18"/>'
    ),
    "building": (
        '<path d="M6 22V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v18Z"/>'
        '<path d="M6 12H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/>'
        '<path d="M18 9h2a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-2"/>'
        '<path d="M10 6h4"/><path d="M10 10h4"/><path d="M10 14h4"/><path d="M10 18h4"/>'
    ),
    "shield": (
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "lock": (
        '<rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>'
        '<path d="M7 11V7a5 5 0 0 1 10 0v4"/>'
    ),
    "layers": (
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
        '<polyline points="2 17 12 22 22 17"/>'
        '<polyline points="2 12 12 17 22 12"/>'
    ),
    "branch": (
        '<line x1="6" y1="3" x2="6" y2="15"/>'
        '<circle cx="18" cy="6" r="3"/>'
        '<circle cx="6" cy="18" r="3"/>'
        '<path d="M18 9a9 9 0 0 1-9 9"/>'
    ),
    "sparkles": (
        '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>'
    ),
    "clipboard": (
        '<rect x="8" y="2" width="8" height="4" rx="1" ry="1"/>'
        '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
        '<path d="m9 14 2 2 4-4"/>'
    ),
    "flame": (
        '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>'
    ),
    "pin": (
        '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/>'
        '<circle cx="12" cy="10" r="3"/>'
    ),
    "file": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<path d="m9 15 2 2 4-4"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'
    ),
    "cloud": (
        '<path d="M17.5 19H9a7 7 0 1 1 6.71-9h1.79a4.5 4.5 0 1 1 0 9Z"/>'
    ),
    "box": (
        '<path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/>'
        '<polyline points="3.27 6.96 12 12.01 20.73 6.96"/>'
        '<line x1="12" y1="22.08" x2="12" y2="12"/>'
    ),
    "check": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "x": (
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="15" y1="9" x2="9" y2="15"/>'
        '<line x1="9" y1="9" x2="15" y2="15"/>'
    ),
    "sliders": (
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>'
    ),
    "layout": (
        '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/>'
        '<line x1="3" y1="9" x2="21" y2="9"/>'
        '<line x1="9" y1="21" x2="9" y2="9"/>'
    ),
    "server": (
        '<rect x="2" y="2" width="20" height="8" rx="2" ry="2"/>'
        '<rect x="2" y="14" width="20" height="8" rx="2" ry="2"/>'
        '<line x1="6" y1="6" x2="6.01" y2="6"/><line x1="6" y1="18" x2="6.01" y2="18"/>'
    ),
    "activity": (
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
    ),
    "refresh": (
        '<path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/>'
        '<polyline points="21 3 21 8 16 8"/>'
    ),
    "waves": (
        '<path d="M2 12h2"/><path d="M6 8v8"/><path d="M10 4v16"/><path d="M14 7v10"/><path d="M18 9v6"/><path d="M22 12h0"/>'
    ),
    "route": (
        '<circle cx="6" cy="19" r="3"/><circle cx="18" cy="5" r="3"/>'
        '<path d="M12 19h4.5a3.5 3.5 0 0 0 0-7h-8a3.5 3.5 0 0 1 0-7H12"/>'
    ),
    "package": (
        '<path d="m7.5 4.27 9 5.15"/>'
        '<path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/>'
        '<path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>'
    ),
}


def ensure_merged_fonts() -> dict[str, Path]:
    """Convert local @fontsource/ibm-plex-sans-arabic woff2 files into merged AR+Latin TTFs."""
    FONT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for w in ("400", "500", "600", "700"):
        out_p = FONT_CACHE_DIR / f"IBMPlexSansArabic-{w}.ttf"
        if not out_p.exists():
            from fontTools.merge import Merger
            from fontTools.ttLib import TTFont

            ar_ttf = FONT_CACHE_DIR / f"IBMPlexSansArabic-ar-{w}.ttf"
            la_ttf = FONT_CACHE_DIR / f"IBMPlexSansArabic-la-{w}.ttf"
            f_ar = TTFont(str(FONT_SRC_DIR / f"ibm-plex-sans-arabic-arabic-{w}-normal.woff2"))
            f_ar.flavor = None
            f_ar.save(str(ar_ttf))
            f_la = TTFont(str(FONT_SRC_DIR / f"ibm-plex-sans-arabic-latin-{w}-normal.woff2"))
            f_la.flavor = None
            f_la.save(str(la_ttf))
            Merger().merge([str(ar_ttf), str(la_ttf)]).save(str(out_p))
        paths[w] = out_p
    return paths


class WaslaPDF(FPDF):
    """FPDF2 deck helper with crisp vector primitives, HarfBuzz RTL, and Lucide SVG icons."""

    def __init__(self, fonts: dict[str, Path]) -> None:
        super().__init__(orientation="L", unit="mm", format="A4")
        self.set_margins(0, 0, 0)
        self.set_auto_page_break(False)
        self.add_font("IBM", "", str(fonts["400"]))
        self.add_font("IBM", "B", str(fonts["700"]))
        self.add_font("IBMM", "", str(fonts["500"]))
        self.add_font("IBMS", "", str(fonts["600"]))
        self.set_title("WASLA — العرض التقني والمعماري الشامل")
        self.set_author("WASLA")
        self.set_subject("Multi-Tenant Voice-to-Order Bakery AI Agent — Technical Proposal")

    def set_rtl(self) -> None:
        self.set_text_shaping(use_shaping_engine=True, direction="rtl", script="arab", language="ara")

    def set_ltr(self) -> None:
        self.set_text_shaping(use_shaping_engine=True, direction="ltr", script="latn", language="eng")

    def rect_fill(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str | None = SURFACE,
        stroke: str | None = None,
        lw: float = 0.25,
        r: float = 0.0,
    ) -> None:
        if fill:
            self.set_fill_color(*hex_rgb(fill))
        if stroke:
            self.set_draw_color(*hex_rgb(stroke))
            self.set_line_width(lw)
        style = ("D" if stroke else "") + ("F" if fill else "")
        if not style:
            return
        if r > 0:
            self.rect(x, y, w, h, style=style, round_corners=True, corner_radius=r)
        else:
            self.rect(x, y, w, h, style=style)

    def card_shadow(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        r: float = 3.0,
        fill: str = SURFACE,
        stroke: str = BORDER,
        lw: float = 0.25,
        top_bar: str | None = None,
        top_bar_h: float = 1.4,
    ) -> None:
        # Subtle crisp shadow offset
        with self.local_context(fill_opacity=0.045):
            self.rect_fill(x + 0.4, y + 0.9, w, h, fill="#0F172A", stroke=None, r=r)
        self.rect_fill(x, y, w, h, fill=fill, stroke=stroke, lw=lw, r=r)
        if top_bar:
            self.rect_fill(x + r * 0.4, y, w - r * 0.8, top_bar_h, fill=top_bar, stroke=None, r=top_bar_h / 2)

    def icon(
        self,
        name: str,
        x: float,
        y: float,
        size: float,
        color: str = GOLD,
        sw: float = 1.9,
    ) -> None:
        inner = SVG_PATHS[name]
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round">{inner}</svg>'
        ).encode()
        self.image(io.BytesIO(svg), x=x, y=y, w=size, h=size)

    def icon_badge(
        self,
        name: str,
        cx: float,
        cy: float,
        box: float,
        bg: str,
        fg: str,
        border: str | None = None,
        r: float = 2.4,
    ) -> None:
        self.rect_fill(cx - box / 2, cy - box / 2, box, box, fill=bg, stroke=border, lw=0.25, r=r)
        pad = box * 0.23
        self.icon(name, cx - box / 2 + pad, cy - box / 2 + pad, box - pad * 2, color=fg, sw=1.9)

    def line_dashed(
        self, x1: float, y1: float, x2: float, y2: float, color: str = BORDER_STRONG, lw: float = 0.35, dash: float = 1.6
    ) -> None:
        self.set_draw_color(*hex_rgb(color))
        self.set_line_width(lw)
        self.set_dash_pattern(dash=dash, gap=dash * 0.8)
        self.line(x1, y1, x2, y2)
        self.set_dash_pattern()

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = GOLD,
        lw: float = 0.55,
        head: float = 2.2,
        dashed: bool = False,
    ) -> None:
        self.set_draw_color(*hex_rgb(color))
        self.set_fill_color(*hex_rgb(color))
        self.set_line_width(lw)
        if dashed:
            self.set_dash_pattern(dash=1.4, gap=1.1)
        self.line(x1, y1, x2, y2)
        if dashed:
            self.set_dash_pattern()
        ang = math.atan2(y2 - y1, x2 - x1)
        p1 = (x2, y2)
        p2 = (x2 - head * math.cos(ang - 0.50), y2 - head * math.sin(ang - 0.50))
        p3 = (x2 - head * math.cos(ang + 0.50), y2 - head * math.sin(ang + 0.50))
        self.polygon([p1, p2, p3], style="F")

    def txt_ar(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        size: float = 10,
        weight: Literal["400", "500", "600", "700"] = "400",
        color: str = TEXT_SEC,
        align: Literal["R", "C", "L"] = "R",
        line_h: float | None = None,
        multi: bool = False,
    ) -> None:
        self.set_rtl()
        fam, st = ("IBM", "B") if weight == "700" else (
            ("IBMS", "") if weight == "600" else (("IBMM", "") if weight == "500" else ("IBM", ""))
        )
        self.set_font(fam, st, size)
        self.set_text_color(*hex_rgb(color))
        self.set_xy(x, y)
        t = clean_ar(text)
        if multi:
            lh = line_h if line_h is not None else size * 0.56
            self.multi_cell(w, lh, t, align=align)
        else:
            self.cell(w, h, t, align=align)

    def txt_en(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        size: float = 9,
        weight: Literal["400", "500", "600", "700"] = "400",
        color: str = TEXT_SEC,
        align: Literal["L", "C", "R"] = "L",
        line_h: float | None = None,
        multi: bool = False,
    ) -> None:
        self.set_ltr()
        fam, st = ("IBM", "B") if weight == "700" else (
            ("IBMS", "") if weight == "600" else (("IBMM", "") if weight == "500" else ("IBM", ""))
        )
        self.set_font(fam, st, size)
        self.set_text_color(*hex_rgb(color))
        self.set_xy(x, y)
        if multi:
            lh = line_h if line_h is not None else size * 0.52
            self.multi_cell(w, lh, text, align=align)
        else:
            self.cell(w, h, text, align=align)

    def pill_ar(
        self,
        cx: float,
        y: float,
        h: float,
        text: str,
        *,
        bg: str,
        fg: str,
        border: str | None = None,
        size: float = 7.4,
        weight: Literal["400", "500", "600", "700"] = "600",
        pad_x: float = 3.5,
        fixed_w: float | None = None,
    ) -> float:
        self.set_rtl()
        fam, st = ("IBM", "B") if weight == "700" else (("IBMS", "") if weight == "600" else ("IBM", ""))
        self.set_font(fam, st, size)
        t = clean_ar(text)
        pw = fixed_w if fixed_w is not None else (self.get_string_width(t) + pad_x * 2)
        self.rect_fill(cx - pw / 2, y, pw, h, fill=bg, stroke=border, lw=0.25, r=h / 2)
        self.txt_ar(cx - pw / 2, y, pw, h, t, size=size, weight=weight, color=fg, align="C")
        return pw

    def pill_en(
        self,
        x: float,
        y: float,
        h: float,
        text: str,
        *,
        bg: str,
        fg: str,
        border: str | None = None,
        size: float = 6.8,
        weight: Literal["400", "500", "600", "700"] = "600",
        pad_x: float = 3.2,
        align_right: bool = False,
    ) -> float:
        self.set_ltr()
        fam, st = ("IBM", "B") if weight == "700" else (("IBMS", "") if weight == "600" else ("IBM", ""))
        self.set_font(fam, st, size)
        pw = self.get_string_width(text) + pad_x * 2
        px = (x - pw) if align_right else x
        self.rect_fill(px, y, pw, h, fill=bg, stroke=border, lw=0.25, r=h / 2)
        self.txt_en(px, y, pw, h, text, size=size, weight=weight, color=fg, align="C")
        return pw

    def chrome(self, page_num: int, total: int, kicker: str, title: str, subtitle: str) -> None:
        self.add_page()
        self.rect_fill(0, 0, PW, PH, fill=CANVAS)

        # Crisp top edge accent
        self.rect_fill(0, 0, PW, 1.4, fill=NAVY)
        self.rect_fill(PW - 72, 0, 72, 1.4, fill=GOLD)

        # Left compact brand mark
        if LOGO_PATH.exists():
            self.image(str(LOGO_PATH), x=ML, y=8.5, w=11.5, h=11.5)
        self.txt_en(ML + 14, 9.2, 32, 5.5, "WASLA", size=11, weight="700", color=INK, align="L")
        self.txt_ar(ML + 14, 15.0, 42, 4.5, "العرض التقني والمعماري", size=7.2, weight="500", color=MUTED, align="L")

        # Right kicker pill + H1 title + 1-line subtitle
        self.pill_en(PW - MR, 7.6, 5.6, kicker, bg=GOLD_BG, fg=GOLD_DARK, border=GOLD_BD, size=6.5, weight="700", align_right=True)
        self.txt_ar(ML + 55, 13.8, CW - 55, 9.2, title, size=18.5, weight="700", color=NAVY, align="R")
        self.txt_ar(ML + 45, 22.8, CW - 45, 5.5, subtitle, size=9.2, weight="400", color=TEXT_SEC, align="R")

        # Header divider
        self.set_draw_color(*hex_rgb(BORDER))
        self.set_line_width(0.3)
        self.line(ML, 30.2, PW - MR, 30.2)

        # Footer divider + exact spec footer
        self.set_draw_color(*hex_rgb(BORDER))
        self.set_line_width(0.25)
        self.line(ML, PH - 12.2, PW - MR, PH - 12.2)
        self.txt_ar(PW - MR - 130, PH - 10.6, 130, 6.5, "WASLA — منصة التشغيل الذكي للمطاعم والمخابز", size=7.6, weight="500", color=MUTED, align="R")
        self.txt_ar(ML, PH - 10.6, 50, 6.5, f"صفحة {page_num} من {total}", size=7.8, weight="600", color=NAVY, align="L")


# ---------------------------------------------------------------------------
# PAGE 1 — Executive Cover (Clean Luxury Obsidian, NO metric cards / PR tags)
# ---------------------------------------------------------------------------
def build_page_1(pdf: WaslaPDF, total: int) -> None:
    pdf.add_page()
    pdf.rect_fill(0, 0, PW, PH, fill=OBSIDIAN)

    # Subtle layered geometric glows (vector ellipses with low alpha)
    with pdf.local_context(fill_opacity=0.22):
        pdf.set_fill_color(*hex_rgb("#1E395F"))
        pdf.ellipse(PW - 145, -60, 210, 210, style="F")
    with pdf.local_context(fill_opacity=0.07):
        pdf.set_fill_color(*hex_rgb(GOLD))
        pdf.ellipse(-55, PH - 110, 175, 175, style="F")

    # Minimal architectural geometric grid motif (subtle)
    with pdf.local_context(stroke_opacity=0.08):
        pdf.set_draw_color(*hex_rgb(GOLD))
        pdf.set_line_width(0.25)
        for rad in (55, 82, 110):
            pdf.ellipse(PW - 40 - rad, -40 - rad, rad * 2, rad * 2, style="D")

    # Crisp gold right spine bar
    pdf.rect_fill(PW - 4.2, 0, 4.2, PH, fill=GOLD)

    # Left Column (38%): Elevated Brand Showcase Card
    lx, ly, lw, lh = 19.0, 42.0, 96.0, 122.0
    pdf.rect_fill(lx, ly, lw, lh, fill=OBSIDIAN_2, stroke="#3D311E", lw=0.45, r=6.5)
    pdf.rect_fill(lx + 10, ly + 12, 76, 76, fill="#06080B", stroke="#2C261B", lw=0.35, r=9.0)
    if LOGO_PATH.exists():
        pdf.image(str(LOGO_PATH), x=lx + 14.5, y=ly + 16.5, w=67, h=67)
    pdf.txt_en(lx, ly + 94, lw, 9, "W A S L A", size=14.5, weight="700", color=ON_DARK, align="C")
    pdf.txt_en(lx, ly + 104.5, lw, 6, "Voice-to-Order Bakery AI Agent", size=7.8, weight="500", color=GOLD, align="C")

    # Right Column (62%): Executive Identity
    rx_w = 152.0
    rx = PW - 18.0 - rx_w

    # Kicker pill
    pdf.pill_en(
        PW - 18.0, 46.0, 7.6,
        "TECHNICAL PROPOSAL  &  ARCHITECTURE DECK",
        bg="#201A11", fg=GOLD, border=GOLD, size=6.8, weight="700", pad_x=4.5, align_right=True,
    )

    # Display title
    pdf.txt_ar(rx, 61.0, rx_w, 18.0, f"{ltr('WASLA')} — وصلة", size=34, weight="700", color=ON_DARK, align="R")
    # Subtitle
    pdf.txt_ar(rx, 80.5, rx_w, 10.5, "من الرسالة الصوتية إلى الطلبية المعتمدة", size=16.5, weight="600", color=GOLD, align="R")

    # Thin gold accent rule
    pdf.rect_fill(PW - 18.0 - 26.0, 95.0, 26.0, 1.3, fill=GOLD, r=0.65)

    # Executive lead paragraph
    lead = (
        "منصة متعددة المستأجرين قائمة على وكيل ذكاء اصطناعي، مصممة خصيصا لأصحاب المطابخ والمخابز ومحلات الحلويات "
        "لإدارة الطلبات تلقائيا — من لحظة وصول رسالة العميل الصوتية أو النصية، مرورا بالتسعير الدقيق وفحص المخزون "
        "وحجز الفرن، وحتى اعتماد المالك وإصدار الفاتورة العربية."
    )
    pdf.txt_ar(rx, 104.0, rx_w, 42.0, lead, size=11.4, weight="400", color=ON_DARK_BODY, align="R", line_h=7.4, multi=True)

    # 3 Minimalist Horizontal Feature Indicators (NO numbers/metrics/PR badges!)
    feats = [
        ("mic", "فهم طبيعي للصوت واللهجات"),
        ("calculator", "تسعير ومخزون بحسابات دقيقة"),
        ("building", "عزل كامل لكل مطعم"),
    ]
    fw = (rx_w - 8.0) / 3
    fy = 148.0
    for i, (ic, lbl) in enumerate(feats):
        fx = PW - 18.0 - (i + 1) * fw - i * 4.0
        pdf.rect_fill(fx, fy, fw, 15.5, fill="#111722", stroke="#263143", lw=0.3, r=3.0)
        pdf.icon(ic, fx + fw - 8.8, fy + 4.9, 5.6, color=GOLD, sw=1.8)
        pdf.txt_ar(fx + 2.0, fy, fw - 12.2, 15.5, lbl, size=7.2, weight="500", color=ON_DARK, align="R")

    # Clean Cover Footer
    pdf.set_draw_color(*hex_rgb("#1E293B"))
    pdf.set_line_width(0.25)
    pdf.line(19.0, PH - 18.0, PW - 18.0, PH - 18.0)
    pdf.txt_ar(PW - 18.0 - 120, PH - 14.5, 120, 7.0, "العرض التقني والمعماري الشامل", size=8.5, weight="500", color=ON_DARK_MUTED, align="R")
    pdf.txt_ar(19.0, PH - 14.5, 100, 7.0, f"ديسمبر 2026   |   صفحة 1 من {total}", size=8.5, weight="500", color=ON_DARK_MUTED, align="L")


# ---------------------------------------------------------------------------
# PAGE 2 — 01 / PRODUCT VISION (NO bottom golden rule banner!)
# ---------------------------------------------------------------------------
def build_page_2(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        2, total,
        "01 / PRODUCT VISION",
        "رؤية المنتج: كيف تغيّر وصلة تشغيل مطعمك؟",
        "أنت صاحب مطعم تركز على الجودة والمطبخ، ووكيل ذكاء اصطناعي يتولى كل التعامل مع العملاء والطلبات بوضوح وأمان.",
    )

    # Zone A — Side-by-Side Comparison (2 equal columns, generous height)
    gap = 6.0
    cw2 = (CW - gap) / 2
    zy = 38.0
    zh = 74.0

    # Right card: With WASLA
    rx = PW - MR - cw2
    pdf.card_shadow(rx, zy, cw2, zh, r=3.5, fill=SURFACE, stroke=EMERALD_BD, lw=0.35, top_bar=EMERALD, top_bar_h=1.6)
    pdf.icon_badge("check", rx + cw2 - 11.0, zy + 11.0, 9.0, EMERALD_BG, EMERALD, EMERALD_BD, r=2.4)
    pdf.txt_ar(rx + 6, zy + 6.5, cw2 - 23.0, 9.0, f"مع {ltr('WASLA')} — التشغيل الذكي بدون تعقيد", size=11.5, weight="700", color=EMERALD_DARK, align="R")

    with_bullets = [
        "يستقبل طلبات العملاء بالصوت أو النص بأي لهجة (أردنية، مصرية، أو إنجليزية) على مدار الساعة.",
        "يفهم الطلب ويصحح أخطاء التفريغ الصوتي تلقائيا ويؤكده مع العميل قبل تسجيله.",
        "يحسب الأسعار ورسوم التوصيل ويتحقق من توفر الخامات وسعة الفرن بدقة رياضية ثابتة.",
        "يرسل للمالك بطاقة قرار منظمة بضغطة واحدة (موافقة، تعديل، أو رفض).",
        f"ينفذ حجز الفرن، خصم الخامات، إصدار فاتورة {ltr('PDF')} عربية، وإبلاغ العميل فور اعتماد المالك.",
    ]
    by = zy + 20.5
    for b in with_bullets:
        pdf.icon("check", rx + cw2 - 9.8, by + 0.6, 4.3, color=EMERALD, sw=2.1)
        pdf.txt_ar(rx + 5.5, by, cw2 - 17.5, 9.0, b, size=8.4, weight="400", color=TEXT_SEC, align="R", line_h=4.6, multi=True)
        by += 10.2

    # Left card: Before WASLA
    lx = ML
    pdf.card_shadow(lx, zy, cw2, zh, r=3.5, fill="#FFFBFB", stroke=ROSE_BD, lw=0.35, top_bar=ROSE, top_bar_h=1.6)
    pdf.icon_badge("x", lx + cw2 - 11.0, zy + 11.0, 9.0, ROSE_BG, ROSE, ROSE_BD, r=2.4)
    pdf.txt_ar(lx + 6, zy + 6.5, cw2 - 23.0, 9.0, f"قبل {ltr('WASLA')} — الفوضى اليومية لصاحب المطعم", size=11.5, weight="700", color=ROSE, align="R")

    before_bullets = [
        "إهدار ساعات يوميا في الرد اليدوي على عشرات الرسائل الصوتية والأسئلة المتكررة.",
        "نسيان تفاصيل جوهرية في الطلب (الكمية، العنوان، موعد التسليم، أو الملاحظات الخاصة).",
        "أخطاء بشرية متكررة في حساب الإجمالي أو رسوم مناطق التوصيل.",
        "قبول طلبات تتجاوز سعة الفرن أو بيع أصناف نفدت خاماتها من المخزون.",
        "تشتت بيانات العملاء وتاريخ الطلبات داخل محادثات متفرقة بلا سجل موثق.",
    ]
    by = zy + 20.5
    for b in before_bullets:
        pdf.icon("x", lx + cw2 - 9.8, by + 0.6, 4.3, color=ROSE, sw=2.1)
        pdf.txt_ar(lx + 5.5, by, cw2 - 17.5, 9.0, b, size=8.4, weight="400", color=TEXT_SEC, align="R", line_h=4.6, multi=True)
        by += 10.2

    # Zone B — 3 Core Product Pillars (Generous whitespace below — NO golden banner!)
    py = 121.0
    ph = 67.0
    pgap = 6.0
    cw3 = (CW - pgap * 2) / 3
    pillars = [
        (
            "mic", PURPLE, PURPLE_BG, PURPLE_BD,
            "وكيل يفهم البشر بمرونة",
            "AI Conversation Layer",
            "يتواصل مع العميل بسلاسة عبر تيليجرام وواتساب ولوحة الويب. يفهم اللهجات العامية، وعند حدوث خطأ في الصوت (مثل «بلوة فستق حلبي») يقترح الصنف الصحيح تلقائيا ويستوعب الردود المركبة مثل «نعم بس خليهم 2 كيلو».",
            "يفهم ويصيغ فقط — بدون قرارات مالية",
        ),
        (
            "calculator", EMERALD, EMERALD_BG, EMERALD_BD,
            "محرك رياضي بدون هلوسة",
            "Deterministic Business Engine",
            "جميع الحسابات تُنفَّذ برمجيا بدقة عشرية كاملة دون تدخل من نماذج الذكاء الاصطناعي: تسعير الكتالوج، خصم الوصفات من 33 مكوّنا خاماً، جدولة سعة الفرن، وتحديد مناطق التوصيل تلقائيا حتى من دبوس الموقع الجغرافي.",
            f"دقة حسابية ثابتة {ltr('100%')}",
        ),
        (
            "building", NAVY, NAVY_BG, NAVY_BD,
            "منصة مستقلة لكل مطعم",
            "Multi-Tenant SaaS Architecture",
            "يحصل كل صاحب مطعم فور تسجيله على مساحة تشغيلية معزولة بالكامل تشمل قائمته الخاصة، مخزونه، مواعيد أفرانه، فواتيره، وعملاءه — مما يضمن استحالة تداخل أو كشف بيانات أي مطعم لمطعم آخر.",
            "جاهز للتشغيل المحلي والسحابي",
        ),
    ]
    for i, (ic, col, bg_t, bd_t, title_p, sub_en, body_t, foot_t) in enumerate(pillars):
        cx = PW - MR - (i + 1) * cw3 - i * pgap
        pdf.card_shadow(cx, py, cw3, ph, r=3.5, fill=SURFACE, stroke=BORDER, lw=0.3, top_bar=col, top_bar_h=1.5)
        pdf.icon_badge(ic, cx + cw3 - 12.0, py + 13.0, 11.0, bg_t, col, bd_t, r=2.8)
        pdf.txt_ar(cx + 5, py + 7.2, cw3 - 25.0, 6.5, title_p, size=11.0, weight="700", color=INK, align="R")
        pdf.txt_en(cx + 5, py + 14.0, cw3 - 25.0, 4.8, sub_en, size=6.9, weight="500", color=MUTED, align="R")
        pdf.txt_ar(cx + 6.5, py + 23.0, cw3 - 13.0, 28.0, body_t, size=8.5, weight="400", color=TEXT_SEC, align="R", line_h=4.9, multi=True)
        pdf.pill_ar(cx + cw3 / 2, py + ph - 12.5, 7.6, foot_t, bg=bg_t, fg=col, border=bd_t, size=7.3, weight="600", fixed_w=cw3 - 12.0)


# ---------------------------------------------------------------------------
# PAGE 3 — 02 / MULTI-TENANCY (Unified Symmetrical 3-Tier Diagram, ZERO code IDs)
# ---------------------------------------------------------------------------
def build_page_3(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        3, total,
        "02 / MULTI-TENANCY",
        "بنية تعدد المطاعم وعزل البيانات",
        "نفس المنصة تخدم عشرات المطاعم بالتوازي مع بوابة عزل موحّدة تمنع تماما أي تداخل أو كشف للبيانات.",
    )

    # Zone A — Unified Central Architecture Container
    ax, ay, aw, ah = ML, 36.5, CW, 114.0
    pdf.card_shadow(ax, ay, aw, ah, r=4.0, fill=SURFACE, stroke=BORDER, lw=0.35)

    # Subtle dot grid inside diagram container
    with pdf.local_context(fill_opacity=0.32):
        pdf.set_fill_color(*hex_rgb(BORDER_STRONG))
        gx = ax + 6
        while gx < ax + aw - 5:
            gy = ay + 6
            while gy < ay + ah - 5:
                pdf.ellipse(gx, gy, 0.55, 0.55, style="F")
                gy += 6.5
            gx += 6.5

    # Tier 1 — Inbound Channels (3 symmetrical top nodes)
    t1_y = ay + 8.0
    t1_h = 15.0
    t1_w = 56.0
    t1_gap = 12.0
    t1_start_x = ax + (aw - (t1_w * 3 + t1_gap * 2)) / 2
    channels = [
        ("message", "بوت تيليجرام", TEAL, TEAL_BG, TEAL_BD),
        ("phone", "واتساب للأعمال", EMERALD, EMERALD_BG, EMERALD_BD),
        ("layout", "لوحة تحكم المالك", NAVY, NAVY_BG, NAVY_BD),
    ]
    for i, (ic, lbl, col, bg_t, bd_t) in enumerate(channels):
        cx = t1_start_x + (2 - i) * (t1_w + t1_gap)
        pdf.card_shadow(cx, t1_y, t1_w, t1_h, r=2.8, fill=SURFACE, stroke=bd_t, lw=0.35)
        pdf.icon_badge(ic, cx + t1_w - 8.5, t1_y + t1_h / 2, 8.8, bg_t, col, bd_t, r=2.0)
        pdf.txt_ar(cx + 3, t1_y, t1_w - 17.5, t1_h, lbl, size=9.2, weight="600", color=INK, align="R")
        # Descending vertical arrow to Tier 2
        pdf.arrow(cx + t1_w / 2, t1_y + t1_h + 0.5, cx + t1_w / 2, t1_y + t1_h + 9.2, color=MUTED, lw=0.5, head=2.0)

    # Tier 2 — Unified Security & Isolation Barrier (Full-width Dark Navy Bar)
    t2_x, t2_y, t2_w, t2_h = ax + 11.0, ay + 33.2, aw - 22.0, 21.0
    pdf.rect_fill(t2_x, t2_y, t2_w, t2_h, fill=NAVY, stroke=GOLD, lw=0.55, r=3.5)
    pdf.txt_ar(t2_x + 4, t2_y + 2.0, t2_w - 8, 5.8, "بوابة العزل والتوجيه الأمني الموحدة", size=9.0, weight="700", color=GOLD, align="C")

    bar_pills = [
        ("lock", f"تحقق أمني موقّع {ltr('(JWT & Webhooks)')}"),
        ("route", "توجيه تلقائي لهوية المطعم"),
        ("shield", f"عزل ذاكرة التخزين والأقفال {ltr('(Cache & Locks)')}"),
    ]
    bp_w = (t2_w - 22.0) / 3
    for i, (ic, txt) in enumerate(bar_pills):
        bx = t2_x + 7.0 + (2 - i) * (bp_w + 4.0)
        pdf.rect_fill(bx, t2_y + 9.2, bp_w, 8.8, fill="#162B49", stroke="#3B5B87", lw=0.25, r=2.0)
        pdf.icon(ic, bx + bp_w - 7.4, t2_y + 11.2, 4.7, color=GOLD, sw=1.8)
        pdf.txt_ar(bx + 2.0, t2_y + 9.2, bp_w - 11.2, 8.8, txt, size=7.2, weight="500", color=ON_DARK, align="R")

    # Slim note strip directly beneath the barrier
    pdf.rect_fill(t2_x + 14, t2_y + t2_h + 2.2, t2_w - 28, 6.2, fill=NAVY_BG, stroke=NAVY_BD, lw=0.2, r=1.8)
    pdf.txt_ar(
        t2_x + 16, t2_y + t2_h + 2.2, t2_w - 32, 6.2,
        "الطبقة المشتركة مخصصة لتسجيل الدخول وتوجيه الرسائل فقط — ولا تخزّن أي بيانات تشغيلية خاصة بالمطاعم.",
        size=7.0, weight="500", color=NAVY, align="C",
    )

    # Tier 3 — 3 Symmetrical Isolated Restaurant Vaults
    t3_gap = 9.0
    t3_w = (t2_w - t3_gap * 2) / 3
    t3_y = ay + 69.5
    t3_h = 37.5
    vaults = [
        ("مطعم أ — مخبز الكرافت", GOLD, GOLD_BG, GOLD_BD),
        ("مطعم ب — حلويات الشرق", TEAL, TEAL_BG, TEAL_BD),
        ("مطعم ج — مطبخ منزلي", PURPLE, PURPLE_BG, PURPLE_BD),
    ]
    vault_tags = [
        "القائمة والأسعار", "المخزون والوصفات",
        "جدول الأفران", "الطلبات والعملاء",
        "الفواتير العربية", "سجل التدقيق",
    ]
    for i, (vname, col, bg_t, bd_t) in enumerate(vaults):
        vx = t2_x + (2 - i) * (t3_w + t3_gap)
        # Branching arrow down from slim note strip bottom into vault
        pdf.arrow(vx + t3_w / 2, t2_y + t2_h + 8.6, vx + t3_w / 2, t3_y - 0.8, color=col, lw=0.55, head=2.1)

        # Vault card
        pdf.card_shadow(vx, t3_y, t3_w, t3_h, r=3.2, fill=SURFACE, stroke=bd_t, lw=0.4, top_bar=col, top_bar_h=1.5)
        pdf.icon_badge("building", vx + t3_w - 8.5, t3_y + 8.0, 7.6, bg_t, col, bd_t, r=1.8)
        pdf.txt_ar(vx + 4, t3_y + 4.3, t3_w - 17.0, 7.4, vname, size=9.2, weight="700", color=INK, align="R")

        # 2×3 tidy uniform tag pills
        tg_gap_x, tg_gap_y = 2.6, 2.6
        tg_w = (t3_w - 8.0 - tg_gap_x) / 2
        tg_h = 6.2
        for k, tag in enumerate(vault_tags):
            r_idx = k // 2
            c_idx = k % 2
            tx = vx + 4.0 + (1 - c_idx) * (tg_w + tg_gap_x)
            ty = t3_y + 14.5 + r_idx * (tg_h + tg_gap_y)
            pdf.rect_fill(tx, ty, tg_w, tg_h, fill=SLATE_BG, stroke=BORDER, lw=0.2, r=1.6)
            pdf.txt_ar(tx, ty, tg_w, tg_h, tag, size=6.7, weight="500", color=SLATE, align="C")

        # Dashed vertical isolation shield between vaults
        if i < 2:
            wx = vx - t3_gap / 2
            pdf.line_dashed(wx, t3_y + 2.0, wx, t3_y + t3_h - 2.0, color=ROSE, lw=0.35, dash=1.4)
            pdf.rect_fill(wx - 4.0, t3_y + t3_h / 2 - 3.0, 8.0, 6.0, fill=ROSE_BG, stroke=ROSE_BD, lw=0.2, r=1.5)
            pdf.txt_ar(wx - 4.0, t3_y + t3_h / 2 - 3.0, 8.0, 6.0, "عزل", size=5.8, weight="700", color=ROSE, align="C")

    # Zone B — 2 Clean Bottom Deployment Isolation Cards
    by = 158.0
    bh = 31.0
    bw = (CW - 6.0) / 2
    deploy_cards = [
        (
            "database", GOLD, GOLD_BG, GOLD_BD,
            f"التشغيل المحلي والمستقل  |  {ltr('SQLite WAL')}",
            "قاعدة بيانات مستقلة بالكامل لكل مطعم مع وضع القراءة والكتابة المتزامن لضمان سرعة فائقة وخصوصية تامة حتى بدون اتصال دائم بالسحابة.",
        ),
        (
            "cloud", EMERALD, EMERALD_BG, EMERALD_BD,
            f"التشغيل السحابي للإنتاج  |  {ltr('Supabase Postgres + RLS')}",
            f"نطاق بيانات مستقل {ltr('(Schema)')} لكل مطعم مع تفعيل الحماية على مستوى الصفوف {ltr('(Row Level Security)')} وإدارة اتصالات عالية الكفاءة لخدمة عشرات المطاعم بالتوازي.",
        ),
    ]
    for i, (ic, col, bg_t, bd_t, title_c, desc_c) in enumerate(deploy_cards):
        cx = PW - MR - (i + 1) * bw - i * 6.0
        pdf.card_shadow(cx, by, bw, bh, r=3.2, fill=SURFACE, stroke=BORDER, lw=0.3, top_bar=col, top_bar_h=1.3)
        pdf.icon_badge(ic, cx + bw - 10.5, by + 15.5, 10.5, bg_t, col, bd_t, r=2.4)
        pdf.txt_ar(cx + 5.5, by + 5.2, bw - 23.0, 7.2, title_c, size=9.6, weight="700", color=INK, align="R")
        pdf.txt_ar(cx + 5.5, by + 13.8, bw - 23.0, 14.0, desc_c, size=7.8, weight="400", color=TEXT_SEC, align="R", line_h=4.6, multi=True)


# ---------------------------------------------------------------------------
# PAGE 4 — 03 / SYSTEM ARCHITECTURE (Structured 5-Stage RTL Enterprise Blueprint)
# ---------------------------------------------------------------------------
def build_page_4(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        4, total,
        "03 / SYSTEM ARCHITECTURE",
        "المعمارية التقنية للنظام (5 طبقات متكاملة)",
        "تتدفق كل رسالة من اليمين إلى اليسار عبر خمس طبقات مفصولة بدقة — الفهم بالذكاء الاصطناعي والحساب بكود حتمي والتنفيذ بموافقة المالك.",
    )

    gap = 5.4
    col_w = (CW - gap * 4) / 5
    top_y = 37.5
    col_h = 132.0

    layers = [
        (
            "01", "phone", "القنوات والواجهات", "Channels & Surfaces", NAVY, NAVY_BG, NAVY_BD,
            [
                ("بوت تيليجرام (الأساسي)", f"صوت، نص، أزرار تفاعلية، ودبوس {ltr('GPS')}."),
                ("واتساب للأعمال", f"قناة متكاملة اختيارية عبر {ltr('Webhook')} مؤمّن."),
                ("لوحة تحكم المالك", "إدارة الطلبات والموافقات والمخزون من المتصفح."),
                ("واجهات البرمجة والجدولة", "استقبال التحديثات وتشغيل التذكيرات الدورية."),
            ],
        ),
        (
            "02", "mic", "الحواس والتوجيه", "Senses & Smart Routing", TEAL, TEAL_BG, TEAL_BD,
            [
                (f"التفريغ الصوتي {ltr('(STT)')}", f"دعم العامية العربية عبر {ltr('Scribe v2')} مع بدائل."),
                ("حارس جودة الصوت", "كشف التشويش ومنع هلوسة المقاطع القصيرة."),
                ("مصنّف النوايا السريع", f"توجيه فوري في أقل من {ltr('1ms')} بدون {ltr('LLM')}."),
                (f"درع الحماية {ltr('(Guardrails)')}", "صد محاولات التلاعب بالأسعار وحقن الأوامر."),
            ],
        ),
        (
            "03", "branch", "تنسيق المحادثة", "Conversation Orchestration", PURPLE, PURPLE_BG, PURPLE_BD,
            [
                (f"مسار الطلبات {ltr('(Order Flow)')}", "جمع البيانات، التأكيد، والتحضير للاعتماد."),
                (f"الاستفسار الفوري {ltr('(Fast Inquiry)')}", "قراءة المنيو والمناطق والأسعار بدون كتابة."),
                ("عمليات المالك والتصعيد", "متابعة نقص الخامات، الإلغاء، والشكاوى."),
                (f"مدقق الردود {ltr('(Verifier)')}", "مراجعة الصياغة ومنع الوعود الكاذبة."),
            ],
        ),
        (
            "04", "calculator", "المحرك الحتمي", "Deterministic Core", EMERALD, EMERALD_BG, EMERALD_BD,
            [
                ("المطابقة العربية الضبابية", "تصحيح نطق الأصناف والتأكيد عبر دورَين."),
                (f"محرك التسعير {ltr('(Decimal)')}", "الإجمالي، رسوم التوصيل، والعربون بدقة."),
                (f"مخزون الوصفات {ltr('(BOM)')}", "ربط 12 صنفا بـ 33 مكوّنا خاما تلقائيا."),
                ("مجدول الفرن والمناطق", f"فحص سعة الأفران وتحويل {ltr('GPS')} لمنطقة."),
            ],
        ),
        (
            "05", "shield", "الاعتماد والتنفيذ", "HITL & Execution", GOLD, GOLD_BG, GOLD_BD,
            [
                (f"موافقة المالك {ltr('(HITL)')}", "موافقة، تعديل، رفض، أو تجاوز السعة."),
                (f"قفل ذري {ltr('(Atomic CAS)')}", "منع تكرار الطلب أو خصم المخزون مرتين."),
                (f"موصلات {ltr('FastMCP')} (5 خوادم)", f"{ltr('Sheets · Calendar · PDF · TG / WA')}"),
                (f"سجل التدقيق {ltr('(SHA-256)')}", "توثيق متسلسل غير قابل للتزوير."),
            ],
        ),
    ]

    for i, (num, ic, t_ar, t_en, col, bg_t, bd_t, nodes) in enumerate(layers):
        cx = PW - MR - (i + 1) * col_w - i * gap
        pdf.card_shadow(cx, top_y, col_w, col_h, r=3.2, fill=SURFACE, stroke=BORDER, lw=0.3)

        # Colored Layer Header Block
        hdr_h = 22.0
        pdf.rect_fill(cx, top_y, col_w, hdr_h, fill=col, stroke=None, r=3.0)
        # Flatten bottom corners cleanly using the EXACT same accent color
        pdf.rect_fill(cx, top_y + hdr_h - 4.0, col_w, 4.0, fill=col, stroke=None)

        hdr_fg = OBSIDIAN if col == GOLD else ON_DARK
        hdr_sub = "#45300A" if col == GOLD else "#E2E8F0"

        # Step badge top-right inside header
        pdf.rect_fill(cx + col_w - 11.5, top_y + 3.8, 8.2, 5.4, fill=SURFACE, stroke=None, r=1.4)
        pdf.txt_en(cx + col_w - 11.5, top_y + 3.8, 8.2, 5.4, num, size=6.6, weight="700", color=GOLD_DARK if col == GOLD else col, align="C")
        # Layer icon top-left inside header
        pdf.icon(ic, cx + 3.6, top_y + 3.6, 5.6, color=hdr_fg, sw=1.9)

        pdf.txt_ar(cx + 3.0, top_y + 10.2, col_w - 6.0, 5.8, t_ar, size=9.0, weight="700", color=hdr_fg, align="R")
        pdf.txt_en(cx + 3.0, top_y + 15.8, col_w - 6.0, 4.4, t_en, size=5.7, weight="500", color=hdr_sub, align="R")

        # 4 Sub-nodes inside column
        ny = top_y + hdr_h + 4.5
        nh = 23.0
        ngap = 3.2
        for nt, nd in nodes:
            pdf.rect_fill(cx + 2.8, ny, col_w - 5.6, nh, fill=bg_t, stroke=bd_t, lw=0.25, r=2.2)
            pdf.txt_ar(cx + 4.4, ny + 2.4, col_w - 8.8, 5.6, nt, size=7.4, weight="700", color=INK, align="R")
            pdf.txt_ar(cx + 4.4, ny + 9.2, col_w - 8.8, 12.2, nd, size=6.8, weight="400", color=TEXT_SEC, align="R", line_h=4.0, multi=True)
            ny += nh + ngap

        # Horizontal directional arrow between columns (RTL: right -> left)
        if i < 4:
            ay = top_y + hdr_h + 52.0
            pdf.arrow(cx - 0.5, ay, cx - gap + 0.5, ay, color=GOLD if i in (2, 3) else col, lw=0.65, head=2.0)

    # Bottom Cross-Cutting Infrastructure Bar
    fy, fh = 176.0, 15.0
    pdf.rect_fill(ML, fy, CW, fh, fill=OBSIDIAN, stroke="#293548", lw=0.35, r=3.0)
    infra = [
        ("database", "التخزين المعزول", "SQLite WAL  /  Postgres RLS"),
        ("activity", "المراقبة والتتبع", "OpenTelemetry  &  Langfuse"),
        ("refresh", "سلسلة النماذج الاحتياطية", "Multi-LLM Fallback"),
    ]
    iw = CW / 3
    for k, (ic, t_ar, t_en) in enumerate(infra):
        ix = PW - MR - (k + 1) * iw
        if k > 0:
            pdf.set_draw_color(*hex_rgb("#334155"))
            pdf.set_line_width(0.25)
            pdf.line(ix + iw, fy + 3.0, ix + iw, fy + fh - 3.0)
        pdf.icon(ic, ix + iw - 12.0, fy + 4.8, 5.4, color=GOLD, sw=1.8)
        pdf.txt_ar(ix + 4.0, fy + 2.3, iw - 18.0, 5.2, t_ar, size=7.8, weight="600", color=ON_DARK, align="R")
        pdf.txt_en(ix + 4.0, fy + 8.0, iw - 18.0, 4.6, t_en, size=6.3, weight="500", color=GOLD_BD, align="R")


# ---------------------------------------------------------------------------
# PAGE 5 — 04 / ORDER LIFECYCLE (Crystal-Clear 2-Row Sequential 01..04 -> 05..08)
# ---------------------------------------------------------------------------
def build_page_5(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        5, total,
        "04 / ORDER LIFECYCLE",
        "رحلة الطلب: من رسالة صوتية إلى فاتورة معتمدة",
        "ثماني خطوات متسلسلة وواضحة توضح كيف يتحول كلام العميل الطبيعي إلى طلب موثق ومعتمد ومفوتر.",
    )

    gap = 6.2
    cw = (CW - gap * 3) / 4
    ch = 52.5

    # Track 1 label
    pdf.pill_ar(
        PW - MR - 39.0, 35.2, 5.8,
        "المرحلة الأولى: الفهم، التصحيح، واستكمال بيانات الطلب",
        bg=NAVY_BG, fg=NAVY, border=NAVY_BD, size=7.2, weight="700", fixed_w=78.0,
    )
    y1 = 43.2

    row1 = [
        ("01", "mic", NAVY, NAVY_BG, "استقبال الطلب الصوتي أو النصي",
         "يرسل العميل طلبه بصوته الطبيعي أو كتابة عبر تيليجرام أو واتساب، مثل: «ماشي أخد 2 كيلو بقلاوة فستق حلبي توصيل عبدون».",
         "دعم اللهجات العربية والإنجليزية"),
        ("02", "waves", TEAL, TEAL_BG, "التفريغ الصوتي وتنقية النص",
         "يُحوَّل الصوت إلى نص دقيق مع فلترة التشويش والمقاطع المهلوسة، ويُعرض النص المسموع للعميل فورا للشفافية.",
         "حارس منع هلوسة الصوت"),
        ("03", "sparkles", PURPLE, PURPLE_BG, "المطابقة الذكية وتأكيد الصنف",
         "يلتقط المحرك أخطاء النطق (مثل «بلوة» إلى «بقلاوة فستق حلبي») ويقترح الصنف الأقرب ويفهم الردود المركبة مثل «نعم بس خليهم 3 كيلو».",
         f"مطابقة حتمية بدون تكلفة {ltr('AI')}"),
        ("04", "pin", EMERALD, EMERALD_BG, "استكمال تفاصيل الطلب",
         f"يجمع البيانات الناقصة (الموعد، الاستلام أو التوصيل، والاسم) بسؤال واحد واضح في كل خطوة، ويقرأ المنطقة تلقائيا من دبوس {ltr('GPS')}.",
         "سؤال واحد واضح في كل دور"),
    ]

    # Track 2 label — placed cleanly to the LEFT of column 05's descending arrow (zero overlap!)
    pdf.pill_ar(
        PW - MR - cw - 6.2 - 39.0, 108.6, 5.8,
        "المرحلة الثانية: الحساب الدقيق، اعتماد المالك، والتنفيذ",
        bg=GOLD_BG, fg=GOLD_DARK, border=GOLD_BD, size=7.2, weight="700", fixed_w=78.0,
    )
    y2 = 116.8

    row2 = [
        ("05", "calculator", TEAL, TEAL_BG, "التسعير وفحص المخزون والفرن",
         "يحسب الإجمالي ورسوم التوصيل من الكتالوج، ويتحقق من توفر الخامات وسعة الفرن؛ وعند الامتلاء يعرض أقرب 3 مواعيد فاضية فورا.",
         "دقة حسابية ثابتة"),
        ("06", "clipboard", GOLD_DARK, GOLD_BG, f"بطاقة قرار المالك {ltr('(HITL)')}",
         "تصل للمالك بطاقة منظمة على تيليجرام أو لوحة التحكم لاتخاذ القرار بضغطة واحدة: اعتماد، تعديل، رفض، أو تجاوز سعة الفرن.",
         "صلاحية كاملة بيد المالك"),
        ("07", "layers", EMERALD, EMERALD_BG, "التنفيذ الآلي بعد الاعتماد",
         "فور موافقة المالك فقط، يُحجز موعد الفرن، وتُخصم الخامات من المخزون، ويُسجّل الطلب في جداول المتابعة بدون أي تكرار.",
         "منع التكرار بقفل ذري"),
        ("08", "file", GOLD, "#1A2230", "الفاتورة والتقويم والتوثيق",
         f"تُصدر فاتورة {ltr('PDF')} عربية احترافية مع ملف تقويم {ltr('.ics')} يُرسل للعميل والمالك، وتُوثّق العملية بسجل تدقيق مشفّر بـ {ltr('SHA-256')}.",
         "توثيق مشفّر غير قابل للتعديل"),
    ]

    def draw_row(items: list[tuple], yb: float, final_dark: bool = False) -> None:
        for i, (num, ic, col, bg_t, title_s, body_s, foot_s) in enumerate(items):
            cx = PW - MR - (i + 1) * cw - i * gap
            dark = final_dark and i == 3
            pdf.card_shadow(
                cx, yb, cw, ch, r=3.2,
                fill=OBSIDIAN if dark else SURFACE,
                stroke=GOLD if dark else BORDER,
                lw=0.55 if dark else 0.3,
                top_bar=GOLD if dark else col,
                top_bar_h=1.4,
            )
            # Number badge top-right
            pdf.rect_fill(cx + cw - 11.5, yb + 4.8, 8.2, 6.2, fill=GOLD if dark else col, stroke=None, r=1.6)
            pdf.txt_en(cx + cw - 11.5, yb + 4.8, 8.2, 6.2, num, size=7.2, weight="700", color=OBSIDIAN if dark else ON_DARK, align="C")
            # Icon top-left
            pdf.icon_badge(ic, cx + 7.2, yb + 7.9, 7.6, bg_t, GOLD if dark else col, "#3A311E" if dark else None, r=1.8)
            # Title
            pdf.txt_ar(cx + 3.5, yb + 13.0, cw - 7.0, 6.2, title_s, size=8.4, weight="700", color=ON_DARK if dark else INK, align="R")
            # Thin divider
            pdf.set_draw_color(*hex_rgb("#263143" if dark else BORDER))
            pdf.set_line_width(0.22)
            pdf.line(cx + 3.5, yb + 20.2, cx + cw - 3.5, yb + 20.2)
            # Body
            pdf.txt_ar(
                cx + 3.6, yb + 22.0, cw - 7.2, 20.0, body_s,
                size=7.0, weight="400", color=ON_DARK_BODY if dark else TEXT_SEC, align="R", line_h=4.0, multi=True,
            )
            # Footer pill
            pdf.pill_ar(
                cx + cw / 2, yb + ch - 8.6, 5.8, foot_s,
                bg="#161E2B" if dark else bg_t,
                fg=GOLD if dark else col,
                border=GOLD if dark else None,
                size=6.3, weight="600", fixed_w=cw - 7.2,
            )
            # Directional arrow (RTL: right -> left)
            if i < 3:
                pdf.arrow(cx - 0.5, yb + ch / 2, cx - gap + 0.5, yb + ch / 2, color=GOLD, lw=0.65, head=2.1)

    draw_row(row1, y1)
    draw_row(row2, y2, final_dark=True)

    # Crystal-clear turnaround dashed connector from 04 bottom -> across lane -> 05 top
    mid_y = (y1 + ch + 108.6) / 2 + 0.6
    x_04 = ML + cw / 2
    x_05 = PW - MR - cw / 2
    pdf.line_dashed(x_04, y1 + ch + 0.6, x_04, mid_y, color=GOLD, lw=0.55, dash=1.6)
    pdf.line_dashed(x_04, mid_y, x_05, mid_y, color=GOLD, lw=0.55, dash=1.6)
    pdf.arrow(x_05, mid_y, x_05, y2 - 0.8, color=GOLD, lw=0.6, head=2.1, dashed=True)
    # Transition label badge centered on the lane
    pdf.pill_ar(PW / 2, mid_y - 3.0, 6.0, "الانتقال إلى التسعير والاعتماد", bg=GOLD_BG, fg=GOLD_DARK, border=GOLD_BD, size=6.9, weight="700", pad_x=4.5)

    # Bottom Real-World Showcase Strip (NO PR tags!)
    sy, sh = 175.8, 13.8
    pdf.rect_fill(ML, sy, CW, sh, fill=GOLD_BG, stroke=GOLD_BD, lw=0.3, r=2.6)
    pdf.rect_fill(PW - MR - 2.2, sy, 2.2, sh, fill=GOLD, stroke=None, r=1.0)
    pdf.txt_ar(
        ML + 4.0, sy, CW - 10.0, sh,
        "مثال تطبيقي: نطق العميل «بلوة فستق حلبي» فاقترح النظام «بقلاوة فستق حلبي مقرمشة (كيلو) — 18.00 د.أ»، وعندما أجاب «نعم بس خليهم 2 كيلو» تم تحديث الكمية تلقائيا مع حفظ التوصيل إلى عبدون.",
        size=7.6, weight="600", color="#6B4408", align="C",
    )


# ---------------------------------------------------------------------------
# PAGE 6 — 05 / TECHNOLOGY STACK (Visual 2×3 Architecture Grid + Capacity Ribbon)
# ---------------------------------------------------------------------------
def build_page_6(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        6, total,
        "05 / TECHNOLOGY STACK",
        "البنية التقنية والأدوات الهندسية",
        "مجموعة أدوات حديثة ومتوازنة تم اختيارها لسرعة الأداء وسهولة الصيانة والعمل محليا أو سحابيا بكفاءة عالية.",
    )

    gx, gy = 5.5, 5.5
    cw = (CW - gx * 2) / 3
    ch = 62.5
    y1 = 38.0
    y2 = y1 + ch + gy + 3.0  # room for downward connector arrows

    groups = [
        (
            "server", "الواجهة الخلفية والتنسيق", "Backend & Orchestration", NAVY, NAVY_BG, NAVY_BD,
            [
                ("Python 3.11+", "بيئة التشغيل الأساسية عالية الاعتمادية"),
                ("FastAPI + Uvicorn", f"واجهات {ltr('REST')} و {ltr('Webhooks')} وبث التتبع"),
                ("LangGraph", "إدارة حالة المحادثة والتوقف لقرار المالك"),
                ("Pydantic v2", "التحقق الصارم من عقود البيانات"),
            ],
        ),
        (
            "cpu", "الذكاء الاصطناعي والصوت", "AI, LLM & Speech", PURPLE, PURPLE_BG, PURPLE_BD,
            [
                ("Multi-LLM Fallback", f"{ltr('Gemini · Groq · Codiv · Sandbase')}"),
                ("ElevenLabs Scribe v2", f"تفريغ صوتي للعامية مع بدائل {ltr('Whisper / OpenAI')}"),
                ("BM25 Menu RAG", "استرجاع موثوق لبيانات القائمة بدون هلوسة"),
                ("Output Verifier", "فحص الردود والأرقام ومنع الوعود الكاذبة"),
            ],
        ),
        (
            "sliders", "المحرك الحتمي والموصلات", "Deterministic Core & MCP", EMERALD, EMERALD_BG, EMERALD_BD,
            [
                ("Pure Python + Decimal", "التسعير، العربون، الخامات، وسعة الفرن"),
                ("FastMCP (5 Servers)", f"{ltr('Sheets · Calendar · Invoice · TG / WA')}"),
                ("Arabic Fuzzy + RapidFuzz", "التطبيع الصوتي والمطابقة الضبابية"),
                ("ReportLab + Bidi", f"توليد فواتير {ltr('PDF')} عربية متقنة للعملاء"),
            ],
        ),
        (
            "layout", "واجهة الويب ولوحة التحكم", "Frontend & Operator UI", TEAL, TEAL_BG, TEAL_BD,
            [
                ("React 19 + TypeScript", "واجهة سريعة ومكتوبة بأنواع صارمة"),
                ("Vite + Tailwind CSS", "تصميم متجاوب ثنائي اللغة (عربي / إنجليزي)"),
                ("IBM Plex Sans Arabic", "خط عربي احترافي مدمج بالكامل"),
                ("6 Dashboard Views", "عامة، طلبات، موافقات، مخزون، فرن، تجربة"),
            ],
        ),
        (
            "database", "قواعد البيانات وعزل المطاعم", "Data & Multi-Tenancy", GOLD, GOLD_BG, GOLD_BD,
            [
                ("SQLite WAL", "ملف قاعدة بيانات مستقل لكل مطعم محليا"),
                ("Supabase Postgres + RLS", f"عزل كامل على مستوى {ltr('Schema')} والصفوف"),
                ("Google Sheets & Calendar", "مزامنة حية للطلبات وحجوزات الفرن"),
                ("Auto-Reload JSON", "تحديث فوري للقائمة والوصفات والمناطق"),
            ],
        ),
        (
            "cloud", "النشر والمراقبة", "Deployment & Observability", SLATE, SLATE_BG, BORDER_STRONG,
            [
                ("Vercel Serverless + Cron", "نشر سحابي مرن مع تذكيرات دورية"),
                ("Docker Compose", "حاويات تشغيل موحدة للخوادم الخاصة"),
                ("OpenTelemetry + Langfuse", "تتبع كامل للأداء ومراقبة الاستجابات"),
                ("GitHub Actions CI", "فحص تلقائي للجودة والبناء مع كل تحديث"),
            ],
        ),
    ]

    for idx, (ic, t_ar, t_en, col, bg_t, bd_t, items) in enumerate(groups):
        row = idx // 3
        c_i = idx % 3
        cx = PW - MR - (c_i + 1) * cw - c_i * gx
        cy = y1 if row == 0 else y2
        pdf.card_shadow(cx, cy, cw, ch, r=3.2, fill=SURFACE, stroke=BORDER, lw=0.3)

        # Clean tinted header block (explicit fill colors — zero bleed)
        hh = 15.0
        pdf.rect_fill(cx, cy, cw, hh, fill=bg_t, stroke=None, r=3.0)
        pdf.rect_fill(cx, cy + hh - 3.5, cw, 3.5, fill=bg_t, stroke=None)
        pdf.rect_fill(cx, cy, cw, 1.3, fill=col, stroke=None, r=0.6)

        pdf.icon_badge(ic, cx + cw - 8.5, cy + 8.0, 8.2, SURFACE, GOLD_DARK if col == GOLD else col, bd_t, r=2.0)
        pdf.txt_ar(cx + 3.5, cy + 2.8, cw - 17.5, 5.8, t_ar, size=9.2, weight="700", color=GOLD_DARK if col == GOLD else col, align="R")
        pdf.txt_en(cx + 3.5, cy + 8.6, cw - 17.5, 4.4, t_en, size=6.2, weight="500", color=TEXT_SEC, align="R")

        # 4 structured tech chip rows
        iy = cy + hh + 3.4
        ih = 9.8
        ig = 1.4
        for name_en, desc_ar in items:
            pdf.rect_fill(cx + 3.2, iy, cw - 6.4, ih, fill=CANVAS, stroke=BORDER, lw=0.2, r=1.8)
            pdf.rect_fill(cx + cw - 4.7, iy + 2.2, 1.3, ih - 4.4, fill=col, stroke=None, r=0.65)
            pdf.txt_en(cx + 4.8, iy + 0.9, cw - 11.8, 4.3, name_en, size=6.9, weight="700", color=INK, align="R")
            pdf.txt_ar(cx + 4.8, iy + 4.9, cw - 11.8, 4.2, desc_ar, size=6.1, weight="400", color=TEXT_SEC, align="R")
            iy += ih + ig

        # Subtle downward flow arrow from Top row -> Bottom row
        if row == 0:
            pdf.arrow(cx + cw / 2, y1 + ch + 0.8, cx + cw / 2, y2 - 0.8, color=BORDER_STRONG, lw=0.5, head=1.9)

    # Bottom Architectural Capacity Ribbon (4 clean badges — NO test counts / pyproject!)
    ry, rh = 176.2, 14.5
    pdf.rect_fill(ML, ry, CW, rh, fill=OBSIDIAN, stroke=GOLD, lw=0.45, r=3.0)
    badges = [
        ("package", "12 صنفا في الكتالوج (3 أقسام)"),
        ("layers", "33 مكوّنا خاما مرتبطا بالوصفات"),
        ("pin", "13 منطقة توصيل نشطة + استلام مجاني"),
        ("shield", f"تغطية جغرافية دقيقة عبر {ltr('GPS')}"),
    ]
    bw_r = CW / 4
    for k, (ic, txt) in enumerate(badges):
        bx = PW - MR - (k + 1) * bw_r
        if k > 0:
            pdf.set_draw_color(*hex_rgb("#334155"))
            pdf.set_line_width(0.25)
            pdf.line(bx + bw_r, ry + 3.2, bx + bw_r, ry + rh - 3.2)
        pdf.icon(ic, bx + bw_r - 9.0, ry + 4.8, 4.9, color=GOLD, sw=1.8)
        pdf.txt_ar(bx + 2.5, ry, bw_r - 13.0, rh, txt, size=7.1, weight="600", color=ON_DARK, align="R")


# ---------------------------------------------------------------------------
# PAGE 7 — 06 / SAFETY & ARABIC INTELLIGENCE
# ---------------------------------------------------------------------------
def build_page_7(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        7, total,
        "06 / SAFETY & ARABIC INTELLIGENCE",
        "الأمان، الموثوقية، وذكاء المحرك العربي",
        "حماية تشغيلية ومالية متعددة الطبقات مع محرك تشابه ضبابي حتمي يفهم أخطاء الصوت واللهجات العربية.",
    )

    gap = 6.5
    rw = CW * 0.46 - gap / 2  # Right column (46%): 4 Security Shields
    lw = CW * 0.54 - gap / 2  # Left column (54%): Fuzzy Formula + Styled Table + Guards
    rx = PW - MR - rw
    lx = ML

    # ---- RIGHT COLUMN: 4 Security & Reliability Shields ----
    pdf.txt_ar(rx, 35.0, rw, 6.8, "دروع الأمان والموثوقية الأربعة", size=11.0, weight="700", color=NAVY, align="R")

    shields = [
        ("01", "shield", EMERALD, EMERALD_BG, EMERALD_BD,
         "صفر كتابة للذكاء الاصطناعي + مدقق الردود",
         "Zero LLM Writes & Verifier",
         "الذكاء الاصطناعي يقترح الردود فقط دون أي صلاحية لتعديل الأسعار أو تسجيل الطلبات، مع فحص حتمي يراجع كل رد لمنع ادعاء حجز غير مثبت أو إطلاق وعود كاذبة بالتأجيل."),
        ("02", "lock", GOLD_DARK, GOLD_BG, GOLD_BD,
         "سجل تدقيق مشفّر ومنع التكرار",
         "SHA-256 Chain + Atomic CAS",
         f"كل قرار يُربط رقميا ببصمة الحدث السابق في سلسلة غير قابلة للتزوير، مع قفل تنفيذ ذري {ltr('(Compare-And-Swap)')} يضمن استحالة تسجيل الطلب أو خصم المخزون مرتين."),
        ("03", "shield", NAVY, NAVY_BG, NAVY_BD,
         "حماية الوصول والخصوصية",
         "Auth, Webhooks & Privacy",
         f"توثيق مشفّر للوحة التحكم وروابط {ltr('Webhooks')}، ومفتاح إيقاف فوري للطوارئ {ltr('(/pause)')}، وأمر {ltr('/forget')} لمسح بيانات العميل عند الطلب مع حماية كاملة للأسرار."),
        ("04", "flame", PURPLE, PURPLE_BG, PURPLE_BD,
         "إدارة تعارض الفرن بصلاحية المالك",
         "Soft Conflict + Owner Override",
         "عند امتلاء الفرن لا يُرفض العميل تلقائيا؛ بل يعرض النظام أقرب 3 مواعيد متاحة فورا، ويمنح المالك خيار تجاوز السعة بصلاحية صريحة موثقة في التقويم."),
    ]
    sy = 43.5
    sh = 33.8
    sg = 3.8
    for num, ic, col, bg_t, bd_t, t_ar, t_en, desc in shields:
        pdf.card_shadow(rx, sy, rw, sh, r=3.0, fill=SURFACE, stroke=BORDER, lw=0.3)
        pdf.rect_fill(rx + rw - 1.6, sy + 2.5, 1.6, sh - 5.0, fill=col, stroke=None, r=0.8)
        pdf.icon_badge(ic, rx + rw - 10.0, sy + 9.2, 8.2, bg_t, col, bd_t, r=2.0)
        pdf.txt_ar(rx + 4.5, sy + 4.0, rw - 20.5, 5.8, t_ar, size=8.5, weight="700", color=INK, align="R")
        pdf.txt_en(rx + 4.5, sy + 9.6, rw - 20.5, 4.2, f"{num}  |  {t_en}", size=6.0, weight="600", color=col, align="R")
        pdf.txt_ar(rx + 4.5, sy + 15.8, rw - 10.5, 16.0, desc, size=7.2, weight="400", color=TEXT_SEC, align="R", line_h=4.3, multi=True)
        sy += sh + sg

    # ---- LEFT COLUMN: Fuzzy Formula + Real Styled Table + 3 Guards ----
    pdf.txt_ar(lx, 35.0, lw, 6.8, "المحرك العربي الضبابي والتأكيد المركب", size=11.0, weight="700", color=NAVY, align="R")

    # Block A — Segmented Stacked Bar Chart + 4-Column Legend BELOW bar (ZERO overflow!)
    ba_y, ba_h = 43.5, 36.5
    pdf.card_shadow(lx, ba_y, lw, ba_h, r=3.0, fill=SURFACE, stroke=BORDER, lw=0.3)
    pdf.txt_ar(lx + 4.5, ba_y + 3.2, lw - 9.0, 5.6, f"معادلة التشابه الحتمية (تعمل محليا بدون استدعاء {ltr('LLM')})", size=8.2, weight="700", color=INK, align="R")

    bar_x, bar_y, bar_w, bar_h = lx + 6.0, ba_y + 11.2, lw - 12.0, 6.8
    segments = [
        (0.55, NAVY, "55%", "تطابق الكلمات", "Token IDF"),
        (0.20, TEAL, "20%", "التشابه المقطعي", "3-Gram Dice"),
        (0.15, PURPLE, "15%", "تسلسل الحروف", "Sequence"),
        (0.10, GOLD, "10%", "التقارب الصوتي", "Phonetic"),
    ]
    # Rounded outer track clip simulation: draw right-to-left segments flush inside
    cur_x = bar_x + bar_w
    for idx_s, (frac, scol, pct, _, _) in enumerate(segments):
        sw_seg = bar_w * frac
        sx = cur_x - sw_seg
        pdf.rect_fill(sx, bar_y, sw_seg - (0.5 if idx_s < 3 else 0), bar_h, fill=scol, stroke=None, r=1.4 if idx_s in (0, 3) else 0.0)
        if frac >= 0.09:
            pct_fg = OBSIDIAN if scol == GOLD else ON_DARK
            pdf.txt_en(sx, bar_y, sw_seg, bar_h, pct, size=6.2 if frac < 0.14 else 6.6, weight="700", color=pct_fg, align="C")
        cur_x = sx

    # 4-Column legend BELOW the bar (zero clipping/overflow!)
    lg_w = (lw - 12.0) / 4
    for i, (_, scol, pct, l_ar, l_en) in enumerate(segments):
        cx = lx + 6.0 + (3 - i) * lg_w
        pdf.rect_fill(cx + lg_w - 4.2, ba_y + 21.8, 2.8, 2.8, fill=scol, stroke=None, r=0.8)
        pdf.txt_ar(cx + 0.5, ba_y + 20.6, lg_w - 6.0, 4.6, f"{l_ar} {ltr(pct)}", size=6.3, weight="700", color=INK, align="R")
        pdf.txt_en(cx + 0.5, ba_y + 25.2, lg_w - 6.0, 3.8, l_en, size=5.6, weight="500", color=MUTED, align="R")

    pdf.txt_ar(
        lx + 4.0, ba_y + 29.8, lw - 8.0, 4.8,
        "تطبيع الهمزات والتاء المربوطة، قص السوابق، وتقارب صوتي للحروف المتشابهة (ق/ك/غ، ت/ط، س/ص، د/ض).",
        size=6.1, weight="400", color=MUTED, align="C",
    )

    # Block B — Real Styled HTML-like Calibration Table (ZERO raw '|' pipes!)
    bb_y, bb_h = 84.0, 63.0
    pdf.card_shadow(lx, bb_y, lw, bb_h, r=3.0, fill=SURFACE, stroke=BORDER, lw=0.3)
    pdf.txt_ar(lx + 4.5, bb_y + 3.0, lw - 9.0, 5.4, "نتائج المعايرة الحقيقية على أصناف الكتالوج", size=8.2, weight="700", color=INK, align="R")

    tx, tw = lx + 4.0, lw - 8.0
    # Column widths (RTL: query right -> item -> score -> decision left)
    c_dec, c_sc, c_it = 24.5, 16.0, 33.5
    c_q = tw - c_dec - c_sc - c_it
    x_dec = tx
    x_sc = x_dec + c_dec
    x_it = x_sc + c_sc
    x_q = x_it + c_it

    # Table Header
    thy = bb_y + 10.2
    pdf.rect_fill(tx, thy, tw, 7.6, fill=NAVY, stroke=None, r=1.6)
    pdf.txt_ar(x_q, thy, c_q - 2.0, 7.6, "الرسالة المسموعة / المكتوبة", size=6.9, weight="700", color=ON_DARK, align="R")
    pdf.txt_ar(x_it, thy, c_it, 7.6, "الصنف المطابق", size=6.9, weight="700", color=ON_DARK, align="C")
    pdf.txt_ar(x_sc, thy, c_sc, 7.6, "الدرجة", size=6.9, weight="700", color=ON_DARK, align="C")
    pdf.txt_ar(x_dec, thy, c_dec, 7.6, "القرار", size=6.9, weight="700", color=ON_DARK, align="C")

    t_rows = [
        ("ماشي أخد بلوة فستق حلبي مقرمشة", "بقلاوة فستق حلبي", "0.92", "اقتراح ذكي", GOLD_BG, GOLD_DARK, GOLD_BD),
        ("بدي صينية تراميسو بالقهوة", "صينية تيراميسو", "0.72", "اقتراح ذكي", GOLD_BG, GOLD_DARK, GOLD_BD),
        ("عايز بوكس سنابون بالقرفة", "بوكس سينابون", "0.69", "اقتراح ذكي", GOLD_BG, GOLD_DARK, GOLD_BD),
        ("هاخد كيلو معمول عجوه", "معمول تمر عجوة", "0.89", "مطابقة مباشرة", EMERALD_BG, EMERALD_DARK, EMERALD_BD),
        ("ابغى كنافه نابلسية", "كنافة نابلسية", "0.83", "اقتراح ذكي", GOLD_BG, GOLD_DARK, GOLD_BD),
        ("مرحبا / الطقس / بيتزا مارغريتا", "—", "0.00", "تجاهل آمن", SLATE_BG, MUTED, BORDER_STRONG),
    ]
    ry = thy + 8.0
    rh = 7.1
    for idx_r, (q_t, it_t, sc_t, dec_t, pbg, pfg, pbd) in enumerate(t_rows):
        if idx_r % 2 == 1:
            pdf.rect_fill(tx, ry, tw, rh, fill="#F8FAFC", stroke=None)
        if idx_r < len(t_rows) - 1:
            pdf.set_draw_color(*hex_rgb(BORDER))
            pdf.set_line_width(0.18)
            pdf.line(tx, ry + rh, tx + tw, ry + rh)
        pdf.txt_ar(x_q, ry, c_q - 2.0, rh, q_t, size=6.9, weight="400", color=INK, align="R")
        pdf.txt_ar(x_it, ry, c_it, rh, it_t, size=6.8, weight="500", color=TEXT_SEC, align="C")
        pdf.txt_en(x_sc, ry, c_sc, rh, sc_t, size=6.8, weight="700", color=NAVY, align="C")
        pdf.pill_ar(x_dec + c_dec / 2, ry + 1.1, 4.9, dec_t, bg=pbg, fg=pfg, border=pbd, size=5.9, weight="700", fixed_w=c_dec - 3.0)
        ry += rh

    # Block C — 3 Compound-Reply Safety Guards (ZERO PR #9!)
    bc_y = 151.0
    pdf.txt_ar(lx, bc_y + 0.5, lw, 5.5, "حرّاس السلامة الثلاثة للردود المركبة (مثل: «نعم بس خليهم 2 كيلو»)", size=7.8, weight="700", color=NAVY, align="R")
    gg = 3.5
    gw3 = (lw - gg * 2) / 3
    gy3 = bc_y + 7.2
    gh3 = 31.8
    guards = [
        ("x", ROSE, ROSE_BG, ROSE_BD, "حارس النفي", "«آه لا مش هذا»", "يتحول إلى رفض فوري ويطلب الكتابة يدويا."),
        ("refresh", GOLD_DARK, GOLD_BG, GOLD_BD, "حارس تبديل الصنف", "«تمام بس بدي كنافة»", "يلغي الاقتراح ويبدأ الطلب الجديد فورا."),
        ("route", NAVY, NAVY_BG, NAVY_BD, "حارس الخروج من السياق", "«نعم وين الموقع؟»", "يمسح التأكيد تلقائيا دون حبس العميل."),
    ]
    for i, (ic, col, bg_t, bd_t, gt, ex, gd) in enumerate(guards):
        cx = lx + lw - (i + 1) * gw3 - i * gg
        pdf.card_shadow(cx, gy3, gw3, gh3, r=2.6, fill=bg_t, stroke=bd_t, lw=0.3)
        pdf.icon(ic, cx + gw3 - 7.5, gy3 + 3.2, 4.5, color=col, sw=2.0)
        pdf.txt_ar(cx + 2.5, gy3 + 2.8, gw3 - 11.5, 5.0, gt, size=7.4, weight="700", color=col, align="R")
        pdf.rect_fill(cx + 3.0, gy3 + 9.2, gw3 - 6.0, 6.2, fill=SURFACE, stroke=bd_t, lw=0.2, r=1.5)
        pdf.txt_ar(cx + 3.0, gy3 + 9.2, gw3 - 6.0, 6.2, ex, size=6.5, weight="600", color=INK, align="C")
        pdf.txt_ar(cx + 3.0, gy3 + 17.5, gw3 - 6.0, 12.0, gd, size=6.3, weight="400", color=TEXT_SEC, align="R", line_h=3.9, multi=True)


# ---------------------------------------------------------------------------
# PAGE 8 — 07 / DELIVERY & READINESS (4 Milestones + 3 Deployment + Closing Card)
# ---------------------------------------------------------------------------
def build_page_8(pdf: WaslaPDF, total: int) -> None:
    pdf.chrome(
        8, total,
        "07 / DELIVERY & READINESS",
        "مراحل بناء المنصة وجاهزية التشغيل",
        "أربع مراحل أساسية اكتملت بالكامل، مع ثلاثة خيارات تشغيل جاهزة للإنتاج المحلي أو السحابي.",
    )

    # Band 1 — Horizontal SVG Timeline + 4 Product Milestone Cards (RTL: 01 -> 04)
    pdf.txt_ar(ML, 35.2, CW, 6.0, "مراحل الإنجاز الرئيسية للمنتج", size=10.5, weight="700", color=NAVY, align="R")

    mgap = 5.5
    mw = (CW - mgap * 3) / 4
    line_y = 48.5

    # Horizontal timeline track connecting nodes 01 -> 04
    x_first = PW - MR - mw / 2
    x_last = ML + mw / 2
    pdf.set_draw_color(*hex_rgb(GOLD))
    pdf.set_line_width(1.1)
    pdf.line(x_last, line_y, x_first, line_y)

    milestones = [
        ("01", "package", NAVY, NAVY_BG, NAVY_BD,
         "الهوية والكتالوج الذكي",
         "بناء هوية وصلة وتأسيس كتالوج الحلويات (12 صنفا) مرتبطا بـ 33 مكوّنا خاما و13 منطقة توصيل نشطة."),
        ("02", "building", TEAL, TEAL_BG, TEAL_BD,
         f"عزل المطاعم {ltr('(Multi-Tenancy)')}",
         "بناء معمارية عزل كاملة تضمن استقلال القائمة، المخزون، الأفران، الفواتير، وسجل التدقيق لكل مطعم."),
        ("03", "shield", EMERALD, EMERALD_BG, EMERALD_BD,
         "الحوكمة وموافقة المالك",
         "تفعيل بطاقات القرار التفاعلية، قفل منع التكرار الذري، السجل المشفّر، وصلاحية المالك لتجاوز سعة الفرن."),
        ("04", "sparkles", GOLD_DARK, GOLD_BG, GOLD_BD,
         "الذكاء الصوتي وتجربة العميل",
         f"دمج التفريغ الصوتي للعامية، المطابقة الضبابية للأصناف، تحديد المناطق عبر {ltr('GPS')}، وفواتير {ltr('PDF')} وملفات {ltr('ICS')} للتقويم."),
    ]
    my = 56.5
    mh = 46.5
    for i, (num, ic, col, bg_t, bd_t, title_m, desc_m) in enumerate(milestones):
        cx = PW - MR - (i + 1) * mw - i * mgap
        ncx = cx + mw / 2
        # True circular node on timeline
        pdf.set_fill_color(*hex_rgb(col))
        pdf.set_draw_color(*hex_rgb(SURFACE))
        pdf.set_line_width(0.8)
        pdf.ellipse(ncx - 5.3, line_y - 5.3, 10.6, 10.6, style="DF")
        pdf.txt_en(ncx - 5.3, line_y - 5.3, 10.6, 10.6, num, size=7.8, weight="700", color=ON_DARK, align="C")
        # Small vertical connector tick down to card
        pdf.set_draw_color(*hex_rgb(col))
        pdf.set_line_width(0.45)
        pdf.line(ncx, line_y + 5.2, ncx, my - 0.3)

        pdf.card_shadow(cx, my, mw, mh, r=3.2, fill=SURFACE, stroke=BORDER, lw=0.3, top_bar=col, top_bar_h=1.4)
        pdf.icon_badge(ic, cx + mw - 10.0, my + 11.2, 9.5, bg_t, col, bd_t, r=2.4)
        pdf.txt_ar(cx + 4.0, my + 19.2, mw - 8.0, 6.2, title_m, size=8.8, weight="700", color=INK, align="R")
        pdf.txt_ar(cx + 4.0, my + 26.8, mw - 8.0, 17.5, desc_m, size=7.3, weight="400", color=TEXT_SEC, align="R", line_h=4.3, multi=True)

    # Band 2 — 3 Ready Deployment Models (NO raw endpoint paths or tokens!)
    pdf.txt_ar(ML, 110.5, CW, 6.0, "أنماط التشغيل والنشر الجاهزة", size=10.5, weight="700", color=NAVY, align="R")

    dgap = 6.0
    dw = (CW - dgap * 2) / 3
    dy = 119.0
    dh = 38.0
    deploys = [
        ("database", GOLD, GOLD_BG, GOLD_BD, "التشغيل المحلي المستقل", "Local / Self-Hosted",
         f"تشغيل فوري بقاعدة بيانات {ltr('SQLite WAL')} معزولة لكل مطعم — مثالي للتجربة والعمل المحلي السريع."),
        ("box", TEAL, TEAL_BG, TEAL_BD, "حاويات التشغيل الموحّدة", "Docker Compose",
         f"حزمة {ltr('Docker Compose')} متكاملة تشمل الخطوط العربية والخدمات جاهزة للنقل لأي خادم خاص."),
        ("cloud", EMERALD, EMERALD_BG, EMERALD_BD, "النشر السحابي المرن", "Vercel + Supabase",
         f"استضافة {ltr('Vercel Serverless')} مع {ltr('Supabase Postgres (RLS)')} ومهام تذكير مجدولة تخدم عشرات المطاعم بالتوازي."),
    ]
    for i, (ic, col, bg_t, bd_t, t_ar, t_en, desc_d) in enumerate(deploys):
        cx = PW - MR - (i + 1) * dw - i * dgap
        pdf.card_shadow(cx, dy, dw, dh, r=3.2, fill=SURFACE, stroke=BORDER, lw=0.3, top_bar=col, top_bar_h=1.4)
        pdf.icon_badge(ic, cx + dw - 10.5, dy + 12.2, 9.6, bg_t, GOLD_DARK if col == GOLD else col, bd_t, r=2.4)
        pdf.txt_ar(cx + 4.5, dy + 6.5, dw - 22.0, 5.8, t_ar, size=9.2, weight="700", color=INK, align="R")
        pdf.txt_en(cx + 4.5, dy + 12.6, dw - 22.0, 4.2, t_en, size=6.3, weight="500", color=MUTED, align="R")
        pdf.txt_ar(cx + 5.0, dy + 20.5, dw - 10.0, 14.0, desc_d, size=7.4, weight="400", color=TEXT_SEC, align="R", line_h=4.3, multi=True)

    # Band 3 — Executive Closing Card (Dark Obsidian + Gold right accent + Mini WASLA logo left)
    cy, ch = 164.5, 26.5
    pdf.rect_fill(ML, cy, CW, ch, fill=OBSIDIAN, stroke="#293548", lw=0.4, r=3.8)
    pdf.rect_fill(PW - MR - 3.0, cy, 3.0, ch, fill=GOLD, stroke=None, r=1.5)
    if LOGO_PATH.exists():
        pdf.rect_fill(ML + 5.0, cy + 4.2, 18.0, 18.0, fill="#06080B", stroke="#3D311E", lw=0.3, r=3.5)
        pdf.image(str(LOGO_PATH), x=ML + 6.0, y=cy + 5.2, w=16.0, h=16.0)
    closing = (
        f"«{ltr('WASLA')} ليس مجرد بوت محادثة — بل نظام تشغيل متكامل متعدد المطاعم، "
        "يجمع بين مرونة الذكاء الاصطناعي في فهم العملاء ودقة الهندسة المالية والتنفيذية "
        "تحت الإشراف الكامل لصاحب المشروع.»"
    )
    pdf.txt_ar(ML + 28.0, cy + 5.8, CW - 36.5, 16.0, closing, size=10.8, weight="600", color=ON_DARK, align="R", line_h=6.2, multi=True)


def build_pdf() -> None:
    fonts = ensure_merged_fonts()
    pdf = WaslaPDF(fonts)
    total = 8
    build_page_1(pdf, total)
    build_page_2(pdf, total)
    build_page_3(pdf, total)
    build_page_4(pdf, total)
    build_page_5(pdf, total)
    build_page_6(pdf, total)
    build_page_7(pdf, total)
    build_page_8(pdf, total)
    pdf.output(str(OUT_PDF))
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes, {pdf.page} pages)")


if __name__ == "__main__":
    build_pdf()
