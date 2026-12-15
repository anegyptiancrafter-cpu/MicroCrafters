"""Deterministic calendar parsing, logical date/time validation, oven capacity, and nearest-slot scheduler."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone, tzinfo
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel

from contracts.schemas import MatchedOrderLine, MenuCatalogItem, OvenSlotCheckResult
from src.engine.display import format_date_display
from src.engine.menu_matcher import ARABIC_DIGITS, normalize_arabic

WEEKDAY_MAP: dict[str, int] = {
    "الاثنين": 0,
    "الثلاثاء": 1,
    "الاربعاء": 2,
    "الخميس": 3,
    "الجمعه": 4,
    "السبت": 5,
    "الاحد": 6,
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# Longest/multi-word Arabic & English month names mapped to 1..12.
# Keys are stored in normalized Arabic (no hamza/diacritics, ة->ه) or lowercase English.
AR_MONTH_MAP: dict[str, int] = {
    "كانون الثاني": 1,
    "كانون ثاني": 1,
    "يناير": 1,
    "شباط": 2,
    "فبراير": 2,
    "اذار": 3,
    "مارس": 3,
    "نيسان": 4,
    "ابريل": 4,
    "ايار": 5,
    "مايو": 5,
    "حزيران": 6,
    "يونيو": 6,
    "يونيه": 6,
    "تموز": 7,
    "يوليو": 7,
    "يوليه": 7,
    "اب": 8,
    "اغسطس": 8,
    "ايلول": 9,
    "سبتمبر": 9,
    "تشرين الاول": 10,
    "تشرين اول": 10,
    "اكتوبر": 10,
    "تشرين الثاني": 11,
    "تشرين ثاني": 11,
    "نوفمبر": 11,
    "كانون الاول": 12,
    "كانون اول": 12,
    "ديسمبر": 12,
}

EN_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sept": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_AR_MONTH_ALT = "|".join(
    re.escape(k) for k in sorted(AR_MONTH_MAP, key=len, reverse=True)
)
_EN_MONTH_ALT = "|".join(
    re.escape(k) for k in sorted(EN_MONTH_MAP, key=len, reverse=True)
)

# Precompiled shared regexes used by both OvenScheduler and System2Extractor
ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
AR_DAY_MONTH_RE = re.compile(
    rf"(?:^|\s)(?:(?:يوم|تاريخ|بتاريخ|في)\s+)?(\d{{1,2}})\s+(?:من\s+)?({_AR_MONTH_ALT})(?:\s+(\d{{4}}))?(?=\s|$)"
)
EN_DAY_MONTH_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s*[-,\s]\s*(?:of\s+)?({_EN_MONTH_ALT})\b(?:\s*[-,\s]\s*(\d{{2,4}}))?",
    re.IGNORECASE,
)
EN_MONTH_DAY_RE = re.compile(
    rf"\b({_EN_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,\s*|\s+)?(\d{{4}})?\b",
    re.IGNORECASE,
)
NUMERIC_DMY_RE = re.compile(
    r"(?:^|[\s،,:\-])(\d{1,2})[/\-](\d{1,2})(?:[/\-](\d{2,4}))?(?=$|[\s،,.\-!؟?])"
)
NUMERIC_DOT_DMY_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
DAY_OF_MONTH_RE = re.compile(
    r"(?:(?:يوم|تاريخ|بتاريخ)\s*(\d{1,2})(?!\S)|(?<!\S)(\d{1,2})\s+(?:الشهر|من\s+الشهر|بالشهر))"
)

REL_TIME_AR_RE = re.compile(
    r"(?:بعد|خلال)\s*(?:(ساعتين)|(ساعه)|(نص\s*ساعه|نصف\s*ساعه)|(\d+(?:\.\d+)?)\s*(?:ساعه|ساعات)|(\d+)\s*(?:دقيقه|دقائق))"
)
REL_TIME_EN_RE = re.compile(
    r"\bin\s+(?:(an?|one)|(two)|(\d+(?:\.\d+)?)\s+hours?|(\d+)\s+(?:min|mins|minutes?))\b"
    r"|\bin\s+(an?|one|two)\s+hours?\b",
    re.IGNORECASE,
)
REL_DAYS_AR_RE = re.compile(
    r"(?:بعد|خلال)\s*(?:(يومين)|(\d+)\s*(?:يوم|ايام))"
)
REL_DAYS_EN_RE = re.compile(
    r"\bin\s+(?:(two)|(\d+))\s+days?\b",
    re.IGNORECASE,
)

_NON_DATE_UNIT_FOLLOW_RE = re.compile(
    r"^\s*(?:كيلو|كغ|kg|kilo|ساعه|ساعة|ساعات|دقيقه|دقيقة|دقائق|شخص|اشخاص|نفر|د\.أ|دينار|jod|jd|صينيه|صينية|كيكه|كيكة|قطعه|قطعة|قطع|بوكس|box|boxes|tray|trays|pcs|pieces?|hours?|hrs?|mins?|minutes?)",
    re.IGNORECASE,
)
_PHONE_IN_DATE_RE = re.compile(r"(?:\+?962[\s\-]?7[789][\s\-]?\d{3}[\s\-]?\d{4}|\b07[789][\s\-]?\d{3}[\s\-]?\d{4}\b)")

_GREETING_TIME_STRIP_RE = re.compile(
    r"(?:صباح\s+الخير|صباح\s+النور|صباحو|يسعد\s+صباحك|مساء\s+الخير|مسا\s+الخير|يسعد\s+مساك|"
    r"\bgood\s+(?:morning|afternoon|evening)\b)",
    re.IGNORECASE,
)

OPERATING_SLOT_HOURS = [8, 10, 12, 14, 16, 18]  # 2-hour windows: 08-10 .. 18-20
OPERATING_START_HOUR = 8
OPERATING_END_HOUR = 20
MAX_FUTURE_DAYS = 180

DateTimeErrorCode = Literal[
    "missing_date",
    "unparsed_date",
    "unparsed_time",
    "invalid_date",
    "invalid_time",
    "outside_operating_hours",
    "past_date",
    "past_time",
    "too_far_future",
]


class DateTimeValidationResult(BaseModel):
    """Structured deterministic parse & logical validation output for date/time inputs."""

    valid: bool
    error_code: DateTimeErrorCode | None = None
    date_resolved: str | None = None
    customer_requested_at: str | None = None
    slot_start: str | None = None
    slot_end: str | None = None
    has_explicit_time: bool = False
    is_relative_time: bool = False
    reason_ar: str | None = None
    reason_en: str | None = None


@dataclass(frozen=True)
class _ParsedDate:
    value: date | None
    matched: bool
    explicit_year: bool = False
    invalid_calendar: bool = False
    is_immediate_now: bool = False


@dataclass(frozen=True)
class _ParsedTime:
    hour: int
    minute: int
    matched: bool
    has_explicit_time: bool
    is_relative: bool = False
    relative_hours: float | None = None
    invalid_clock: bool = False


_NEAREST_SLOT_MARKERS = (
    "اي وقت فاضي",
    "أي وقت فاضي",
    "اقرب وقت",
    "أقرب وقت",
    "اقرب موعد",
    "أقرب موعد",
    "غير الوقت",
    "غير الموعد",
    "مواعيد متاحه",
    "مواعيد متاحة",
    "المواعيد المتاحه",
    "المواعيد المتاحة",
    "امتي فاضي",
    "امتى فاضي",
    "متي فاضي",
    "متى فاضي",
    "موعد ثاني",
    "موعد تاني",
    "وقت ثاني",
    "وقت تاني",
    "وقت فاضي",
    "اقرب فرصه",
    "nearest slot",
    "next available",
    "any free slot",
    "available slots",
    "earliest slot",
    "another time",
    "other time",
)


def is_nearest_slot_request(text: str) -> bool:
    """True when the customer asks for the nearest/any available oven slot."""
    raw = (text or "").strip()
    if not raw:
        return False
    norm = normalize_arabic(raw)
    low = raw.lower()
    return any(normalize_arabic(m) in norm or m in low for m in _NEAREST_SLOT_MARKERS)


def _infer_year_for_month_day(
    month: int,
    day: int,
    *,
    explicit_year: int | None,
    now_date: date,
) -> tuple[date | None, bool]:
    """Resolve (year, month, day) safely; roll year forward only across Dec->Jan wrap."""
    if explicit_year is not None:
        if explicit_year < 1900 or explicit_year > 2100:
            return None, True
        try:
            return date(explicit_year, month, day), False
        except ValueError:
            return None, True

    try:
        cand = date(now_date.year, month, day)
    except ValueError:
        # e.g., Feb 29 requested in late non-leap year for upcoming leap Feb
        if month == 2 and day == 29 and now_date.month >= 10:
            try:
                return date(now_date.year + 1, month, day), False
            except ValueError:
                return None, True
        return None, True

    # Only roll forward across a natural year-end wrap (ordering in Oct-Dec for Jan-Mar).
    # Recent past dates like Dec 10 when today is Dec 14 stay in `now_date.year` so they
    # are caught by past-date validation rather than silently jumping 12 months ahead.
    if cand < now_date and now_date.month >= 10 and month <= 3:
        try:
            return date(now_date.year + 1, month, day), False
        except ValueError:
            return None, True
    return cand, False


def _last_match(pattern: re.Pattern[str], text: str) -> re.Match[str] | None:
    matches = list(pattern.finditer(text))
    return matches[-1] if matches else None


def extract_date_from_text(norm_text: str, raw_text: str) -> str | None:
    """Extract the most specific / latest date expression from raw + normalized text."""
    raw_digits = _PHONE_IN_DATE_RE.sub(" ", (raw_text or "").translate(ARABIC_DIGITS))
    norm = normalize_arabic(raw_digits) if raw_digits != (raw_text or "") else (norm_text or normalize_arabic(raw_digits))
    low = raw_digits.lower()

    # 1. ISO YYYY-MM-DD / YYYY/MM/DD
    iso_m = _last_match(ISO_DATE_RE, raw_digits)
    if iso_m:
        return iso_m.group(0)

    # 2. Month name + day (Arabic Levantine/MSA or English) - prefer latest explicit mention
    ar_m = _last_match(AR_DAY_MONTH_RE, f" {norm} ")
    if ar_m:
        parts = [ar_m.group(1), ar_m.group(2)]
        if ar_m.group(3):
            parts.append(ar_m.group(3))
        return " ".join(parts)

    en_dm = _last_match(EN_DAY_MONTH_RE, raw_digits)
    en_md = _last_match(EN_MONTH_DAY_RE, raw_digits)
    if en_dm and (not en_md or en_dm.end() >= en_md.end()):
        return en_dm.group(0).strip(" ,-")
    if en_md:
        return en_md.group(0).strip(" ,-")

    # 3. Numeric DD.MM.YYYY or DD/MM[/YYYY] (avoiding fractions before food units)
    dot_m = _last_match(NUMERIC_DOT_DMY_RE, raw_digits)
    if dot_m:
        return dot_m.group(0)

    for m in reversed(list(NUMERIC_DMY_RE.finditer(raw_digits))):
        tail = raw_digits[m.end() :]
        if not m.group(3) and _NON_DATE_UNIT_FOLLOW_RE.match(tail):
            continue
        return m.group(0).strip(" ،,:-")

    # 4. Day-of-month ("يوم 25", "25 الشهر")
    dom_m = _last_match(DAY_OF_MONTH_RE, norm)
    if dom_m:
        return dom_m.group(0).strip()

    # 5. Relative day count ("بعد يومين", "لبعد يومين", "بعد 3 أيام", "in 3 days")
    rel_days_ar = _last_match(REL_DAYS_AR_RE, re.sub(r"(?<![\w\u0600-\u06FF])[ولب](?=بعد\s)", "", norm))
    if rel_days_ar:
        return rel_days_ar.group(0).strip()
    rel_days_en = _last_match(REL_DAYS_EN_RE, low)
    if rel_days_en:
        return rel_days_en.group(0).strip()

    # 6. Relative hours ("بعد ساعة", "in 1 hour") -> implies today
    if REL_TIME_AR_RE.search(norm) or REL_TIME_EN_RE.search(low):
        return "اليوم"

    # 7. Colloquial / relative date keywords (latest occurrence wins for self-corrections)
    # Tuples of (pattern_token, canonical_date_token). Arabic tokens accept common proclitics (ل/ب/و/ف).
    rel_tokens: list[tuple[str, str]] = [
        ("اول امبارح", "اول امبارح"),
        ("اول امس", "اول امس"),
        ("امبارح", "امبارح"),
        ("امس", "امس"),
        ("البارحه", "البارحه"),
        ("day before yesterday", "day before yesterday"),
        ("yesterday", "yesterday"),
        ("بعد بكرا", "بعد بكرا"),
        ("بعد بكره", "بعد بكره"),
        ("بعد غد", "بعد غد"),
        ("day after tomorrow", "day after tomorrow"),
        ("الاسبوع الجاي", "الاسبوع الجاي"),
        ("الاسبوع القادم", "الاسبوع القادم"),
        ("بعد اسبوع", "بعد اسبوع"),
        ("next week", "next week"),
        ("الاسبوع الماضي", "الاسبوع الماضي"),
        ("الاسبوع اللي فات", "الاسبوع اللي فات"),
        ("last week", "last week"),
        ("بكرا", "بكرا"),
        ("بكره", "بكره"),
        ("غدا", "غدا"),
        ("لغد", "غدا"),
        ("لليوم", "اليوم"),
        ("اليوم", "اليوم"),
        ("النهارده", "النهارده"),
        ("bukra", "bukra"),
        ("tomorrow", "tomorrow"),
        ("today", "today"),
    ]
    best_pos = -1
    best_tok: str | None = None
    for tok, canon in rel_tokens:
        is_ar_tok = bool(re.match(r"[\u0600-\u06FF]", tok))
        prefix = r"(?:[ولبف])?" if is_ar_tok else ""
        pat = re.compile(rf"(?<![\w\u0600-\u06FF]){prefix}{re.escape(tok)}(?![\w\u0600-\u06FF])")
        target = norm if is_ar_tok else low
        for m in pat.finditer(target):
            if m.start() >= best_pos:
                best_pos = m.start()
                best_tok = canon
    if best_tok:
        return best_tok

    # 8. Weekday names
    ar_wd_keys = [k for k in WEEKDAY_MAP if re.match(r"[\u0600-\u06FF]", k)]
    en_wd_keys = [k for k in WEEKDAY_MAP if not re.match(r"[\u0600-\u06FF]", k)]
    ar_wd_pat = re.compile(
        r"(?:(?:يوم|الجاي|الجايه)\s+)*(?<![\w\u0600-\u06FF])(?:[ولب])?("
        + "|".join(re.escape(k) for k in ar_wd_keys)
        + r")(?![\w\u0600-\u06FF])(?:\s+(?:الجاي|الجايه|القادم|القادمه))?"
    )
    en_wd_pat = re.compile(
        r"(?:(?:next|this)\s+)*\b("
        + "|".join(re.escape(k) for k in en_wd_keys)
        + r")\b",
        re.IGNORECASE,
    )
    m_wd = _last_match(ar_wd_pat, norm) or _last_match(en_wd_pat, low)
    if m_wd:
        return m_wd.group(1).lower()

    # 9. Immediate ("هلا", "فورا", "الان", "now")
    for imm in ("فورا", "حالا", "هلا", "هلق", "الان", "right now", "asap", "now"):
        is_ar_imm = bool(re.match(r"[\u0600-\u06FF]", imm))
        prefix = r"(?:[وف])?" if is_ar_imm else ""
        pat = re.compile(rf"(?<![\w\u0600-\u06FF]){prefix}{re.escape(imm)}(?![\w\u0600-\u06FF])")
        if pat.search(norm if is_ar_imm else low):
            return imm
    return None


def extract_time_from_text(norm_text: str, raw_text: str) -> str | None:
    """Extract the latest clock or relative time expression without losing ':MM' minutes."""
    raw_digits = (raw_text or "").translate(ARABIC_DIGITS)
    cleaned_raw = _GREETING_TIME_STRIP_RE.sub(" ", raw_digits)
    cleaned_norm = normalize_arabic(cleaned_raw)
    cleaned_low = cleaned_raw.lower()

    rel_ar = _last_match(REL_TIME_AR_RE, cleaned_norm)
    if rel_ar:
        return rel_ar.group(0).strip()
    rel_en = _last_match(REL_TIME_EN_RE, cleaned_low)
    if rel_en:
        return rel_en.group(0).strip()

    period_ar = r"(?:العصر|عصر|الصبح|صباحا|صباحاً|مساء|مساءً|المسا|مسا|الظهر|بعد\s+الظهر|الفجر|بليل|بالليل|ليل)"
    period_en = r"(?:am|pm)"

    # Explicit HH:MM (preserve colon and minutes!)
    clock_patterns = (
        rf"(?:الساعة|الساعه|ساعة|ساعه|at)?\s*\b\d{{1,2}}:\d{{2}}\s*(?:{period_ar}|{period_en})?\b",
        rf"(?:الساعة|الساعه|ساعة|ساعه|at)\s*\d{{1,2}}(?:\s+(?:ونص|ونصف|وربع|الا\s+ربع|إلا\s+ربع))?(?:\s*{period_ar}|\s*{period_en})?",
        rf"\b\d{{1,2}}(?::\d{{2}})?\s*(?:ونص|ونصف|وربع|الا\s+ربع|إلا\s+ربع)?\s*(?:{period_ar}|{period_en})\b",
    )
    best_match: tuple[int, str] | None = None
    for clk_pat in clock_patterns:
        for m in re.finditer(clk_pat, cleaned_raw, re.IGNORECASE):
            cand = m.group(0).strip()
            if not cand:
                continue
            if best_match is None or m.end() > best_match[0]:
                best_match = (m.end(), cand)
    if best_match:
        return best_match[1]

    # Standalone period tokens (only outside greetings)
    for token in (
        "بعد الظهر",
        "الصبح",
        "صباحا",
        "الظهر",
        "العصر",
        "المسا",
        "مساء",
        "الفجر",
        "al3aser",
        "morning",
        "noon",
        "afternoon",
        "evening",
    ):
        tok_re = re.compile(rf"(?<![\w\u0600-\u06FF]){re.escape(token)}(?![\w\u0600-\u06FF])")
        if tok_re.search(cleaned_norm) or tok_re.search(cleaned_low):
            return token

    for imm in ("فورا", "حالا", "هلا", "هلق", "الان", "right now", "asap", "now"):
        imm_re = re.compile(rf"(?<![\w\u0600-\u06FF]){re.escape(imm)}(?![\w\u0600-\u06FF])")
        if imm_re.search(cleaned_norm) or imm_re.search(cleaned_low):
            return imm
    return None


def strip_date_time_spans(norm_or_raw: str) -> str:
    """Remove date and time expressions from text so day/hour numbers never leak as item quantities."""
    s = (norm_or_raw or "").translate(ARABIC_DIGITS)
    s = ISO_DATE_RE.sub(" ", s)
    s = NUMERIC_DOT_DMY_RE.sub(" ", s)
    s = EN_DAY_MONTH_RE.sub(" ", s)
    s = EN_MONTH_DAY_RE.sub(" ", s)
    # Match Arabic month expressions in normalized form too
    s = re.sub(
        rf"(?<!\d)\d{{1,2}}\s+(?:من\s+)?(?:{_AR_MONTH_ALT})(?:\s+\d{{4}})?\b",
        " ",
        s,
    )
    # Also match pre-normalization Arabic months with hamza/ta-marbuta
    s = re.sub(
        r"(?<!\d)\d{1,2}\s+(?:من\s+)?(?:كانون\s+(?:الأول|الاول|الثاني|أول|اول|ثاني)|تشرين\s+(?:الأول|الاول|الثاني|أول|اول|ثاني)|شباط|آذار|اذار|نيسان|أيار|ايار|حزيران|تموز|آب|اب|أيلول|ايلول|يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يونيه|يوليو|يوليه|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر)(?:\s+\d{4})?",
        " ",
        s,
    )
    s = NUMERIC_DMY_RE.sub(" ", s)
    s = DAY_OF_MONTH_RE.sub(" ", s)
    s = REL_DAYS_AR_RE.sub(" ", s)
    s = REL_DAYS_EN_RE.sub(" ", s)
    s = REL_TIME_AR_RE.sub(" ", s)
    s = REL_TIME_EN_RE.sub(" ", s)
    return s


class OvenScheduler:
    """Pure-Python oven capacity, lead-time, and logical calendar validator in Asia/Amman timezone."""

    def __init__(
        self,
        timezone_name: str = "Asia/Amman",
        max_oven_units_per_slot: int = 6,
    ) -> None:
        self.tz = self._resolve_tz(timezone_name)
        self.max_oven_units = max_oven_units_per_slot

    @staticmethod
    def _resolve_tz(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return timezone(timedelta(hours=3), name="Asia/Amman")

    def current_time(self, reference_now: datetime | None = None) -> datetime:
        """Return timezone-aware current timestamp."""
        if reference_now is None:
            return datetime.now(self.tz)
        if reference_now.tzinfo is None:
            return reference_now.replace(tzinfo=self.tz)
        return reference_now.astimezone(self.tz)

    def _parse_date_part(self, date_raw: str | None, now: datetime) -> _ParsedDate:
        if not date_raw or not date_raw.strip():
            return _ParsedDate(value=None, matched=False)

        raw_digits = date_raw.translate(ARABIC_DIGITS).strip()
        date_norm = normalize_arabic(raw_digits)
        low = raw_digits.lower()

        # 1. ISO YYYY-MM-DD / YYYY/MM/DD
        iso_m = ISO_DATE_RE.search(raw_digits)
        if iso_m:
            y, m, d = int(iso_m.group(1)), int(iso_m.group(2)), int(iso_m.group(3))
            try:
                return _ParsedDate(value=date(y, m, d), matched=True, explicit_year=True)
            except ValueError:
                return _ParsedDate(value=None, matched=True, explicit_year=True, invalid_calendar=True)

        # 2. Arabic Day + Month [+ Year]
        ar_m = AR_DAY_MONTH_RE.search(f" {date_norm} ")
        if ar_m:
            day = int(ar_m.group(1))
            month = AR_MONTH_MAP[ar_m.group(2)]
            exp_year = int(ar_m.group(3)) if ar_m.group(3) else None
            resolved, bad_cal = _infer_year_for_month_day(
                month, day, explicit_year=exp_year, now_date=now.date()
            )
            return _ParsedDate(
                value=resolved,
                matched=True,
                explicit_year=exp_year is not None,
                invalid_calendar=bad_cal,
            )

        # 3. English Day+Month or Month+Day
        en_dm = EN_DAY_MONTH_RE.search(raw_digits)
        if en_dm:
            day = int(en_dm.group(1))
            month = EN_MONTH_MAP[en_dm.group(2).lower()]
            y_str = en_dm.group(3)
            exp_year = (2000 + int(y_str)) if (y_str and len(y_str) == 2) else (int(y_str) if y_str else None)
            resolved, bad_cal = _infer_year_for_month_day(
                month, day, explicit_year=exp_year, now_date=now.date()
            )
            return _ParsedDate(
                value=resolved,
                matched=True,
                explicit_year=exp_year is not None,
                invalid_calendar=bad_cal,
            )

        en_md = EN_MONTH_DAY_RE.search(raw_digits)
        if en_md:
            month = EN_MONTH_MAP[en_md.group(1).lower()]
            day = int(en_md.group(2))
            exp_year = int(en_md.group(3)) if en_md.group(3) else None
            resolved, bad_cal = _infer_year_for_month_day(
                month, day, explicit_year=exp_year, now_date=now.date()
            )
            return _ParsedDate(
                value=resolved,
                matched=True,
                explicit_year=exp_year is not None,
                invalid_calendar=bad_cal,
            )

        # 4. Numeric DD.MM.YYYY or DD/MM[/YYYY]
        dot_m = NUMERIC_DOT_DMY_RE.search(raw_digits)
        if dot_m:
            d, m, y = int(dot_m.group(1)), int(dot_m.group(2)), int(dot_m.group(3))
            try:
                return _ParsedDate(value=date(y, m, d), matched=True, explicit_year=True)
            except ValueError:
                return _ParsedDate(value=None, matched=True, explicit_year=True, invalid_calendar=True)

        dmy_m = NUMERIC_DMY_RE.search(raw_digits)
        if dmy_m:
            first, second = int(dmy_m.group(1)), int(dmy_m.group(2))
            y_str = dmy_m.group(3)
            exp_year = (2000 + int(y_str)) if (y_str and len(y_str) == 2) else (int(y_str) if y_str else None)
            # Jordan standard is DD/MM; if second > 12 and first <= 12 (e.g. 12/25), treat as MM/DD
            if second > 12 and 1 <= first <= 12:
                month, day = first, second
            else:
                day, month = first, second
            if not (1 <= month <= 12 and 1 <= day <= 31):
                return _ParsedDate(value=None, matched=True, invalid_calendar=True)
            resolved, bad_cal = _infer_year_for_month_day(
                month, day, explicit_year=exp_year, now_date=now.date()
            )
            return _ParsedDate(
                value=resolved,
                matched=True,
                explicit_year=exp_year is not None,
                invalid_calendar=bad_cal,
            )

        # 5. Day of month ("يوم 25", "25 الشهر")
        dom_m = DAY_OF_MONTH_RE.search(date_norm)
        if dom_m:
            day = int(dom_m.group(1) or dom_m.group(2))
            if not (1 <= day <= 31):
                return _ParsedDate(value=None, matched=True, invalid_calendar=True)
            try:
                return _ParsedDate(value=date(now.year, now.month, day), matched=True)
            except ValueError:
                return _ParsedDate(value=None, matched=True, invalid_calendar=True)

        # 6. Past relative keywords (explicitly caught rather than defaulting to tomorrow!)
        if any(p in date_norm or p in low for p in ("اول امبارح", "اول امس", "day before yesterday")):
            return _ParsedDate(value=(now - timedelta(days=2)).date(), matched=True)
        if any(p in date_norm or p in low for p in ("امبارح", "امس", "البارحه", "yesterday")):
            return _ParsedDate(value=(now - timedelta(days=1)).date(), matched=True)
        if any(p in date_norm or p in low for p in ("الاسبوع الماضي", "الاسبوع اللي فات", "last week")):
            return _ParsedDate(value=(now - timedelta(days=7)).date(), matched=True)

        # 7. Future relative day count ("بعد يومين", "بعد 3 أيام", "in 3 days")
        rel_ar_d = REL_DAYS_AR_RE.search(date_norm)
        if rel_ar_d:
            days = 2 if rel_ar_d.group(1) else int(rel_ar_d.group(2))
            if days > 3650:
                return _ParsedDate(value=None, matched=True, invalid_calendar=True)
            return _ParsedDate(value=(now + timedelta(days=days)).date(), matched=True)
        rel_en_d = REL_DAYS_EN_RE.search(low)
        if rel_en_d:
            days = 2 if rel_en_d.group(1) else int(rel_en_d.group(2))
            if days > 3650:
                return _ParsedDate(value=None, matched=True, invalid_calendar=True)
            return _ParsedDate(value=(now + timedelta(days=days)).date(), matched=True)

        # 8. Named relative days
        if any(p in date_norm or p in low for p in ("بعد بكرا", "بعد بكره", "بعد غد", "day after tomorrow")):
            return _ParsedDate(value=(now + timedelta(days=2)).date(), matched=True)
        if any(p in date_norm or p in low for p in ("بكرا", "بكره", "غدا", "لغد", "tomorrow", "bukra")):
            return _ParsedDate(value=(now + timedelta(days=1)).date(), matched=True)
        if any(p in date_norm or p in low for p in ("اليوم", "لليوم", "النهارده", "today")):
            return _ParsedDate(value=now.date(), matched=True)
        if any(
            re.search(rf"(?<![\w\u0600-\u06FF]){re.escape(imm)}(?![\w\u0600-\u06FF])", src)
            for imm in ("فورا", "حالا", "هلا", "هلق", "الان", "right now", "asap", "now")
            for src in (date_norm, low)
        ):
            return _ParsedDate(value=now.date(), matched=True, is_immediate_now=True)

        # 9. Weekdays (check before "next week" so "الاسبوع الجاي الخميس" gets Thursday!)
        for day_name, weekday_idx in WEEKDAY_MAP.items():
            if day_name in date_norm or day_name in low:
                days_ahead = (weekday_idx - now.weekday()) % 7
                if days_ahead == 0:
                    days_ahead = 7
                return _ParsedDate(value=(now + timedelta(days=days_ahead)).date(), matched=True)

        if any(p in date_norm or p in low for p in ("الاسبوع الجاي", "الاسبوع القادم", "بعد اسبوع", "next week")):
            return _ParsedDate(value=(now + timedelta(days=7)).date(), matched=True)

        return _ParsedDate(value=None, matched=False)

    def _parse_time_part(
        self,
        date_raw: str | None,
        time_raw: str | None,
        now: datetime,
    ) -> _ParsedTime:
        raw_date_digits = (date_raw or "").translate(ARABIC_DIGITS)
        raw_time_digits = (time_raw or "").translate(ARABIC_DIGITS)
        date_norm = normalize_arabic(raw_date_digits)
        time_norm = normalize_arabic(raw_time_digits)

        combined_time = f"{date_norm} {time_norm}".strip()
        combined_raw = f"{raw_date_digits} {raw_time_digits}".strip()
        combined_raw_low = combined_raw.lower()

        # 1. Relative hours / minutes ("بعد ساعة", "بعد 30 دقيقة", "in 2 hours")
        rel_hours: float | None = None
        rel_ar = REL_TIME_AR_RE.search(combined_time)
        if rel_ar:
            if rel_ar.group(1):
                rel_hours = 2.0
            elif rel_ar.group(2):
                rel_hours = 1.0
            elif rel_ar.group(3):
                rel_hours = 0.5
            elif rel_ar.group(4):
                rel_hours = float(rel_ar.group(4))
            elif rel_ar.group(5):
                rel_hours = float(rel_ar.group(5)) / 60.0
        else:
            rel_en = REL_TIME_EN_RE.search(combined_raw_low)
            if rel_en:
                if rel_en.group(1) or rel_en.group(5):
                    rel_hours = 1.0
                elif rel_en.group(2) or rel_en.group(6):
                    rel_hours = 2.0
                elif rel_en.group(3):
                    rel_hours = float(rel_en.group(3))
                elif rel_en.group(4):
                    rel_hours = float(rel_en.group(4)) / 60.0

        if rel_hours is not None:
            dt = (now + timedelta(hours=rel_hours)).replace(second=0, microsecond=0)
            return _ParsedTime(
                hour=dt.hour,
                minute=dt.minute,
                matched=True,
                has_explicit_time=True,
                is_relative=True,
                relative_hours=rel_hours,
            )

        if not (time_raw or "").strip():
            # Check immediate keywords inside date_raw ("هلا", "now")
            if any(
                re.search(rf"(?<![\w\u0600-\u06FF]){re.escape(imm)}(?![\w\u0600-\u06FF])", src)
                for imm in ("فورا", "حالا", "هلا", "هلق", "الان", "right now", "asap", "now")
                for src in (date_norm, raw_date_digits.lower())
            ):
                return _ParsedTime(
                    hour=now.hour,
                    minute=now.minute,
                    matched=True,
                    has_explicit_time=True,
                    is_relative=True,
                    relative_hours=0.0,
                )
            return _ParsedTime(hour=16, minute=0, matched=False, has_explicit_time=False)

        # Immediate keywords inside time_raw
        if any(
            re.search(rf"(?<![\w\u0600-\u06FF]){re.escape(imm)}(?![\w\u0600-\u06FF])", src)
            for imm in ("فورا", "حالا", "هلا", "هلق", "الان", "right now", "asap", "now")
            for src in (time_norm, raw_time_digits.lower())
        ):
            return _ParsedTime(
                hour=now.hour,
                minute=now.minute,
                matched=True,
                has_explicit_time=True,
                is_relative=True,
                relative_hours=0.0,
            )

        time_src = raw_time_digits
        time_src_low = time_src.lower()
        is_explicit_am = any(
            m in time_norm or m in time_src_low
            for m in ("صباح", "الصبح", "فجر", "الفجر", "morning", " am")
        ) or bool(re.search(r"\d\s*am\b", time_src_low))
        is_explicit_pm = any(
            m in time_norm or m in time_src_low
            for m in ("العصر", "عصر", "مسا", "المسا", "مساء", "بعد الظهر", "ليل", "بليل", "بالليل", " pm")
        ) or bool(re.search(r"\d\s*pm\b", time_src_low))

        # Match explicit HH:MM or standalone hour in time_raw (supports compact forms like "5pm", "5:30pm")
        hour_match = re.search(
            r"(?<![A-Za-z\d:])(\d{1,2})(?::(\d{2}))?(?=\s*(?:am|pm)\b|(?![\w\d]))",
            time_src,
            re.IGNORECASE,
        )
        if hour_match:
            parsed_hour = int(hour_match.group(1))
            parsed_min = int(hour_match.group(2) or 0)

            # Handle Arabic fractional minutes ("ونص", "وربع", "الا ربع") when :MM omitted
            if hour_match.group(2) is None:
                if "الا ربع" in time_norm or "إلا ربع" in time_norm:
                    parsed_hour -= 1
                    parsed_min = 45
                elif "الا ثلث" in time_norm or "إلا ثلث" in time_norm:
                    parsed_hour -= 1
                    parsed_min = 40
                elif "ونص" in time_norm or "ونصف" in time_norm:
                    parsed_min = 30
                elif "وربع" in time_norm:
                    parsed_min = 15
                elif "وثلث" in time_norm or "وتلت" in time_norm:
                    parsed_min = 20

            if parsed_hour < 0 or parsed_hour > 23 or parsed_min < 0 or parsed_min > 59:
                return _ParsedTime(
                    hour=parsed_hour,
                    minute=parsed_min,
                    matched=True,
                    has_explicit_time=True,
                    invalid_clock=True,
                )

            if is_explicit_am:
                if parsed_hour == 12:
                    parsed_hour = 0
            elif is_explicit_pm:
                if 1 <= parsed_hour <= 11:
                    parsed_hour += 12
            elif 1 <= parsed_hour <= 7:
                # Unqualified 1..7 in Jordanian bakery orders implies afternoon/evening (13:00..19:00)
                parsed_hour += 12

            return _ParsedTime(
                hour=parsed_hour,
                minute=parsed_min,
                matched=True,
                has_explicit_time=True,
            )

        if "الصبح" in time_norm or "صباح" in time_norm or "morning" in time_src_low:
            return _ParsedTime(hour=10, minute=0, matched=True, has_explicit_time=False)
        if "الظهر" in time_norm or "noon" in time_src_low:
            return _ParsedTime(hour=12, minute=0, matched=True, has_explicit_time=False)
        if "بعد الظهر" in time_norm:
            return _ParsedTime(hour=14, minute=0, matched=True, has_explicit_time=False)
        if "العصر" in time_norm or "عصر" in time_norm or "afternoon" in time_src_low or "al3aser" in time_src_low:
            return _ParsedTime(hour=16, minute=0, matched=True, has_explicit_time=False)
        if any(w in time_norm or w in time_src_low for w in ("المسا", "مساء", "مسا", "ليل", "evening")):
            return _ParsedTime(hour=18, minute=0, matched=True, has_explicit_time=False)
        if "الفجر" in time_norm or "فجر" in time_norm or "dawn" in time_src_low:
            return _ParsedTime(hour=5, minute=0, matched=True, has_explicit_time=True)

        return _ParsedTime(hour=16, minute=0, matched=False, has_explicit_time=False)

    @staticmethod
    def _map_to_operating_slot(hour: int, minute: int) -> int:
        decimal = hour + (minute / 60.0)
        for slot_h in OPERATING_SLOT_HOURS:
            if slot_h <= decimal < slot_h + 2:
                return slot_h
        if decimal == 20.0:
            return 18
        return min(OPERATING_SLOT_HOURS, key=lambda h: abs(h - decimal))

    def validate_datetime(
        self,
        date_raw: str | None,
        time_raw: str | None,
        reference_now: datetime | None = None,
    ) -> DateTimeValidationResult:
        """Parse and validate customer date & time logically (past, calendar, operating hours, horizon)."""
        now = self.current_time(reference_now)
        p_time = self._parse_time_part(date_raw=date_raw, time_raw=time_raw, now=now)

        if p_time.is_relative:
            rel_h = p_time.relative_hours or 0.0
            cust_dt = (now + timedelta(hours=rel_h)).replace(second=0, microsecond=0)
            slot_end = cust_dt + timedelta(hours=2)
            return DateTimeValidationResult(
                valid=True,
                date_resolved=cust_dt.date().isoformat(),
                customer_requested_at=cust_dt.isoformat(),
                slot_start=cust_dt.isoformat(),
                slot_end=slot_end.isoformat(),
                has_explicit_time=True,
                is_relative_time=True,
            )

        p_date = self._parse_date_part(date_raw, now)
        if (date_raw or "").strip():
            if p_date.invalid_calendar:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="invalid_date",
                    reason_ar=f"التاريخ «{date_raw}» غير صحيح في التقويم. ممكن تكتب تاريخ صحيح (مثلاً: 25 كانون الأول أو بكرا)؟",
                    reason_en=f'The date "{date_raw}" is not a valid calendar date. Please provide a valid date (e.g., 25 December or tomorrow).',
                )
            if not p_date.matched or p_date.value is None:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="unparsed_date",
                    reason_ar=f"ما قدرت أفهم التاريخ «{date_raw}» بوضوح. ممكن تحدد اليوم والتاريخ (مثلاً: بكرا، الخميس، أو 25 كانون الأول)؟",
                    reason_en=f'I could not understand the date "{date_raw}". Please specify a clear date (e.g., tomorrow, Friday, or 25 December).',
                )
        elif (time_raw or "").strip():
            if p_time.invalid_clock:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="invalid_time",
                    reason_ar=f"الوقت «{time_raw}» غير صحيح. ساعات العمل عندنا من 08:00 صباحاً حتى 20:00 مساءً — أي يوم وساعة بتناسبك؟",
                    reason_en=f'The time "{time_raw}" is invalid. Our hours are 08:00 to 20:00 — what valid date and time would you like?',
                )
            if not p_time.matched:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="unparsed_time",
                    reason_ar=f"ما قدرت أفهم الوقت «{time_raw}». ممكن تحدد اليوم والساعة بوضوح (مثلاً: بكرا الساعة 17:00)؟",
                    reason_en=f'I could not understand the time "{time_raw}". Could you specify both a clear day and hour (e.g., tomorrow at 17:00)?',
                )
            exact_decimal = p_time.hour + (p_time.minute / 60.0)
            if exact_decimal < OPERATING_START_HOUR or exact_decimal > OPERATING_END_HOUR:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="outside_operating_hours",
                    has_explicit_time=p_time.has_explicit_time,
                    reason_ar=(
                        f"الساعة {p_time.hour:02d}:{p_time.minute:02d} خارج ساعات عمل المخبز "
                        "(نعمل يومياً من 08:00 صباحاً حتى 20:00 مساءً). أي يوم وساعة ضمن الدوام بتناسبك؟"
                    ),
                    reason_en=(
                        f"{p_time.hour:02d}:{p_time.minute:02d} is outside our operating hours "
                        "(08:00 to 20:00). What date and time within working hours would you like?"
                    ),
                )
            return DateTimeValidationResult(
                valid=False,
                error_code="missing_date",
                has_explicit_time=p_time.has_explicit_time,
                reason_ar=f"تمام، سجّلت الساعة {p_time.hour:02d}:{p_time.minute:02d} — بأي يوم أو تاريخ بتحب تكون الطلبية جاهزة؟ (مثلاً: بكرا أو 25 كانون الأول)",
                reason_en=f"Got it ({p_time.hour:02d}:{p_time.minute:02d}) — which day or date would you like your order ready? (e.g., tomorrow or 25 December)",
            )
        else:
            return DateTimeValidationResult(
                valid=False,
                error_code="missing_date",
                reason_ar="أي يوم وساعة بتحب تكون الطلبية جاهزة؟",
                reason_en="What date and time would you like your order ready?",
            )

        target_date = p_date.value
        today_ar = format_date_display(now, lang="ar")
        today_en = format_date_display(now, lang="en")

        if target_date < now.date():
            req_ar = format_date_display(datetime(target_date.year, target_date.month, target_date.day, tzinfo=self.tz), lang="ar")
            req_en = format_date_display(datetime(target_date.year, target_date.month, target_date.day, tzinfo=self.tz), lang="en")
            return DateTimeValidationResult(
                valid=False,
                error_code="past_date",
                date_resolved=target_date.isoformat(),
                reason_ar=(
                    f"التاريخ المطلوب ({req_ar}) قديم وفات موعده — تاريخ اليوم هو {today_ar}. "
                    "أي يوم قادم بتحب تكون الطلبية جاهزة؟"
                ),
                reason_en=(
                    f"The requested date ({req_en}) is in the past — today is {today_en}. "
                    "What upcoming date would you like your order ready?"
                ),
            )

        if (target_date - now.date()).days > MAX_FUTURE_DAYS:
            req_ar = format_date_display(datetime(target_date.year, target_date.month, target_date.day, tzinfo=self.tz), lang="ar")
            req_en = format_date_display(datetime(target_date.year, target_date.month, target_date.day, tzinfo=self.tz), lang="en")
            return DateTimeValidationResult(
                valid=False,
                error_code="too_far_future",
                date_resolved=target_date.isoformat(),
                reason_ar=(
                    f"التاريخ المطلوب ({req_ar}) بعيد جداً (أكثر من 6 أشهر). "
                    "هل قصدت تاريخ أقرب؟ اكتب التاريخ الصحيح لو سمحت."
                ),
                reason_en=(
                    f"The requested date ({req_en}) is more than 6 months away. "
                    "Did you mean an earlier date? Please confirm the date you'd like."
                ),
            )

        if (time_raw or "").strip():
            if p_time.invalid_clock:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="invalid_time",
                    date_resolved=target_date.isoformat(),
                    reason_ar=(
                        f"الوقت «{time_raw}» غير صحيح. ساعات العمل عندنا من 08:00 صباحاً حتى 20:00 مساءً. "
                        "أي ساعة بتناسبك؟"
                    ),
                    reason_en=(
                        f'The time "{time_raw}" is not valid. Operating hours are 08:00 to 20:00. '
                        "What time works for you?"
                    ),
                )
            if not p_time.matched:
                return DateTimeValidationResult(
                    valid=False,
                    error_code="unparsed_time",
                    date_resolved=target_date.isoformat(),
                    reason_ar=(
                        f"ما قدرت أفهم الوقت «{time_raw}». ممكن تكتب الساعة بوضوح (مثلاً: الساعة 5 العصر أو 17:30)؟"
                    ),
                    reason_en=(
                        f'I could not understand the time "{time_raw}". Could you share the hour clearly (e.g., 5pm or 17:30)?'
                    ),
                )

        exact_decimal = p_time.hour + (p_time.minute / 60.0)
        if exact_decimal < OPERATING_START_HOUR or exact_decimal > OPERATING_END_HOUR:
            return DateTimeValidationResult(
                valid=False,
                error_code="outside_operating_hours",
                date_resolved=target_date.isoformat(),
                has_explicit_time=p_time.has_explicit_time,
                reason_ar=(
                    f"الساعة {p_time.hour:02d}:{p_time.minute:02d} خارج ساعات عمل المخبز "
                    "(نعمل يومياً من 08:00 صباحاً حتى 20:00 مساءً). أي ساعة ضمن ساعات العمل بتناسبك؟"
                ),
                reason_en=(
                    f"{p_time.hour:02d}:{p_time.minute:02d} is outside our operating hours "
                    "(08:00 to 20:00). What time within working hours works for you?"
                ),
            )

        customer_dt = datetime(
            target_date.year, target_date.month, target_date.day, p_time.hour, p_time.minute, tzinfo=self.tz
        )
        if target_date == now.date() and p_time.has_explicit_time and customer_dt < now:
            now_hhmm = now.strftime("%H:%M")
            return DateTimeValidationResult(
                valid=False,
                error_code="past_time",
                date_resolved=target_date.isoformat(),
                has_explicit_time=True,
                reason_ar=(
                    f"الساعة {p_time.hour:02d}:{p_time.minute:02d} اليوم قد مضت بالفعل (الوقت الآن {now_hhmm}). "
                    "بتحب موعد لاحق اليوم أو بكرا؟"
                ),
                reason_en=(
                    f"{p_time.hour:02d}:{p_time.minute:02d} today has already passed (current time is {now_hhmm}). "
                    "Would you like a later time today or tomorrow?"
                ),
            )

        slot_hour = self._map_to_operating_slot(p_time.hour, p_time.minute)
        slot_start = datetime(
            target_date.year, target_date.month, target_date.day, slot_hour, 0, tzinfo=self.tz
        )
        slot_end = slot_start + timedelta(hours=2)
        return DateTimeValidationResult(
            valid=True,
            date_resolved=target_date.isoformat(),
            customer_requested_at=customer_dt.isoformat(),
            slot_start=slot_start.isoformat(),
            slot_end=slot_end.isoformat(),
            has_explicit_time=p_time.has_explicit_time,
            is_relative_time=False,
        )

    def parse_requested_window(
        self,
        date_raw: str | None,
        time_raw: str | None,
        reference_now: datetime | None = None,
    ) -> tuple[datetime, datetime]:
        """Parse Arabic/English date & time expressions into a 2-hour oven window."""
        now = self.current_time(reference_now)
        res = self.validate_datetime(date_raw=date_raw, time_raw=time_raw, reference_now=now)
        if res.slot_start and res.slot_end:
            return (
                datetime.fromisoformat(res.slot_start),
                datetime.fromisoformat(res.slot_end),
            )

        p_date = self._parse_date_part(date_raw, now)
        p_time = self._parse_time_part(date_raw=date_raw, time_raw=time_raw, now=now)
        target_date = p_date.value or (now + timedelta(days=1)).date()
        slot_hour = (
            self._map_to_operating_slot(p_time.hour, p_time.minute)
            if p_time.matched and not p_time.invalid_clock
            else 16
        )
        slot_start = datetime(
            target_date.year, target_date.month, target_date.day, slot_hour, 0, tzinfo=self.tz
        )
        return slot_start, slot_start + timedelta(hours=2)

    def compute_requirements(
        self,
        lines: list[MatchedOrderLine],
        catalog_lookup: dict[str, MenuCatalogItem],
    ) -> tuple[int, float]:
        """Return (required_oven_units, min_lead_hours_required) for an order."""
        total_units = 0
        max_prep_hours = 4.0
        for line in lines:
            cat = catalog_lookup.get(line.item_id)
            if cat is not None:
                total_units += math.ceil(cat.oven_units * max(1.0, line.quantity))
                max_prep_hours = max(max_prep_hours, float(cat.prep_hours))
            else:
                total_units += max(1, math.ceil(line.quantity))
        return max(1, total_units), max_prep_hours

    def evaluate_slot(
        self,
        lines: list[MatchedOrderLine],
        catalog_lookup: dict[str, MenuCatalogItem],
        date_raw: str | None,
        time_raw: str | None,
        existing_bookings: list[dict[str, Any]],
        reference_now: datetime | None = None,
    ) -> OvenSlotCheckResult:
        """Evaluate requested slot against calendar validity, lead time, and oven bookings."""
        now = self.current_time(reference_now)
        req_units, min_lead_hours = self.compute_requirements(lines, catalog_lookup)
        validation = self.validate_datetime(date_raw=date_raw, time_raw=time_raw, reference_now=now)

        if not validation.valid or not validation.slot_start or not validation.slot_end:
            earliest = now + timedelta(hours=min_lead_hours)
            suggested = self._find_nearest_available_slots(
                start_from=earliest,
                req_units=req_units,
                min_lead_hours=min_lead_hours,
                existing_bookings=existing_bookings,
                now=now,
                limit=3,
            )
            fallback_start = (
                datetime.fromisoformat(suggested[0]["slot_start"])
                if suggested
                else (now + timedelta(days=1)).replace(hour=16, minute=0, second=0, microsecond=0)
            )
            fallback_end = fallback_start + timedelta(hours=2)
            return OvenSlotCheckResult(
                requested_slot_start=fallback_start.isoformat(),
                requested_slot_end=fallback_end.isoformat(),
                customer_requested_at=None,
                available=False,
                required_oven_units=req_units,
                used_oven_units=0,
                max_oven_units=self.max_oven_units,
                lead_time_ok=False,
                min_lead_hours_required=min_lead_hours,
                conflict_reason=validation.reason_en or validation.error_code,
                validation_error=validation.error_code,
                suggested_slots=suggested,
            )

        slot_start = datetime.fromisoformat(validation.slot_start)
        slot_end = datetime.fromisoformat(validation.slot_end)
        customer_dt = (
            datetime.fromisoformat(validation.customer_requested_at)
            if validation.customer_requested_at
            else slot_start
        )

        used_units = self._used_units_in_window(slot_start, existing_bookings)
        hours_until = (customer_dt - now).total_seconds() / 3600.0
        lead_time_ok = hours_until >= min_lead_hours
        capacity_ok = (used_units + req_units) <= self.max_oven_units

        conflict_reasons: list[str] = []
        if hours_until < 0:
            conflict_reasons.append(
                f"Requested time has already passed ({hours_until:.1f}h ago)"
            )
        elif not lead_time_ok:
            conflict_reasons.append(
                f"Insufficient lead time ({hours_until:.1f}h available < {min_lead_hours:.1f}h required)"
            )
        if not capacity_ok:
            conflict_reasons.append(
                f"Oven capacity exceeded ({used_units}+{req_units} > {self.max_oven_units} units)"
            )

        available = lead_time_ok and capacity_ok
        suggested = []
        if not available:
            suggested = self._find_nearest_available_slots(
                start_from=max(slot_start, now + timedelta(hours=min_lead_hours)),
                req_units=req_units,
                min_lead_hours=min_lead_hours,
                existing_bookings=existing_bookings,
                now=now,
                limit=3,
            )

        return OvenSlotCheckResult(
            requested_slot_start=slot_start.isoformat(),
            requested_slot_end=slot_end.isoformat(),
            customer_requested_at=customer_dt.isoformat(),
            available=available,
            required_oven_units=req_units,
            used_oven_units=used_units,
            max_oven_units=self.max_oven_units,
            lead_time_ok=lead_time_ok,
            min_lead_hours_required=min_lead_hours,
            conflict_reason="; ".join(conflict_reasons) if conflict_reasons else None,
            validation_error=None,
            suggested_slots=suggested,
        )

    def _used_units_in_window(
        self,
        slot_start: datetime,
        existing_bookings: list[dict[str, Any]],
    ) -> int:
        slot_end = slot_start + timedelta(hours=2)
        used = 0
        for booking in existing_bookings:
            try:
                b_start = datetime.fromisoformat(str(booking["slot_start"]))
                b_end = datetime.fromisoformat(str(booking["slot_end"]))
                if b_start.tzinfo is None:
                    b_start = b_start.replace(tzinfo=self.tz)
                if b_end.tzinfo is None:
                    b_end = b_end.replace(tzinfo=self.tz)
            except (KeyError, ValueError, TypeError):
                continue
            if str(booking.get("status", "confirmed")) != "confirmed":
                continue
            if b_start < slot_end and b_end > slot_start:
                used += int(booking.get("required_oven_units") or 1)
        return used

    def find_next_available_slots(
        self,
        existing_bookings: list[dict[str, Any]],
        *,
        req_units: int = 1,
        min_lead_hours: float = 2.0,
        reference_now: datetime | None = None,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Return the next real available oven slots starting from `reference_now` (or now)."""
        now = self.current_time(reference_now)
        return self._find_nearest_available_slots(
            start_from=now,
            req_units=max(1, req_units),
            min_lead_hours=max(0.0, min_lead_hours),
            existing_bookings=existing_bookings,
            now=now,
            limit=limit,
        )

    def _find_nearest_available_slots(
        self,
        start_from: datetime,
        req_units: int,
        min_lead_hours: float,
        existing_bookings: list[dict[str, Any]],
        now: datetime,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []
        base_date = start_from.date()
        requires_split_batches = req_units > self.max_oven_units
        for day_offset in range(0, 8):
            day = base_date + timedelta(days=day_offset)
            for hour in OPERATING_SLOT_HOURS:
                cand_start = datetime(day.year, day.month, day.day, hour, 0, tzinfo=self.tz)
                if (cand_start - now).total_seconds() / 3600.0 < min_lead_hours:
                    continue
                used = self._used_units_in_window(cand_start, existing_bookings)
                free_units = self.max_oven_units - used
                fits_single_slot = (used + req_units) <= self.max_oven_units
                fits_split_start = requires_split_batches and free_units >= 2
                if fits_single_slot or fits_split_start:
                    cand_end = cand_start + timedelta(hours=2)
                    suggestions.append(
                        {
                            "slot_start": cand_start.isoformat(),
                            "slot_end": cand_end.isoformat(),
                            "used_oven_units": used,
                            "free_oven_units": free_units,
                            "split_batches_needed": (
                                math.ceil(req_units / self.max_oven_units)
                                if requires_split_batches
                                else 1
                            ),
                        }
                    )
                    if len(suggestions) >= limit:
                        return suggestions
        return suggestions
