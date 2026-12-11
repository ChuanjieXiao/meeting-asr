"""Structured numbers from live captions: amounts, multiples, growth, dates.

Why this exists: an FA meeting is full of figures ("12x EBITDA", "ARR grew
12 percent", "close by Q3"), and those figures are what gets quoted afterwards.
A wall of caption text makes them easy to miss; a typed card does not.

Design:
- Rule-based extraction and normalisation. No network, deterministic, fast
  enough to run on every caption line, and the same sentence always yields the
  same cards - important when they land in a meeting record.
- The LLM never invents numbers here. It only summarises later (minutes.py) and
  is told to reuse these cards verbatim.

Normalisation matters more than it sounds: "twelve percent", "12%", "12 %"
must collapse to one value, otherwise the minutes would show the same figure
three times and a reader would take it as three data points.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 1000000,
           "billion": 1000000000, "trillion": 1000000000000}

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
}

CATEGORY_AMOUNT = "金额"
CATEGORY_MULTIPLE = "倍数"
CATEGORY_GROWTH = "增长率"
CATEGORY_DATE = "日期"
CATEGORY_OTHER = "其他"


@dataclass
class NumberCard:
    """One structured figure lifted out of a caption line."""

    category: str           # 金额 / 倍数 / 增长率 / 日期 / 其他
    raw: str                # exact text, for traceability
    value: str              # normalised display, e.g. "$1.2M", "12%", "Q3 2026"
    unit: str = ""          # USD / percent / x / bps / ""
    line_id: int = -1
    speaker: str = ""
    context: str = ""
    detail: dict = field(default_factory=dict)
    # Character offsets of this figure inside the caption text, so the UI can
    # bold exactly what was extracted instead of re-finding it heuristically.
    start: int = -1
    end: int = -1

    def as_dict(self) -> dict:
        return asdict(self)


_NUM = r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_WORDNUM = (r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
            r"twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|"
            r"nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)")
_CUR_WORDS = r"(?:usd|rmb|cny|eur|gbp|dollars?|yuan|euros?|pounds?)"

_RE_AMOUNT = re.compile(
    r"(?P<cur>[$\u00a5\u20ac\u00a3]|\b" + _CUR_WORDS + r"\b)"
    r"\s*(?P<num>" + _NUM + r"|" + _WORDNUM + r"(?:[\s-]+" + _WORDNUM + r")*)"
    r"(?:\s*(?P<scale>hundred\s+thousand|thousand|million|billion|trillion|k|m|bn|b)\b)?",
    re.IGNORECASE)
# Number-first and currency-last: "$1.2M", "1.2 million USD", and the
# spoken "twelve million dollar".
_RE_AMOUNT_SUFFIX = re.compile(
    r"(?P<num>" + _NUM + r"|" + _WORDNUM + r"(?:[\s-]+" + _WORDNUM + r")*)"
    r"\s*(?P<scale>k|m|bn|b|million|billion|thousand|trillion)"
    r"\s*(?P<cur>usd|rmb|eur|gbp|dollars?|yuan|euros?|pounds?)\b", re.IGNORECASE)

# A trailing \b is deliberately NOT required. Whisper frequently emits
# "12XeBITDA" with no space, and a word boundary after "x" fails there, so the
# card was dropped. A following letter is acceptable only when what follows is
# still a recognised multiple context, which extract() verifies.
_RE_MULTIPLE = re.compile(
    r"(?P<num>" + _NUM + r"|" + _WORDNUM + r")\s*(?:x|\u00d7|times)",
    re.IGNORECASE)

# The spoken form must be matched as a whole phrase: "three point one
# percent" is one figure, and a non-greedy word match would keep only the
# trailing "one percent".
_RE_PERCENT = re.compile(
    r"(?P<num>" + _NUM + r"|" + _WORDNUM + r"(?:\s+point\s+\d+)?)"
    r"\s*(?:percent|%|pct|per\s+cent)", re.IGNORECASE)
# Spoken percentages are matched in two steps rather than one regex.
# A single pattern cannot do this reliably: the repeated-number group refuses
# to cross "point" (not a number word), so on "three point one percent" the
# engine gives up at "three" and restarts the match at "one" - silently
# dropping the leading part of the figure. So: find the unit, then look
# backwards for the longest run of number words / "point" / digits.
_RE_PERCENT_UNIT = re.compile(r"(?:percent|%|pct|per\s+cent)", re.IGNORECASE)
# A numeric token is matched with its own decimals (8.4, 1,200.5) and may
# only START at a boundary that is not preceded by a digit or a decimal point.
# Without that guard "8.4 percent" backtracked into "4 percent".
_SPOKEN_NUM_RUN = re.compile(
    r"((?:(?<![\d.])\d[\d,]*(?:\.\d+)?|" + _WORDNUM + r"|point)"
    r"(?:[\s-]+(?:" + _WORDNUM + r"|point))*)"
    r"(?:\s+(?<![\d.])\d+(?:\.\d+)?)?$",
    re.IGNORECASE)
_RE_BPS = re.compile(r"(?P<num>" + _NUM + r")\s*(?:bps|basis\s+points)\b",
                     re.IGNORECASE)

_RE_QUARTER_YEAR = re.compile(
    r"\bQ([1-4])\s*(?:of\s*)?(?:FY\s*)?(20\d{2})\b", re.IGNORECASE)
_RE_QUARTER = re.compile(r"\bQ([1-4])\b", re.IGNORECASE)
# Spoken quarters: "the third quarter of 2026", "first quarter", "Q3 2026" is
# covered above. Speakers say this far more often than "Q3" in live meetings,
# and without it the figure was missed entirely or captured only as FY2026.
_ORDINAL_Q = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_RE_SPOKEN_QUARTER = re.compile(
    r"\b(first|second|third|fourth)\s+quarter\b"
    r"(?:\s*(?:of|in)\s*(?:FY\s*)?(20\d{2}))?", re.IGNORECASE)
_RE_HALF = re.compile(r"\bH([12])(?:\s*(?:FY\s*)?(20\d{2}))?\b", re.IGNORECASE)
# Month + year, allowing the comma speakers insert: "October, 2026". Without
# the comma the caption bolds only "2026" and the month is lost from view.
_RE_MONTH_YEAR = re.compile(
    r"\b(" + "|".join(sorted(_MONTHS, key=len, reverse=True))
    + r")\.?,?\s+(20\d{2}|\d{2})\b", re.IGNORECASE)
_RE_YEAR = re.compile(r"\b(?:FY\s*)?(20\d{2})\b", re.IGNORECASE)


def _words_to_int(text):
    """Parse a spoken number ("twelve", "twenty five", "three point one").

    "point" switches accumulation into a fractional tail, so the digits after
    it become decimal places instead of being added as whole units.
    """
    total = 0.0
    current = 0.0
    seen = False
    frac = ""
    in_frac = False
    for tok in re.split(r"[\s-]+", text.strip().lower()):
        if tok == "point":
            in_frac = True
            continue
        if in_frac:
            digit = _ONES.get(tok)
            if digit is not None:
                frac += str(digit)
            elif re.fullmatch(r"\d+", tok):
                frac += tok
            continue
        if tok in _ONES:
            current += _ONES[tok]
            seen = True
        elif tok in _TENS:
            current += _TENS[tok]
            seen = True
        elif tok in _SCALES:
            current = (current or 1) * _SCALES[tok]
            total += current
            current = 0.0
            seen = True
        elif re.fullmatch(r"\d+", tok):
            current += float(tok)
            seen = True
    if not seen:
        return None
    value = total + current
    if frac:
        value = round(value + float("0." + frac), 6)
    return value


def _parse_number(text):
    """Numeric text ("1,200.5") or spoken form ("twelve") to a float."""
    text = (text or "").strip()
    if not text:
        return None
    cleaned = text.replace(",", "")
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        try:
            return float(cleaned)
        except ValueError:
            return None
    m = re.fullmatch(r"(.+?)\s+point\s+(\d+)", cleaned, re.IGNORECASE)
    if m:
        whole = _words_to_int(m.group(1))
        if whole is None:
            return None
        return round(whole + float("0." + m.group(2)), 4)
    return _words_to_int(cleaned)


def _scale_multiplier(scale):
    s = (scale or "").strip().lower().replace("  ", " ")
    return {"hundred thousand": 100000.0, "thousand": 1000.0, "k": 1000.0,
            "million": 1000000.0, "m": 1000000.0, "billion": 1000000000.0,
            "bn": 1000000000.0, "b": 1000000000.0,
            "trillion": 1000000000000.0}.get(s, 1.0)


def _fmt_amount(value, currency):
    sym = {"USD": "$", "CNY": "\u00a5", "EUR": "\u20ac", "GBP": "\u00a3"}.get(
        currency, currency + " ")
    if value >= 1e12:
        return f"{sym}{value / 1e12:g}T"
    if value >= 1e9:
        return f"{sym}{value / 1e9:g}B"
    if value >= 1e6:
        return f"{sym}{value / 1e6:g}M"
    if value >= 1e3:
        return f"{sym}{value / 1e3:g}K"
    return f"{sym}{value:g}"


_CURRENCY_PREFIX = {"$": "USD", "\u00a5": "CNY", "\u20ac": "EUR", "\u00a3": "GBP"}
_CURRENCY_WORD = {
    "usd": "USD", "dollar": "USD", "dollars": "USD",
    "rmb": "CNY", "cny": "CNY", "yuan": "CNY",
    "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}
_UP_WORDS = r"\b(grew|grow|growing|increase[sd]?|increasing|up|rose|rising|expand[sed]*|higher|improved?)\b"
_DOWN_WORDS = r"\b(fell|fall|falling|decrease[sd]?|decreasing|down|declin[ed]*|dropp?ed?|shr(?:ank|ink|inks)|lower|contracted?)\b"


def extract(text, line_id=-1, speaker="", default_year=None):
    """All structured figures in one caption line, de-duplicated."""
    if not text:
        return []
    cards = []
    taken = []

    def overlaps(span):
        a, b = span
        return any(not (b <= x or a >= y) for x, y in taken)

    def add(card, span):
        # One figure, one card: overlapping matches would double-report.
        if overlaps(span):
            return
        taken.append(span)
        card.line_id = line_id
        card.speaker = speaker
        card.context = text.strip()
        card.start, card.end = span
        cards.append(card)

    # -- amounts -------------------------------------------------------
    for m in _RE_AMOUNT.finditer(text):
        raw_cur = m.group("cur").lower()
        cur = _CURRENCY_PREFIX.get(raw_cur) or _CURRENCY_WORD.get(raw_cur)
        if not cur:
            continue
        num = _parse_number(m.group("num"))
        if num is None:
            continue
        num *= _scale_multiplier(m.group("scale") or "")
        add(NumberCard(CATEGORY_AMOUNT, m.group(0).strip(),
                       _fmt_amount(num, cur), cur,
                       detail={"value": num, "currency": cur}), m.span())

    for m in _RE_AMOUNT_SUFFIX.finditer(text):
        num = _parse_number(m.group("num"))
        if num is None:
            continue
        cur = _CURRENCY_WORD.get(m.group("cur").lower(), "USD")
        if not cur:
            continue
        num *= _scale_multiplier(m.group("scale") or "")
        add(NumberCard(CATEGORY_AMOUNT, m.group(0).strip(),
                       _fmt_amount(num, cur), cur,
                       detail={"value": num, "currency": cur}), m.span())

    # -- multiples -----------------------------------------------------
    for m in _RE_MULTIPLE.finditer(text):
        num = _parse_number(m.group("num"))
        if num is None:
            continue
        # Whisper often emits no space after the multiplier ("12XeBITDA"), so
        # the kind may start immediately at m.end(). Match with or without
        # whitespace, or those cards lost their "EBITDA" label (observed live).
        tail = text[m.end():m.end() + 24]
        mm = re.match(r"\s*(ev\s*/\s*ebitda|ebitda|revenue|arr|p\s*/\s*e|valuation)",
                      tail, re.IGNORECASE)
        kind = mm.group(1).upper().replace(" ", "") if mm else ""
        # "12x" followed by an unrelated letter ("box") is not a multiple.
        # Accept a glued word only when it is one of the known contexts above.
        glued = re.match(r"[A-Za-z]+", text[m.end():])
        if glued and not kind and not re.match(r"^\w+$", glued.group(0)) == None:
            if glued.group(0).lower() not in ("ev", "ebitda", "revenue", "arr",
                                              "valuation", "pe", "ebit"):
                continue
        value = f"{num:g}x" + (f" {kind}" if kind else "")
        # Extend the span over the context word so the caption bolds
        # "12X eBITDA" rather than a bare "12X": a multiplier without its
        # base reads as a random number. Only extend when the word is the
        # context of THIS figure, not unrelated following text.
        span_end = m.end()
        if mm:
            span_end = m.end() + mm.end()
        raw_text = text[m.start():span_end].strip()
        add(NumberCard(CATEGORY_MULTIPLE, raw_text, value, "x",
                       detail={"value": num, "multiple_of": kind}),
            (m.start(), span_end))

    # -- growth --------------------------------------------------------
    for unit in _RE_PERCENT_UNIT.finditer(text):
        # Look back for the number that owns this unit; "three point one"
        # must be read as one figure, not reduced to its last word.
        head = text[:unit.start()].rstrip()
        run = _SPOKEN_NUM_RUN.search(head)
        if not run:
            continue
        num = _parse_number(run.group(1))
        if num is None:
            continue
        start = run.start(1)
        span = (start, unit.end())
        before = text[max(0, start - 30):start].lower()
        sign = ""
        if re.search(_UP_WORDS, before):
            sign = "+"
        elif re.search(_DOWN_WORDS, before):
            sign = "-"
        add(NumberCard(CATEGORY_GROWTH, text[start:unit.end()].strip(),
                       f"{sign}{num:g}%", "percent",
                       detail={"value": num, "direction": sign or "flat"}), span)

    for m in _RE_BPS.finditer(text):
        num = _parse_number(m.group("num"))
        if num is None:
            continue
        add(NumberCard(CATEGORY_GROWTH, m.group(0).strip(), f"{num:g}bps", "bps",
                       detail={"value": num}), m.span())

    # -- dates ---------------------------------------------------------
    for m in _RE_QUARTER_YEAR.finditer(text):
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(),
                       f"Q{m.group(1)} {m.group(2)}", "",
                       detail={"quarter": int(m.group(1)),
                               "year": int(m.group(2))}), m.span())

    for m in _RE_HALF.finditer(text):
        year = m.group(2)
        label = f"H{m.group(1)}"
        if year:
            label += " " + (year[2:] if year.startswith("20") else year)
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(), label, "",
                       detail={"half": int(m.group(1)),
                               "year": int(year) if year else None}), m.span())

    for m in _RE_MONTH_YEAR.finditer(text):
        mon = _MONTHS[m.group(1).lower()]
        yr = m.group(2)
        year = int(yr) if len(yr) == 4 else 2000 + int(yr)
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(), f"{year}-{mon:02d}", "",
                       detail={"year": year, "month": mon}), m.span())

    # Spoken quarter, with or without a year: "the third quarter of 2026".
    # Placed BEFORE the bare-year rule so "2026" does not claim the span and
    # leave the quarter out of the figure.
    for m in _RE_SPOKEN_QUARTER.finditer(text):
        q = _ORDINAL_Q[m.group(1).lower()]
        year = int(m.group(2)) if m.group(2) else default_year
        label = f"Q{q}" + (f" {year}" if year else "")
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(), label, "",
                       detail={"quarter": q, "year": year}), m.span())

    # A bare quarter takes the meeting year, so "close by Q3" is actionable.
    for m in _RE_QUARTER.finditer(text):
        label = f"Q{m.group(1)}"
        if default_year:
            label += f" {default_year}"
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(), label, "",
                       detail={"quarter": int(m.group(1)),
                               "year": default_year}), m.span())

    for m in _RE_YEAR.finditer(text):
        add(NumberCard(CATEGORY_DATE, m.group(0).strip(), f"FY{m.group(1)}", "",
                       detail={"year": int(m.group(1))}), m.span())

    return cards
