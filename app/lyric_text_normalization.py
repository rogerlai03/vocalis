"""Shared English lyric normalization with bounded spoken-number variants.

Display lyrics are never changed.  These helpers create one readable analysis
form plus a small set of plausible comparison variants for numeric lyrics.
"""

from __future__ import annotations

from itertools import product
import re
from typing import Any


TOKEN_PATTERN = re.compile(
    r"\d+/\d+|\d+(?:\.\d+)?(?:st|nd|rd|th)?|"
    r"[A-Za-z]+(?:['\u2019][A-Za-z]+)?",
    re.IGNORECASE,
)
NUMERIC_PATTERN = re.compile(
    r"^(?:\d+/\d+|\d+(?:\.\d+)?(?:st|nd|rd|th)?)$",
    re.IGNORECASE,
)

ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
    "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
)
TENS = {
    20: "twenty", 30: "thirty", 40: "forty", 50: "fifty",
    60: "sixty", 70: "seventy", 80: "eighty", 90: "ninety",
}
ORDINAL_EXCEPTIONS = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def display_units(text: str) -> list[str]:
    """Return lyric units while treating one written number as one unit."""

    return [match.group(0) for match in TOKEN_PATTERN.finditer(text)]


def is_numeric_unit(value: str) -> bool:
    return bool(NUMERIC_PATTERN.fullmatch(value.strip()))


def _under_thousand(value: int, include_and: bool = False) -> str:
    if value < 20:
        return ONES[value]
    if value < 100:
        tens, remainder = divmod(value, 10)
        return TENS[tens * 10] + (f" {ONES[remainder]}" if remainder else "")
    hundreds, remainder = divmod(value, 100)
    text = f"{ONES[hundreds]} hundred"
    if remainder:
        text += (" and " if include_and else " ") + _under_thousand(
            remainder, include_and
        )
    return text


def cardinal(value: int, include_and: bool = False) -> str:
    if value < 0:
        return f"minus {cardinal(abs(value), include_and)}"
    if value < 1000:
        return _under_thousand(value, include_and)
    if value < 1_000_000:
        thousands, remainder = divmod(value, 1000)
        text = f"{_under_thousand(thousands, include_and)} thousand"
        if remainder:
            separator = " and " if include_and and remainder < 100 else " "
            text += separator + _under_thousand(remainder, include_and)
        return text
    return " ".join(ONES[int(digit)] for digit in str(value))


def _year_variant(value: int) -> str | None:
    if not 1000 <= value <= 2099:
        return None
    first, last = divmod(value, 100)
    if last == 0:
        return f"{cardinal(first)} hundred"
    if last < 10:
        return f"{cardinal(first)} oh {cardinal(last)}"
    return f"{cardinal(first)} {cardinal(last)}"


def _ordinal(value: int) -> str:
    base = cardinal(value)
    parts = base.split()
    final = parts[-1]
    if final in ORDINAL_EXCEPTIONS:
        parts[-1] = ORDINAL_EXCEPTIONS[final]
    elif final.endswith("y"):
        parts[-1] = final[:-1] + "ieth"
    else:
        parts[-1] = final + "th"
    return " ".join(parts)


def spoken_number_variants(unit: str) -> list[str]:
    """Return a bounded, ordered set of plausible English lyric readings."""

    raw = unit.strip().lower()
    variants: list[str] = []
    if "/" in raw:
        left, right = raw.split("/", 1)
        if left.isdigit() and right.isdigit():
            variants.extend(
                [
                    f"{cardinal(int(left))} {cardinal(int(right))}",
                    f"{cardinal(int(left))} slash {cardinal(int(right))}",
                ]
            )
    elif re.fullmatch(r"\d+\.\d+", raw):
        whole, decimal = raw.split(".", 1)
        variants.append(
            f"{cardinal(int(whole))} point "
            + " ".join(ONES[int(digit)] for digit in decimal)
        )
    else:
        ordinal_match = re.fullmatch(r"(\d+)(st|nd|rd|th)", raw)
        digits = ordinal_match.group(1) if ordinal_match else raw
        if digits.isdigit():
            value = int(digits)
            if ordinal_match:
                variants.append(_ordinal(value))
            else:
                if len(digits) == 4 and 1000 <= value <= 2099:
                    year = _year_variant(value)
                    if 2000 <= value <= 2009:
                        variants.append(cardinal(value))
                        variants.append(cardinal(value, include_and=True))
                        if year:
                            variants.append(year)
                    else:
                        if year:
                            variants.append(year)
                        variants.append(cardinal(value))
                        variants.append(cardinal(value, include_and=True))
                else:
                    variants.append(cardinal(value))
                    with_and = cardinal(value, include_and=True)
                    if with_and != variants[0]:
                        variants.append(with_and)
    return list(dict.fromkeys(value for value in variants if value))


def token_analysis_variants(unit: str) -> list[str]:
    if is_numeric_unit(unit):
        return spoken_number_variants(unit)
    normalized = unit.lower().replace("\u2019", "'").replace("-", " ")
    return [" ".join(normalized.split())]


def normalize_for_analysis(text: str) -> str:
    """Select one deterministic, readable number pronunciation for NLP."""

    output: list[str] = []
    for unit in display_units(text):
        variants = token_analysis_variants(unit)
        if variants:
            output.extend(variants[0].split())
    return " ".join(output)


def comparison_variants(text: str, maximum_variants: int = 12) -> list[str]:
    """Return plausible phrase readings without an unbounded combination set."""

    per_unit = [
        token_analysis_variants(unit)[:3]
        for unit in display_units(text)
    ]
    if not per_unit:
        return []
    variants = []
    for combination in product(*per_unit):
        variants.append(" ".join(combination))
        if len(variants) >= maximum_variants:
            break
    return list(dict.fromkeys(variants))


def analysis_tokens(text: str) -> list[str]:
    return normalize_for_analysis(text).split()


def numeric_units(text: str) -> list[dict[str, Any]]:
    output = []
    for unit in display_units(text):
        if not is_numeric_unit(unit):
            continue
        variants = spoken_number_variants(unit)
        output.append(
            {
                "display": unit,
                "selected_analysis_reading": variants[0] if variants else unit,
                "comparison_variants": variants,
                "pronunciation_ambiguous": len(variants) > 1,
            }
        )
    return output


def normalization_record(text: str) -> dict[str, Any]:
    return {
        "display_text": text,
        "analysis_text": normalize_for_analysis(text),
        "comparison_variants": comparison_variants(text),
        "numeric_units": numeric_units(text),
    }


def matching_spoken_span(
    expected_unit: str,
    candidate_words: list[str],
    start_index: int = 0,
    maximum_span: int = 5,
) -> int:
    """Return how many aligned words express one confirmed display unit."""

    expected_variants = set(comparison_variants(expected_unit))
    for span in range(1, maximum_span + 1):
        selected = candidate_words[start_index : start_index + span]
        if len(selected) != span:
            break
        candidate_text = " ".join(selected)
        if expected_variants.intersection(comparison_variants(candidate_text)):
            return span
    return 0
