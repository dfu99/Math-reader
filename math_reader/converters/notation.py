"""Handle special notation patterns that aren't pure math but cause TTS problems.

Examples:
- "H(X)" in information theory context -> "the entropy of X"
- "p(x|y)" -> "the probability of x given y"
- "f(x)" -> "f of x"
- "O(n log n)" -> "order n log n" (Big-O notation)
- "R^2" -> "R squared"
- Citations like "[1]" or "[23, 45]" -> skip or "reference 1"
- Section refs like "Section 3.2" -> "section 3 point 2"
"""

from __future__ import annotations

import re


def _convert_function_application(text: str) -> str:
    """Convert f(x), g(x,y), p(x|y) to spoken form."""
    # p(x|y) -> "the probability of x given y"
    text = re.sub(
        r"\bp\s*\(([^|)]+)\|([^)]+)\)",
        lambda m: f"the probability of {m.group(1).strip()} given {m.group(2).strip()}",
        text,
    )
    # p(x) -> "the probability of x"
    text = re.sub(
        r"\bp\s*\(([^)]+)\)",
        lambda m: f"the probability of {m.group(1).strip()}",
        text,
    )
    # P(A|B) -> "the probability of A given B"
    text = re.sub(
        r"\bP\s*\(([^|)]+)\|([^)]+)\)",
        lambda m: f"the probability of {m.group(1).strip()} given {m.group(2).strip()}",
        text,
    )
    # P(A) -> "the probability of A"
    text = re.sub(
        r"\bP\s*\(([^)]+)\)",
        lambda m: f"the probability of {m.group(1).strip()}",
        text,
    )
    return text


def _convert_big_o(text: str) -> str:
    """O(n), O(n^2), Θ(n log n) etc."""
    text = re.sub(
        r"[OΘΩ]\s*\(([^)]+)\)",
        lambda m: f"order {m.group(1).strip()}",
        text,
    )
    return text


def _convert_citations(text: str) -> str:
    """Remove or convert citation brackets."""
    # Multiple citations [1, 2, 3] -> skip
    text = re.sub(r"\[[\d,\s]+\]", "", text)
    return text


def _convert_number_ranges(text: str) -> str:
    """Convert ranges like 3.2 in Section 3.2 -> '3 point 2'."""
    text = re.sub(
        r"(\b(?:Section|Figure|Table|Equation)\s+)(\d+)\.(\d+)",
        lambda m: f"{m.group(1)}{m.group(2)} point {m.group(3)}",
        text,
    )
    return text


def _convert_common_notation(text: str) -> str:
    """Convert miscellaneous notation."""
    # R^2 -> R squared
    text = re.sub(r"\bR\^2\b", "R squared", text)
    # ||x|| -> "the norm of x"
    text = re.sub(
        r"\|\|([^|]+)\|\|",
        lambda m: f"the norm of {m.group(1).strip()}",
        text,
    )
    # |x| -> "the absolute value of x" (but not | as "given")
    text = re.sub(
        r"(?<!\|)\|([^|]+)\|(?!\|)",
        lambda m: f"the absolute value of {m.group(1).strip()}"
        if len(m.group(1).strip()) < 10
        else m.group(0),
        text,
    )
    return text


def convert_notation(text: str) -> str:
    """Apply all notation conversions."""
    text = _convert_function_application(text)
    text = _convert_big_o(text)
    text = _convert_citations(text)
    text = _convert_number_ranges(text)
    text = _convert_common_notation(text)
    return text
