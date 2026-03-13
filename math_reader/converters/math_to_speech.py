"""Convert LaTeX math expressions to natural spoken English.

This is the core module that fixes the biggest pain point: instead of reading
"sigma underscore i equals one caret n left parenthesis x underscore i right parenthesis"
it produces "the sum of x sub i, for i from one to n".

Strategy:
1. Pattern-based rules for common mathematical idioms (sums, integrals, fractions, etc.)
2. Symbol table for Greek letters and operators
3. Structural parser for nested expressions
4. Fallback to a learned seq2seq model (see training/ module) when rules fail
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Greek letter table
# ---------------------------------------------------------------------------
GREEK_LETTERS: dict[str, str] = {
    "alpha": "alpha", "beta": "beta", "gamma": "gamma", "delta": "delta",
    "epsilon": "epsilon", "varepsilon": "epsilon", "zeta": "zeta", "eta": "eta",
    "theta": "theta", "vartheta": "theta", "iota": "iota", "kappa": "kappa",
    "lambda": "lambda", "mu": "mu", "nu": "nu", "xi": "ksi",
    "pi": "pie", "varpi": "pie", "rho": "rho", "varrho": "rho",
    "sigma": "sigma", "varsigma": "sigma", "tau": "tau", "upsilon": "upsilon",
    "phi": "fie", "varphi": "fie", "chi": "kai", "psi": "sigh",
    "omega": "omega",
    # Uppercase
    "Gamma": "capital gamma", "Delta": "capital delta", "Theta": "capital theta",
    "Lambda": "capital lambda", "Xi": "capital ksi", "Pi": "capital pie",
    "Sigma": "capital sigma", "Upsilon": "capital upsilon", "Phi": "capital fie",
    "Psi": "capital sigh", "Omega": "capital omega",
}

# ---------------------------------------------------------------------------
# Operator / symbol pronunciation
# ---------------------------------------------------------------------------
SYMBOLS: dict[str, str] = {
    r"\cdot": "times", r"\times": "times", r"\div": "divided by",
    r"\pm": "plus or minus", r"\mp": "minus or plus",
    r"\leq": "less than or equal to", r"\geq": "greater than or equal to",
    r"\le": "less than or equal to", r"\ge": "greater than or equal to",
    r"\neq": "not equal to", r"\ne": "not equal to",
    r"\approx": "approximately equal to",
    r"\equiv": "is equivalent to",
    r"\sim": "is distributed as",
    r"\propto": "is proportional to",
    r"\in": "in", r"\notin": "not in",
    r"\subset": "is a subset of", r"\subseteq": "is a subset of or equal to",
    r"\supset": "is a superset of",
    r"\cup": "union", r"\cap": "intersection",
    r"\forall": "for all", r"\exists": "there exists",
    r"\infty": "infinity", r"\partial": "partial",
    r"\nabla": "nabla", r"\ell": "ell",
    r"\ldots": "dot dot dot", r"\cdots": "dot dot dot",
    r"\to": "goes to", r"\rightarrow": "goes to",
    r"\leftarrow": "from", r"\Rightarrow": "implies",
    r"\Leftrightarrow": "if and only if", r"\iff": "if and only if",
    r"\mid": "given", r"\langle": "", r"\rangle": "",
    r"\left": "", r"\right": "", r"\bigl": "", r"\bigr": "",
    r"\Big": "", r"\big": "",
    r"\mathrm": "", r"\text": "", r"\mathbf": "", r"\mathcal": "",
    r"\boldsymbol": "", r"\operatorname": "",
}

# ---------------------------------------------------------------------------
# Named functions
# ---------------------------------------------------------------------------
NAMED_FUNCTIONS: dict[str, str] = {
    r"\log": "log", r"\ln": "natural log", r"\exp": "e to the power of",
    r"\sin": "sine", r"\cos": "cosine", r"\tan": "tangent",
    r"\arcsin": "arc sine", r"\arccos": "arc cosine", r"\arctan": "arc tangent",
    r"\sinh": "hyperbolic sine", r"\cosh": "hyperbolic cosine",
    r"\tanh": "hyperbolic tangent",
    r"\max": "the maximum of", r"\min": "the minimum of",
    r"\sup": "the supremum of", r"\inf": "the infimum of",
    r"\lim": "the limit of", r"\det": "the determinant of",
    r"\Pr": "the probability of", r"\arg": "arg",
    r"\dim": "the dimension of", r"\ker": "the kernel of",
}


@dataclass
class MathSpeechResult:
    original_latex: str
    spoken: str
    confidence: float = 1.0  # 1.0 = rule-based match, <1.0 = fallback


def _strip_braces(s: str) -> str:
    """Remove outer { } if present."""
    s = s.strip()
    if s.startswith("{") and s.endswith("}"):
        depth = 0
        for i, c in enumerate(s):
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            if depth == 0 and i < len(s) - 1:
                return s  # braces are not wrapping the whole thing
        return s[1:-1]
    return s


def _grab_arg(latex: str, pos: int) -> tuple[str, int]:
    """Grab the next brace-delimited argument starting at pos, return (content, end_pos)."""
    while pos < len(latex) and latex[pos] == " ":
        pos += 1
    if pos >= len(latex):
        return ("", pos)
    if latex[pos] == "{":
        depth = 1
        start = pos + 1
        pos += 1
        while pos < len(latex) and depth > 0:
            if latex[pos] == "{":
                depth += 1
            elif latex[pos] == "}":
                depth -= 1
            pos += 1
        return (latex[start : pos - 1], pos)
    # Single token (letter or command)
    if latex[pos] == "\\":
        end = pos + 1
        while end < len(latex) and latex[end].isalpha():
            end += 1
        return (latex[pos:end], end)
    return (latex[pos], pos + 1)


# ---------------------------------------------------------------------------
# Pattern-based converters (ordered by priority)
# ---------------------------------------------------------------------------


def _convert_frac(latex: str) -> str:
    """\\frac{a}{b} -> 'a over b'"""
    result = latex
    while r"\frac" in result:
        idx = result.index(r"\frac")
        num, pos = _grab_arg(result, idx + 5)
        den, pos = _grab_arg(result, pos)
        num_spoken = convert(num).spoken
        den_spoken = convert(den).spoken
        # Simple fractions get nicer phrasing
        replacement = f"{num_spoken} over {den_spoken}"
        result = result[:idx] + replacement + result[pos:]
    return result


def _convert_sqrt(latex: str) -> str:
    """\\sqrt{x} -> 'the square root of x', \\sqrt[n]{x} -> 'the nth root of x'"""
    result = latex
    pattern = re.compile(r"\\sqrt(?:\[([^\]]*)\])?\{")
    while True:
        m = pattern.search(result)
        if not m:
            break
        n_th = m.group(1)
        arg, end = _grab_arg(result, m.end() - 1)
        arg_spoken = convert(arg).spoken
        if n_th:
            n_spoken = convert(n_th).spoken
            replacement = f"the {n_spoken}th root of {arg_spoken}"
        else:
            replacement = f"the square root of {arg_spoken}"
        result = result[: m.start()] + replacement + result[end:]
    return result


def _convert_sum_prod(latex: str) -> str:
    """\\sum_{i=1}^{n} x_i -> 'the sum from i equals 1 to n of x sub i'"""
    pattern = re.compile(r"\\(sum|prod)(?:_\{([^}]*)\}|\b)(?:\^\{([^}]*)\})?")
    result = latex
    while True:
        m = pattern.search(result)
        if not m:
            break
        op = "sum" if m.group(1) == "sum" else "product"
        lower = m.group(2) or ""
        upper = m.group(3) or ""

        parts = [f"the {op}"]
        if lower:
            lower_spoken = convert(lower).spoken
            parts.append(f"from {lower_spoken}")
        if upper:
            upper_spoken = convert(upper).spoken
            parts.append(f"to {upper_spoken}")

        rest = result[m.end():].strip()
        # Try to grab the summand — take the next "word" or brace group
        if rest:
            summand, end_pos = _grab_arg(result, m.end())
            summand_spoken = convert(summand).spoken
            parts.append(f"of {summand_spoken}")
            result = result[: m.start()] + " ".join(parts) + result[m.end() + (end_pos - m.end()):]
        else:
            result = result[: m.start()] + " ".join(parts) + result[m.end():]
    return result


def _convert_integral(latex: str) -> str:
    """\\int_{a}^{b} f(x) dx -> 'the integral from a to b of f of x, dx'"""
    pattern = re.compile(r"\\(int|iint|iiint|oint)(?:_\{([^}]*)\})?\s*(?:\^\{([^}]*)\})?")
    result = latex
    while True:
        m = pattern.search(result)
        if not m:
            break
        int_type = {
            "int": "integral", "iint": "double integral",
            "iiint": "triple integral", "oint": "contour integral"
        }.get(m.group(1), "integral")
        lower = m.group(2) or ""
        upper = m.group(3) or ""

        parts = [f"the {int_type}"]
        if lower:
            parts.append(f"from {convert(lower).spoken}")
        if upper:
            parts.append(f"to {convert(upper).spoken}")

        result = result[: m.start()] + " ".join(parts) + " of " + result[m.end():]
    return result


def _convert_subscript_superscript(latex: str) -> str:
    """x_{i} -> 'x sub i', x^{2} -> 'x squared', x^{n} -> 'x to the n'"""
    result = latex

    # Superscripts
    pattern_sup = re.compile(r"(\w)\^")
    while True:
        m = pattern_sup.search(result)
        if not m:
            break
        base = m.group(1)
        arg, end = _grab_arg(result, m.end())
        arg_spoken = convert(arg).spoken
        # Nice phrasing for common exponents
        if arg == "2":
            replacement = f"{base} squared"
        elif arg == "3":
            replacement = f"{base} cubed"
        elif arg == "-1":
            replacement = f"{base} inverse"
        elif arg == "T":
            replacement = f"{base} transpose"
        else:
            replacement = f"{base} to the {arg_spoken}"
        result = result[: m.start()] + replacement + result[end:]

    # Subscripts
    pattern_sub = re.compile(r"(\w)_")
    while True:
        m = pattern_sub.search(result)
        if not m:
            break
        base = m.group(1)
        arg, end = _grab_arg(result, m.end())
        arg_spoken = convert(arg).spoken
        replacement = f"{base} sub {arg_spoken}"
        result = result[: m.start()] + replacement + result[end:]

    return result


def _convert_log_entropy_patterns(latex: str) -> str:
    r"""Common information theory patterns:
    -\log p(x) -> 'negative log p of x'
    H(X) -> 'H of X' (entropy — context-dependent naming handled by abbreviation layer)
    """
    # Handle \log with argument
    result = re.sub(r"\\log\s*\\?\(?", "log of ", latex)
    return result


def _replace_greek(latex: str) -> str:
    """Replace \\alpha etc. with spoken names."""
    result = latex
    for cmd, spoken in GREEK_LETTERS.items():
        result = re.sub(rf"\\{cmd}(?![a-zA-Z])", f" {spoken} ", result)
    return result


def _replace_symbols(latex: str) -> str:
    """Replace symbolic commands with spoken equivalents."""
    result = latex
    # Sort by length descending so longer commands match first (e.g., \infty before \inf)
    for cmd in sorted(SYMBOLS, key=len, reverse=True):
        spoken = SYMBOLS[cmd]
        if cmd.startswith("\\") and cmd[1:].isalpha():
            # For alphabetic commands, use boundary matching to avoid partial matches
            result = re.sub(rf"{re.escape(cmd)}(?![a-zA-Z])", f" {spoken} ", result)
        else:
            result = result.replace(cmd, f" {spoken} ")
    return result


def _replace_named_functions(latex: str) -> str:
    result = latex
    # Sort by length descending to avoid partial matches
    for cmd in sorted(NAMED_FUNCTIONS, key=len, reverse=True):
        spoken = NAMED_FUNCTIONS[cmd]
        result = re.sub(rf"{re.escape(cmd)}(?![a-zA-Z])", f" {spoken} ", result)
    return result


def _convert_equals(text: str) -> str:
    """Convert = to 'equals' when it appears as a relation (not inside commands)."""
    text = re.sub(r"(?<!=)\s*=\s*(?!=)", " equals ", text)
    return text


def _cleanup(text: str) -> str:
    """Final cleanup: remove leftover braces, normalize whitespace."""
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\\", "")
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" ,.")
    return text.strip()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

# Conversion pipeline order matters: higher-structure patterns first.
_PIPELINE = [
    _convert_frac,
    _convert_sqrt,
    _convert_sum_prod,
    _convert_integral,
    _convert_log_entropy_patterns,
    _replace_named_functions,
    _replace_greek,
    _replace_symbols,
    _convert_subscript_superscript,
    _convert_equals,
    _cleanup,
]


def convert(latex: str) -> MathSpeechResult:
    """Convert a LaTeX math expression to natural spoken English."""
    original = latex.strip()
    if not original:
        return MathSpeechResult(original_latex=original, spoken="")

    result = original
    for step in _PIPELINE:
        result = step(result)

    return MathSpeechResult(original_latex=original, spoken=result, confidence=1.0)


def convert_inline(text: str) -> str:
    """Convert all inline $...$ math in a text string to spoken form."""
    def _replace_match(m: re.Match) -> str:
        return convert(m.group(1)).spoken

    # Display math first ($$...$$)
    text = re.sub(r"\$\$(.+?)\$\$", _replace_match, text, flags=re.DOTALL)
    # Then inline ($...$)
    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", _replace_match, text)
    return text
