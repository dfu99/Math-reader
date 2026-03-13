"""Generate training data for a LaTeX-to-speech seq2seq model.

When the rule-based converter in math_to_speech.py doesn't handle an expression,
we need a learned model. This module generates (latex, spoken_english) pairs
from templates and augmentation.

Data sources:
1. Template-based generation: programmatically create LaTeX + ground-truth speech
2. Crawled arXiv papers: extract math blocks and pair with context
3. Manual annotations: gold-standard human-written speech for complex expressions

The output dataset can train a small seq2seq model (e.g., T5-small, BART)
that maps LaTeX -> spoken English.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingExample:
    latex: str
    spoken: str
    category: str  # sum, integral, fraction, subscript, etc.


# ---------------------------------------------------------------------------
# Template-based data generation
# ---------------------------------------------------------------------------

_VARIABLES = list("xyzabcnmkpq")
_SUBSCRIPTS = ["i", "j", "k", "n", "m", "t"]
_NUMBERS = list(range(0, 20)) + [100, 1000]
_GREEK = [
    ("\\alpha", "alpha"), ("\\beta", "beta"), ("\\gamma", "gamma"),
    ("\\delta", "delta"), ("\\sigma", "sigma"), ("\\theta", "theta"),
    ("\\mu", "mu"), ("\\lambda", "lambda"), ("\\epsilon", "epsilon"),
    ("\\phi", "fie"), ("\\psi", "sigh"), ("\\omega", "omega"),
]


def _gen_fractions(n: int = 500) -> list[TrainingExample]:
    examples = []
    for _ in range(n):
        num_var = random.choice(_VARIABLES)
        den_var = random.choice(_VARIABLES)
        latex = f"\\frac{{{num_var}}}{{{den_var}}}"
        spoken = f"{num_var} over {den_var}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="fraction"))

        # Numeric fractions
        a, b = random.choice(_NUMBERS), random.choice(range(1, 20))
        latex = f"\\frac{{{a}}}{{{b}}}"
        spoken = f"{a} over {b}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="fraction"))

    return examples


def _gen_sums(n: int = 500) -> list[TrainingExample]:
    examples = []
    for _ in range(n):
        idx = random.choice(_SUBSCRIPTS)
        lower = random.choice([0, 1])
        upper_var = random.choice(["n", "N", "m", "M", "k", "K", "T"])
        body_var = random.choice(_VARIABLES)

        latex = f"\\sum_{{{idx}={lower}}}^{{{upper_var}}} {body_var}_{{{idx}}}"
        spoken = (
            f"the sum from {idx} equals {lower} to {upper_var} "
            f"of {body_var} sub {idx}"
        )
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="sum"))

    return examples


def _gen_integrals(n: int = 300) -> list[TrainingExample]:
    examples = []
    for _ in range(n):
        var = random.choice(_VARIABLES[:3])  # x, y, z
        lower = random.choice(["0", "a", "-\\infty"])
        upper = random.choice(["1", "b", "\\infty", "T"])
        func = random.choice(_VARIABLES[3:6])

        lower_spoken = lower.replace("-\\infty", "negative infinity").replace("\\infty", "infinity")
        upper_spoken = upper.replace("\\infty", "infinity")

        latex = f"\\int_{{{lower}}}^{{{upper}}} {func}({var}) d{var}"
        spoken = (
            f"the integral from {lower_spoken} to {upper_spoken} "
            f"of {func} of {var}, d {var}"
        )
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="integral"))

    return examples


def _gen_subscripts_superscripts(n: int = 500) -> list[TrainingExample]:
    examples = []
    for _ in range(n):
        base = random.choice(_VARIABLES)
        sub = random.choice(_SUBSCRIPTS)
        latex = f"{base}_{{{sub}}}"
        spoken = f"{base} sub {sub}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="subscript"))

        # Superscripts
        exp = random.choice(["2", "3", "n", "k", "-1", "T"])
        latex = f"{base}^{{{exp}}}"
        exp_spoken = {
            "2": "squared", "3": "cubed", "-1": "inverse", "T": "transpose"
        }.get(exp, f"to the {exp}")
        spoken = f"{base} {exp_spoken}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="superscript"))

    return examples


def _gen_greek_expressions(n: int = 300) -> list[TrainingExample]:
    examples = []
    for _ in range(n):
        g_latex, g_spoken = random.choice(_GREEK)
        sub = random.choice(_SUBSCRIPTS)
        latex = f"{g_latex}_{{{sub}}}"
        spoken = f"{g_spoken} sub {sub}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="greek"))

    return examples


def _gen_compound_expressions(n: int = 500) -> list[TrainingExample]:
    """Generate more complex combinations."""
    examples = []
    for _ in range(n):
        idx = random.choice(_SUBSCRIPTS)
        upper = random.choice(["n", "N", "T"])
        g_latex, g_spoken = random.choice(_GREEK)
        var = random.choice(_VARIABLES[:3])

        # sum of fractions
        latex = f"\\sum_{{{idx}=1}}^{{{upper}}} \\frac{{{var}_{{{idx}}}}}{{{upper}}}"
        spoken = (
            f"the sum from {idx} equals 1 to {upper} "
            f"of {var} sub {idx} over {upper}"
        )
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="compound"))

        # log probability
        latex = f"-\\log p({var}_{{{idx}}})"
        spoken = f"negative log the probability of {var} sub {idx}"
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="compound"))

        # Entropy
        latex = f"H({var}) = -\\sum_{{{idx}}} p({var}_{{{idx}}}) \\log p({var}_{{{idx}}})"
        spoken = (
            f"the entropy of {var} equals negative the sum over {idx} of "
            f"the probability of {var} sub {idx} times log the probability of {var} sub {idx}"
        )
        examples.append(TrainingExample(latex=latex, spoken=spoken, category="compound"))

    return examples


def generate_dataset(output_path: str | Path | None = None) -> list[TrainingExample]:
    """Generate the full training dataset."""
    random.seed(42)

    examples: list[TrainingExample] = []
    examples.extend(_gen_fractions())
    examples.extend(_gen_sums())
    examples.extend(_gen_integrals())
    examples.extend(_gen_subscripts_superscripts())
    examples.extend(_gen_greek_expressions())
    examples.extend(_gen_compound_expressions())

    random.shuffle(examples)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            for ex in examples:
                f.write(json.dumps({
                    "latex": ex.latex,
                    "spoken": ex.spoken,
                    "category": ex.category,
                }) + "\n")
        print(f"Generated {len(examples)} training examples -> {output_path}")

    return examples


if __name__ == "__main__":
    generate_dataset("data/math_speech_train.jsonl")
