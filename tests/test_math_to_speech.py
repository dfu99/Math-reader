"""Tests for the math-to-speech converter.

These test the exact pain points: sums read as 'sigma', fractions read as
syntax, subscripts spelled out character-by-character, etc.
"""

import pytest
from math_reader.converters.math_to_speech import convert, convert_inline


class TestFractions:
    def test_simple_fraction(self):
        result = convert(r"\frac{a}{b}")
        assert "a over b" in result.spoken

    def test_numeric_fraction(self):
        result = convert(r"\frac{1}{2}")
        assert "1 over 2" in result.spoken

    def test_nested_fraction(self):
        result = convert(r"\frac{\frac{a}{b}}{c}")
        assert "over" in result.spoken
        assert "c" in result.spoken


class TestSums:
    def test_basic_sum(self):
        result = convert(r"\sum_{i=1}^{n} x_i")
        spoken = result.spoken.lower()
        assert "sum" in spoken
        assert "i equals 1" in spoken or "i = 1" in spoken
        assert "n" in spoken

    def test_sum_not_sigma(self):
        """The whole point: don't say 'sigma'."""
        result = convert(r"\sum_{i=1}^{n} x_i")
        assert "sigma" not in result.spoken.lower()

    def test_product(self):
        result = convert(r"\prod_{i=1}^{n} x_i")
        assert "product" in result.spoken.lower()


class TestIntegrals:
    def test_definite_integral(self):
        result = convert(r"\int_{0}^{1} f(x) dx")
        spoken = result.spoken.lower()
        assert "integral" in spoken
        assert "0" in spoken
        assert "1" in spoken

    def test_double_integral(self):
        result = convert(r"\iint f(x,y) dx dy")
        assert "double integral" in result.spoken.lower()


class TestGreekLetters:
    def test_alpha(self):
        result = convert(r"\alpha")
        assert "alpha" in result.spoken.lower()

    def test_sigma_standalone(self):
        """Standalone sigma (not sum) should say sigma."""
        result = convert(r"\sigma")
        assert "sigma" in result.spoken.lower()

    def test_theta(self):
        result = convert(r"\theta")
        assert "theta" in result.spoken.lower()


class TestSubscriptsSuperscripts:
    def test_subscript(self):
        result = convert(r"x_{i}")
        assert "x sub i" in result.spoken.lower()

    def test_squared(self):
        result = convert(r"x^{2}")
        assert "squared" in result.spoken.lower()

    def test_cubed(self):
        result = convert(r"x^{3}")
        assert "cubed" in result.spoken.lower()

    def test_inverse(self):
        result = convert(r"A^{-1}")
        assert "inverse" in result.spoken.lower()

    def test_transpose(self):
        result = convert(r"A^{T}")
        assert "transpose" in result.spoken.lower()


class TestSqrt:
    def test_square_root(self):
        result = convert(r"\sqrt{x}")
        assert "square root" in result.spoken.lower()

    def test_nth_root(self):
        result = convert(r"\sqrt[3]{x}")
        assert "root" in result.spoken.lower()


class TestSymbols:
    def test_leq(self):
        result = convert(r"x \leq y")
        assert "less than or equal to" in result.spoken.lower()

    def test_infinity(self):
        result = convert(r"\infty")
        assert "infinity" in result.spoken.lower()

    def test_implies(self):
        result = convert(r"A \Rightarrow B")
        assert "implies" in result.spoken.lower()


class TestInlineMath:
    def test_inline_conversion(self):
        text = r"The value $\frac{a}{b}$ is important."
        result = convert_inline(text)
        assert "a over b" in result
        assert "$" not in result

    def test_multiple_inline(self):
        text = r"Given $x^{2}$ and $\alpha$, we see..."
        result = convert_inline(text)
        assert "squared" in result
        assert "alpha" in result


class TestNoParenthesisSyntax:
    """Ensure we never read out parenthesis syntax."""

    def test_no_left_paren_word(self):
        result = convert(r"\left( x + y \right)")
        assert "left parenthesis" not in result.spoken.lower()
        assert "right parenthesis" not in result.spoken.lower()

    def test_no_backslash_in_output(self):
        result = convert(r"\sum_{i=1}^{n} \frac{x_i}{n}")
        assert "\\" not in result.spoken


class TestNamedFunctions:
    def test_log(self):
        result = convert(r"\log x")
        assert "log" in result.spoken.lower()

    def test_sin(self):
        result = convert(r"\sin \theta")
        assert "sine" in result.spoken.lower()

    def test_limit(self):
        result = convert(r"\lim")
        assert "limit" in result.spoken.lower()
