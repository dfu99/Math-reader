"""Tests for special notation conversion."""

from math_reader.converters.notation import convert_notation


class TestFunctionApplication:
    def test_probability_conditional(self):
        result = convert_notation("p(x|y)")
        assert "probability" in result.lower()
        assert "given" in result.lower()

    def test_probability_simple(self):
        result = convert_notation("p(x)")
        assert "probability" in result.lower()

    def test_capital_p_conditional(self):
        result = convert_notation("P(A|B)")
        assert "probability" in result.lower()
        assert "given" in result.lower()


class TestBigO:
    def test_big_o(self):
        result = convert_notation("O(n)")
        assert "order" in result.lower()

    def test_big_o_complex(self):
        result = convert_notation("O(n log n)")
        assert "order" in result.lower()


class TestCitations:
    def test_single_citation_removed(self):
        result = convert_notation("As shown [1], the method works.")
        assert "[1]" not in result

    def test_multi_citation_removed(self):
        result = convert_notation("Prior work [2, 5, 13] established...")
        assert "[" not in result


class TestNorms:
    def test_norm(self):
        result = convert_notation("||x||")
        assert "norm" in result.lower()

    def test_abs_value(self):
        result = convert_notation("|x|")
        assert "absolute value" in result.lower()


class TestSectionRefs:
    def test_section_ref(self):
        result = convert_notation("Section 3.2 describes")
        assert "3 point 2" in result
