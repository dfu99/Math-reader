"""Tests for abbreviation expansion."""

from math_reader.converters.abbreviations import AbbreviationExpander


class TestKnownAbbreviations:
    def test_llm_expansion(self):
        expander = AbbreviationExpander()
        result = expander.expand("LLM")
        assert result == "large language model"

    def test_llms_plural(self):
        expander = AbbreviationExpander()
        result = expander.expand("LLMs")
        assert "large language model" in result
        assert result.endswith("s")

    def test_afm(self):
        expander = AbbreviationExpander()
        result = expander.expand("AFM")
        assert result == "atomic force microscopy"

    def test_ie(self):
        expander = AbbreviationExpander()
        result = expander.expand_text("i.e. this works")
        assert "that is" in result

    def test_et_al(self):
        expander = AbbreviationExpander()
        result = expander.expand_text("Smith et al. showed")
        assert "and others" in result


class TestPaperDefinedAbbreviations:
    def test_paper_defined_takes_priority(self):
        expander = AbbreviationExpander()
        expander.add_paper_definitions({"CNN": "Cable News Network"})
        result = expander.expand("CNN")
        assert result == "Cable News Network"

    def test_custom_abbreviation(self):
        expander = AbbreviationExpander()
        expander.add_paper_definitions({"MARL": "multi-agent reinforcement learning"})
        result = expander.expand("MARL")
        assert result == "multi-agent reinforcement learning"


class TestTextExpansion:
    def test_expand_in_sentence(self):
        expander = AbbreviationExpander()
        result = expander.expand_text("We trained an LLM using RLHF.")
        assert "large language model" in result
        assert "reinforcement learning from human feedback" in result

    def test_unknown_left_alone(self):
        expander = AbbreviationExpander()
        result = expander.expand_text("The XYZZY protocol is novel.")
        assert "XYZZY" in result
