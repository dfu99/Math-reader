"""Tests for PDF/text extraction."""

from math_reader.extractors.pdf_extractor import (
    _extract_abbreviation_definitions,
    _classify_blocks,
    extract_from_text,
)


class TestAbbreviationDetection:
    def test_detect_long_form_first(self):
        text = "Large Language Model (LLM) is used."
        abbrevs = _extract_abbreviation_definitions(text)
        assert "LLM" in abbrevs
        assert abbrevs["LLM"] == "Large Language Model"

    def test_detect_abbrev_first(self):
        text = "AFM (Atomic Force Microscopy) is a technique."
        abbrevs = _extract_abbreviation_definitions(text)
        assert "AFM" in abbrevs
        assert abbrevs["AFM"] == "Atomic Force Microscopy"

    def test_multiple_definitions(self):
        text = (
            "Natural Language Processing (NLP) and "
            "Reinforcement Learning (RL) are subfields."
        )
        abbrevs = _extract_abbreviation_definitions(text)
        assert "NLP" in abbrevs
        assert "RL" in abbrevs


class TestBlockClassification:
    def test_prose_only(self):
        blocks = _classify_blocks("This is plain text.")
        assert len(blocks) == 1
        assert blocks[0].block_type == "prose"

    def test_display_math(self):
        text = "Before. $$x^2 + y^2$$ After."
        blocks = _classify_blocks(text)
        assert any(b.block_type == "math" for b in blocks)

    def test_mixed(self):
        text = r"Intro. $$\sum_{i=1}^{n} x_i$$ Conclusion."
        blocks = _classify_blocks(text)
        types = [b.block_type for b in blocks]
        assert "prose" in types
        assert "math" in types


class TestExtractFromText:
    def test_basic_extraction(self):
        content = extract_from_text("Title\n\nBody text here.")
        assert content.title == "Title"
        assert len(content.blocks) >= 1

    def test_abbreviation_detection_in_extraction(self):
        text = "Title\nMachine Learning (ML) is great."
        content = extract_from_text(text)
        assert "ML" in content.abbreviations_defined
