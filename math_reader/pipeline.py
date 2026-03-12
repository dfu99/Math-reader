"""Text preprocessing pipeline – the core orchestrator.

Takes raw academic text (with LaTeX math, abbreviations, notation) and produces
clean, naturally spoken English suitable for any TTS engine.

Pipeline stages:
1. Extract text blocks from PDF (or raw text)
2. Expand abbreviations / acronyms using paper-defined + known dictionaries
3. Convert mathematical notation to spoken English
4. Convert special notation (citations, function application, Big-O, etc.)
5. Final cleanup (normalize whitespace, remove artifacts)

The output is plain English text that any TTS engine can read without butchering.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from math_reader.converters.abbreviations import AbbreviationExpander
from math_reader.converters.math_to_speech import convert as convert_math, convert_inline
from math_reader.converters.notation import convert_notation
from math_reader.extractors.pdf_extractor import (
    PaperContent,
    TextBlock,
    extract_from_pdf,
    extract_from_text,
)


@dataclass
class PipelineConfig:
    """Configuration for the preprocessing pipeline."""

    expand_abbreviations: bool = True
    convert_math: bool = True
    convert_notation: bool = True
    read_citations: bool = False  # Most people don't want "[1]" read aloud
    extra_abbreviations: dict[str, str] = field(default_factory=dict)


@dataclass
class ProcessedText:
    """Output of the pipeline."""

    title: str
    spoken_text: str
    blocks: list[str]  # individual paragraphs/sections for chunked TTS


class Pipeline:
    """The main text preprocessing pipeline."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.abbreviation_expander = AbbreviationExpander()
        if self.config.extra_abbreviations:
            self.abbreviation_expander.add_paper_definitions(self.config.extra_abbreviations)

    def process_pdf(self, path: str | Path) -> ProcessedText:
        """Process a PDF file through the full pipeline."""
        content = extract_from_pdf(path)
        return self._process_content(content)

    def process_text(self, text: str) -> ProcessedText:
        """Process raw text through the full pipeline."""
        content = extract_from_text(text)
        return self._process_content(content)

    def _process_content(self, content: PaperContent) -> ProcessedText:
        """Run the full pipeline on extracted content."""
        # Load paper-defined abbreviations
        if content.abbreviations_defined:
            self.abbreviation_expander.add_paper_definitions(content.abbreviations_defined)

        spoken_blocks: list[str] = []

        for block in content.blocks:
            text = block.text

            if block.block_type == "math":
                if self.config.convert_math:
                    text = convert_math(text).spoken
            else:
                # For prose blocks, handle inline math
                if self.config.convert_math:
                    text = convert_inline(text)

                # Expand abbreviations
                if self.config.expand_abbreviations:
                    text = self.abbreviation_expander.expand_text(text)

                # Convert notation patterns
                if self.config.convert_notation:
                    text = convert_notation(text)

            # Final cleanup
            text = self._cleanup(text)
            if text:
                spoken_blocks.append(text)

        title = content.title
        if self.config.expand_abbreviations and title:
            title = self.abbreviation_expander.expand_text(title)

        full_spoken = "\n\n".join(spoken_blocks)

        return ProcessedText(
            title=title,
            spoken_text=full_spoken,
            blocks=spoken_blocks,
        )

    @staticmethod
    def _cleanup(text: str) -> str:
        """Final text cleanup for TTS readability."""
        # Remove leftover LaTeX commands
        text = re.sub(r"\\[a-zA-Z]+", "", text)
        # Remove leftover braces
        text = text.replace("{", "").replace("}", "")
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)
        # Clean up punctuation spacing
        text = re.sub(r"\s+([.,;:!?])", r"\1", text)
        # Remove empty parentheses
        text = re.sub(r"\(\s*\)", "", text)
        return text.strip()
