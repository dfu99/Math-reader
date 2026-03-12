"""Extract text and LaTeX math from PDF academic papers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TextBlock:
    """A chunk of extracted text with metadata."""

    text: str
    block_type: str = "prose"  # prose | math | heading | caption
    page: int = 0


@dataclass
class PaperContent:
    """Full extracted content of a paper."""

    title: str = ""
    blocks: list[TextBlock] = field(default_factory=list)
    abbreviations_defined: dict[str, str] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


# Pattern for inline LaTeX: $...$ but not $$...$$
_INLINE_MATH = re.compile(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)")
# Pattern for display math: $$...$$ or \[...\]  or \begin{equation}...\end{equation}
_DISPLAY_MATH = re.compile(
    r"\$\$(.+?)\$\$"
    r"|\\\\?\[(.+?)\\\\?\]"
    r"|\\begin\{(?:equation|align|gather|multline)\*?\}(.+?)\\end\{(?:equation|align|gather|multline)\*?\}",
    re.DOTALL,
)
# Pattern for abbreviation definitions: "Atomic Force Microscopy (AFM)" or "AFM (Atomic Force Microscopy)"
_ABBR_DEF = re.compile(
    r"([A-Z][a-zA-Z\s\-]+(?:[A-Z][a-z]+)+)\s*\(([A-Z]{2,})\)"
    r"|([A-Z]{2,})\s*\(([A-Z][a-zA-Z\s\-]+(?:\s[A-Za-z]+)+)\)"
)


def _extract_abbreviation_definitions(text: str) -> dict[str, str]:
    """Find abbreviation definitions in text like 'Large Language Model (LLM)'."""
    abbrevs: dict[str, str] = {}
    for m in _ABBR_DEF.finditer(text):
        if m.group(1) and m.group(2):
            abbrevs[m.group(2)] = m.group(1).strip()
        elif m.group(3) and m.group(4):
            abbrevs[m.group(3)] = m.group(4).strip()
    return abbrevs


def _classify_blocks(text: str) -> list[TextBlock]:
    """Split text into typed blocks (prose vs math)."""
    blocks: list[TextBlock] = []
    last_end = 0

    # First handle display math
    for m in _DISPLAY_MATH.finditer(text):
        if m.start() > last_end:
            prose = text[last_end : m.start()].strip()
            if prose:
                blocks.append(TextBlock(text=prose, block_type="prose"))
        math_content = m.group(1) or m.group(2) or m.group(3)
        if math_content:
            blocks.append(TextBlock(text=math_content.strip(), block_type="math"))
        last_end = m.end()

    if last_end < len(text):
        remainder = text[last_end:].strip()
        if remainder:
            blocks.append(TextBlock(text=remainder, block_type="prose"))

    return blocks if blocks else [TextBlock(text=text, block_type="prose")]


def extract_from_pdf(path: str | Path) -> PaperContent:
    """Extract structured content from a PDF file."""
    import pdfplumber

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    content = PaperContent()
    full_text_parts: list[str] = []

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_text = page.extract_text() or ""
            full_text_parts.append(page_text)

            if i == 0 and page_text:
                lines = page_text.strip().split("\n")
                if lines:
                    content.title = lines[0].strip()

            for block in _classify_blocks(page_text):
                block.page = i + 1
                content.blocks.append(block)

    full_text = "\n".join(full_text_parts)
    content.abbreviations_defined = _extract_abbreviation_definitions(full_text)
    return content


def extract_from_text(text: str) -> PaperContent:
    """Extract structured content from raw text (for testing or non-PDF input)."""
    content = PaperContent()
    content.abbreviations_defined = _extract_abbreviation_definitions(text)
    content.blocks = _classify_blocks(text)
    lines = text.strip().split("\n")
    if lines:
        content.title = lines[0].strip()
    return content
