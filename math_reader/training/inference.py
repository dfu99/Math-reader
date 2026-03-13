"""Inference with a trained LaTeX-to-speech model.

Used as a fallback when the rule-based converter has low confidence.
"""

from __future__ import annotations

from pathlib import Path


class MathSpeechModel:
    """Wrapper for the trained T5 model for LaTeX -> spoken English."""

    def __init__(self, model_path: str | Path):
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        self.model_path = Path(model_path)
        self.tokenizer = T5Tokenizer.from_pretrained(str(self.model_path))
        self.model = T5ForConditionalGeneration.from_pretrained(str(self.model_path))
        self.model.eval()

    def convert(self, latex: str, max_length: int = 128) -> str:
        """Convert a LaTeX expression to spoken English."""
        import torch

        input_text = f"latex to speech: {latex}"
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            max_length=max_length,
            truncation=True,
        )

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4,
                early_stopping=True,
            )

        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
