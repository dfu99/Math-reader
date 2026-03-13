"""Integration tests for the full pipeline."""

from math_reader.pipeline import Pipeline, PipelineConfig


class TestPipeline:
    def test_basic_text(self):
        pipe = Pipeline()
        result = pipe.process_text("Hello world.")
        assert result.spoken_text == "Hello world."

    def test_math_conversion(self):
        pipe = Pipeline()
        text = r"The sum $\sum_{i=1}^{n} x_i$ converges."
        result = pipe.process_text(text)
        assert "sum" in result.spoken_text.lower()
        assert "$" not in result.spoken_text

    def test_abbreviation_expansion(self):
        pipe = Pipeline()
        text = "We fine-tuned the LLM using RLHF on GPU clusters."
        result = pipe.process_text(text)
        assert "large language model" in result.spoken_text.lower()

    def test_combined(self):
        pipe = Pipeline()
        text = (
            "Large Language Models (LLM) achieve SOTA performance. "
            r"The loss is $\frac{1}{n} \sum_{i=1}^{n} L_i$."
        )
        result = pipe.process_text(text)
        spoken = result.spoken_text.lower()
        assert "large language model" in spoken
        assert "sum" in spoken
        assert "$" not in result.spoken_text
        assert "\\" not in result.spoken_text

    def test_abbreviation_from_paper(self):
        pipe = Pipeline()
        text = "Atomic Force Microscopy (AFM) is used. We apply AFM to the sample."
        result = pipe.process_text(text)
        assert "atomic force microscopy" in result.spoken_text.lower()

    def test_disabled_math(self):
        config = PipelineConfig(convert_math=False)
        pipe = Pipeline(config)
        text = r"The value $x^{2}$ matters."
        result = pipe.process_text(text)
        # Math should NOT be converted
        assert "$" in result.spoken_text or "x^" in result.spoken_text

    def test_notation_handling(self):
        pipe = Pipeline()
        text = "The complexity is O(n log n) as shown [1, 2]."
        result = pipe.process_text(text)
        assert "order" in result.spoken_text.lower()
        assert "[" not in result.spoken_text


class TestPipelineWithExtraAbbreviations:
    def test_extra_abbreviations(self):
        config = PipelineConfig(
            extra_abbreviations={"MARL": "multi-agent reinforcement learning"}
        )
        pipe = Pipeline(config)
        text = "MARL is a challenging problem."
        result = pipe.process_text(text)
        assert "multi-agent reinforcement learning" in result.spoken_text.lower()
