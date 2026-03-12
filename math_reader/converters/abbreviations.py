"""Expand abbreviations, acronyms, and entity names for proper TTS pronunciation.

Solves problems like:
- "LLMs" being read as "L-L-M-S" instead of "large language models"
- "AFM" being spelled out instead of "atomic force microscopy"
- First occurrence gets the full expansion; subsequent uses get a natural shortened form.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Well-known abbreviations (domain: CS, ML, Physics, Biology, Chemistry)
# ---------------------------------------------------------------------------
KNOWN_ABBREVIATIONS: dict[str, str] = {
    # Machine Learning / AI
    "LLM": "large language model",
    "LLMs": "large language models",
    "NLP": "natural language processing",
    "NLU": "natural language understanding",
    "NLG": "natural language generation",
    "GPT": "G P T",
    "BERT": "BERT",
    "CNN": "convolutional neural network",
    "CNNs": "convolutional neural networks",
    "RNN": "recurrent neural network",
    "RNNs": "recurrent neural networks",
    "LSTM": "long short-term memory",
    "GAN": "generative adversarial network",
    "GANs": "generative adversarial networks",
    "VAE": "variational autoencoder",
    "VAEs": "variational autoencoders",
    "RL": "reinforcement learning",
    "RLHF": "reinforcement learning from human feedback",
    "DPO": "direct preference optimization",
    "SFT": "supervised fine-tuning",
    "MLP": "multi-layer perceptron",
    "SGD": "stochastic gradient descent",
    "ADAM": "Adam",
    "KL": "K L",
    "MLE": "maximum likelihood estimation",
    "MAP": "maximum a posteriori",
    "EM": "expectation maximization",
    "PCA": "principal component analysis",
    "SVD": "singular value decomposition",
    "GPU": "G P U",
    "GPUs": "G P Us",
    "TPU": "T P U",
    "CPU": "C P U",
    "API": "A P I",
    "APIs": "A P Is",
    "FLOPS": "flops",
    "FLOPs": "flops",
    "SOTA": "state of the art",
    "BLEU": "BLEU",
    "ROUGE": "ROUGE",
    "MMLU": "M M L U",
    "ICL": "in-context learning",
    "CoT": "chain of thought",
    "RAG": "retrieval augmented generation",
    "LoRA": "LoRA",
    "QLoRA": "Q LoRA",
    "FFN": "feed-forward network",
    "MoE": "mixture of experts",

    # Statistics / Math
    "PDF": "probability density function",
    "CDF": "cumulative distribution function",
    "iid": "independently and identically distributed",
    "i.i.d.": "independently and identically distributed",
    "IID": "independently and identically distributed",
    "MSE": "mean squared error",
    "RMSE": "root mean squared error",
    "MAE": "mean absolute error",
    "OLS": "ordinary least squares",
    "GLM": "generalized linear model",
    "GMM": "Gaussian mixture model",
    "MCMC": "Markov chain Monte Carlo",
    "MDP": "Markov decision process",
    "HMM": "hidden Markov model",

    # Physics
    "QM": "quantum mechanics",
    "QFT": "quantum field theory",
    "QED": "quantum electrodynamics",
    "QCD": "quantum chromodynamics",
    "GR": "general relativity",
    "SR": "special relativity",
    "EM": "electromagnetic",
    "AFM": "atomic force microscopy",
    "STM": "scanning tunneling microscopy",
    "SEM": "scanning electron microscopy",
    "TEM": "transmission electron microscopy",
    "XRD": "X-ray diffraction",
    "NMR": "nuclear magnetic resonance",
    "DFT": "density functional theory",

    # Biology
    "DNA": "D N A",
    "RNA": "R N A",
    "mRNA": "messenger R N A",
    "PCR": "P C R",
    "CRISPR": "CRISPR",
    "ATP": "A T P",

    # General academic
    "i.e.": "that is",
    "e.g.": "for example",
    "et al.": "and others",
    "etc.": "etcetera",
    "cf.": "compare",
    "vs.": "versus",
    "w.r.t.": "with respect to",
    "s.t.": "such that",
    "Fig.": "figure",
    "Eq.": "equation",
    "Eqs.": "equations",
    "Tab.": "table",
    "Sec.": "section",
    "Ref.": "reference",
    "Refs.": "references",
    "Thm.": "theorem",
    "Def.": "definition",
    "Prop.": "proposition",
    "Cor.": "corollary",
    "Lem.": "lemma",
}


@dataclass
class AbbreviationExpander:
    """Stateful expander that tracks which abbreviations have been introduced."""

    known: dict[str, str] = field(default_factory=lambda: dict(KNOWN_ABBREVIATIONS))
    paper_defined: dict[str, str] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set)

    def add_paper_definitions(self, defs: dict[str, str]) -> None:
        """Add abbreviations discovered in the paper itself (these take priority)."""
        self.paper_defined.update(defs)

    def lookup(self, abbr: str) -> str | None:
        """Look up the expansion for an abbreviation."""
        # Paper-defined abbreviations take priority
        if abbr in self.paper_defined:
            return self.paper_defined[abbr]
        if abbr in self.known:
            return self.known[abbr]
        # Handle plurals: "LLMs" -> "LLM" + "s"
        if abbr.endswith("s") and abbr[:-1] in self.known:
            base_expansion = self.known[abbr[:-1]]
            return base_expansion + "s"
        if abbr.endswith("s") and abbr[:-1] in self.paper_defined:
            base_expansion = self.paper_defined[abbr[:-1]]
            return base_expansion + "s"
        return None

    def expand(self, abbr: str) -> str:
        """Expand an abbreviation, tracking first-use."""
        expansion = self.lookup(abbr)
        if expansion is None:
            return abbr  # Unknown, leave as-is

        if abbr not in self._seen:
            self._seen.add(abbr)
            return expansion
        return expansion

    def expand_text(self, text: str) -> str:
        """Expand all known abbreviations in a text string."""
        # Sort by length descending to match longer abbreviations first
        all_abbrs = set(self.known.keys()) | set(self.paper_defined.keys())
        sorted_abbrs = sorted(all_abbrs, key=len, reverse=True)

        result = text
        for abbr in sorted_abbrs:
            escaped = re.escape(abbr)
            # For abbreviations with dots/special chars, use lookahead/behind for spacing
            if re.search(r"[^a-zA-Z]", abbr):
                # Match the literal string with optional word boundary or start/end
                pattern = re.compile(r"(?<![a-zA-Z])" + escaped + r"(?![a-zA-Z])")
            else:
                pattern = re.compile(r"\b" + escaped + r"\b")
            matches = list(pattern.finditer(result))
            # Process matches in reverse order to preserve positions
            for m in reversed(matches):
                expanded = self.expand(abbr)
                result = result[: m.start()] + expanded + result[m.end() :]

        return result
