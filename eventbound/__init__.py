"""EventBound-Lit: typed narrative transition targets with surface controls (AAAI-27)."""
from .data import TARGETS, load_gaps, load_labels, load_passages, load_scores, load_sentences, signal
from .metrics import auprc, localization_f1, nauprc, paired_test

__version__ = "1.0.0"
__all__ = ["TARGETS", "load_gaps", "load_labels", "load_passages", "load_scores", "load_sentences", "signal",
           "auprc", "localization_f1", "nauprc", "paired_test"]
