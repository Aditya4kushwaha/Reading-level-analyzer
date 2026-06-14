"""
utils.py - Utility Functions for Reading Level Analyzer
Provides text statistics (via textstat/nltk) and PDF text extraction.
"""

import re
import io
from typing import Optional

import nltk
import textstat

# ---------------------------------------------------------------------------
# NLTK data download (silent, one-time)
# ---------------------------------------------------------------------------
for _pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Text Statistics
# ---------------------------------------------------------------------------

def compute_text_statistics(text: str) -> dict:
    """
    Compute a rich set of readability statistics for the given text.

    Returns a dict with human-friendly keys ready for display in the UI.
    """
    if not text or not text.strip():
        return {}

    # Basic counts
    word_count      = len(text.split())
    char_count      = len(text)
    char_no_spaces  = len(text.replace(" ", ""))

    # Sentence count via nltk (falls back to period-splitting)
    try:
        sentences   = nltk.sent_tokenize(text)
        sent_count  = len(sentences)
    except Exception:
        sent_count  = max(1, text.count(".") + text.count("!") + text.count("?"))

    avg_sent_len    = round(word_count / max(sent_count, 1), 1)

    # Syllable & grade metrics via textstat
    syllable_count  = textstat.syllable_count(text)
    avg_syllables   = round(syllable_count / max(word_count, 1), 2)

    flesch_ease     = round(textstat.flesch_reading_ease(text), 1)
    flesch_grade    = round(textstat.flesch_kincaid_grade(text), 1)
    gunning_fog     = round(textstat.gunning_fog(text), 1)
    smog_index      = round(textstat.smog_index(text), 1)
    dale_chall      = round(textstat.dale_chall_readability_score(text), 1)
    auto_index      = round(textstat.automated_readability_index(text), 1)

    # Vocabulary richness (type-token ratio)
    words_lower = [w.lower() for w in re.findall(r"\b[a-zA-Z]+\b", text)]
    unique_words = len(set(words_lower))
    ttr          = round(unique_words / max(len(words_lower), 1), 3)

    # Paragraph count
    para_count = len([p for p in text.split("\n\n") if p.strip()])

    return {
        "Word Count":              word_count,
        "Character Count":         char_count,
        "Characters (no spaces)":  char_no_spaces,
        "Sentence Count":          sent_count,
        "Paragraph Count":         para_count,
        "Avg Sentence Length":     f"{avg_sent_len} words",
        "Avg Syllables/Word":      avg_syllables,
        "Unique Words":            unique_words,
        "Vocabulary Richness":     f"{ttr:.1%}",
        "Flesch Reading Ease":     flesch_ease,
        "Flesch-Kincaid Grade":    flesch_grade,
        "Gunning Fog Index":       gunning_fog,
        "SMOG Index":              smog_index,
        "Dale-Chall Score":        dale_chall,
        "Auto Readability Index":  auto_index,
    }


def flesch_ease_label(score: float) -> str:
    """Return a human label for a Flesch Reading Ease score."""
    if score >= 90:
        return "Very Easy"
    elif score >= 80:
        return "Easy"
    elif score >= 70:
        return "Fairly Easy"
    elif score >= 60:
        return "Standard"
    elif score >= 50:
        return "Fairly Difficult"
    elif score >= 30:
        return "Difficult"
    else:
        return "Very Confusing"


# ---------------------------------------------------------------------------
# PDF text extraction
# ---------------------------------------------------------------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract plain text from a PDF file supplied as raw bytes.

    Tries pypdf first; falls back to pdfminer if available.
    Raises RuntimeError if no PDF library is installed.
    """
    # --- attempt pypdf ---
    try:
        import pypdf  # noqa: F401  (imported for version check)
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages  = [page.extract_text() or "" for page in reader.pages]
        text   = "\n\n".join(pages).strip()
        if text:
            return text
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"pypdf failed: {exc}") from exc

    # --- fallback: pdfminer ---
    try:
        from pdfminer.high_level import extract_text as pm_extract

        text = pm_extract(io.BytesIO(file_bytes))
        if text and text.strip():
            return text.strip()
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"pdfminer failed: {exc}") from exc

    raise RuntimeError(
        "No PDF library available. Install pypdf or pdfminer.six:\n"
        "  pip install pypdf"
    )


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def truncate_text(text: str, max_chars: int = 8000) -> str:
    """Truncate text to a safe length for the API while preserving whole words."""
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    return (truncated[:last_space] if last_space > 0 else truncated) + " …"


def sanitise_text(text: str) -> str:
    """Remove control characters and normalise whitespace."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
