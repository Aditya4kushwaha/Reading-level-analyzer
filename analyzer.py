"""
analyzer.py - Core Analysis Engine
Integrates LangChain + Google Gemini to classify text reading difficulty.

Chain architecture:
    PromptTemplate → ChatGoogleGenerativeAI → JsonOutputParser
    (wrapped as a RunnableSequence via the | pipe operator)
"""

import json
import os
import re
from typing import Optional

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableSequence

from prompts import READING_LEVEL_PROMPT, COMPARISON_PROMPT
from utils import truncate_text, sanitise_text

# Load environment variables from .env
load_dotenv()


# ---------------------------------------------------------------------------
# Helper – strip markdown fences that Gemini sometimes wraps JSON in
# ---------------------------------------------------------------------------

def _strip_fences(text: str) -> str:
    """Remove ```json … ``` or ``` … ``` wrappers if present."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


# ---------------------------------------------------------------------------
# ReadingLevelAnalyzer
# ---------------------------------------------------------------------------

class ReadingLevelAnalyzer:
    """
    Wraps a LangChain RunnableSequence for reading-level classification.

    Usage:
        analyzer = ReadingLevelAnalyzer()
        result   = analyzer.analyze("Some text …")
    """

    MODEL_NAME   = "gemini-2.5-flash"
    TEMPERATURE  = 0.2   # low temperature → deterministic JSON output
    MAX_TOKENS   = 1024

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY", "")
        self._chain: Optional[RunnableSequence] = None
        self._compare_chain: Optional[RunnableSequence] = None

    # ------------------------------------------------------------------
    # Internal chain builders
    # ------------------------------------------------------------------

    def _build_chain(self) -> RunnableSequence:
        """Build (or return cached) single-text analysis chain."""
        if self._chain is None:
            llm = ChatGoogleGenerativeAI(
                model=self.MODEL_NAME,
                google_api_key=self.api_key,
                temperature=self.TEMPERATURE,
            )
            # Pipe: prompt → LLM → JSON parser
            # We use a custom parser wrapper to handle fence stripping
            self._chain = READING_LEVEL_PROMPT | llm | _GeminiJsonParser()
        return self._chain

    def _build_compare_chain(self) -> RunnableSequence:
        """Build (or return cached) comparison chain."""
        if self._compare_chain is None:
            llm = ChatGoogleGenerativeAI(
                model=self.MODEL_NAME,
                google_api_key=self.api_key,
                temperature=self.TEMPERATURE,
            )
            self._compare_chain = COMPARISON_PROMPT | llm | _GeminiJsonParser()
        return self._compare_chain

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate_api_key(self) -> tuple[bool, str]:
        """
        Send a minimal request to verify the API key is valid.

        Returns:
            (True, "") on success
            (False, error_message) on failure
        """
        if not self.api_key or self.api_key == "your_api_key":
            return False, "API key not set. Add GOOGLE_API_KEY to your .env file."
        try:
            chain  = self._build_chain()
            result = chain.invoke({"text": "Hello, this is a test."})
            if isinstance(result, dict) and "level" in result:
                return True, ""
            return True, ""   # any response without exception = valid key
        except Exception as exc:
            msg = str(exc)
            if "API_KEY_INVALID" in msg or "invalid" in msg.lower():
                return False, "Invalid API key."
            if "quota" in msg.lower():
                return False, "API quota exceeded."
            return False, f"Connection error: {msg}"

    def analyze(self, text: str) -> dict:
        """
        Analyse a single piece of text.

        Args:
            text: Raw input text (will be sanitised and truncated automatically)

        Returns:
            dict with keys: level, confidence, reason, suggestions

        Raises:
            ValueError: for empty/short text
            RuntimeError: for API or parsing failures
        """
        text = sanitise_text(text)
        if not text:
            raise ValueError("Text is empty after sanitisation.")
        if len(text.split()) < 10:
            raise ValueError("Text is too short (minimum 10 words required).")

        # Truncate to avoid token limits (~8 000 chars ≈ 2 000 tokens)
        text = truncate_text(text, max_chars=8000)

        try:
            chain  = self._build_chain()
            result = chain.invoke({"text": text})
        except Exception as exc:
            raise RuntimeError(f"Gemini API error: {exc}") from exc

        return _validate_result(result)

    def compare(self, text_a: str, text_b: str) -> dict:
        """
        Compare two texts side-by-side.

        Returns:
            dict with keys: text_a, text_b (each a full analysis), comparison_summary
        """
        text_a = sanitise_text(truncate_text(text_a, max_chars=4000))
        text_b = sanitise_text(truncate_text(text_b, max_chars=4000))

        for label, t in [("Text A", text_a), ("Text B", text_b)]:
            if not t or len(t.split()) < 10:
                raise ValueError(f"{label} is too short (minimum 10 words).")

        try:
            chain  = self._build_compare_chain()
            result = chain.invoke({"text_a": text_a, "text_b": text_b})
        except Exception as exc:
            raise RuntimeError(f"Gemini API error: {exc}") from exc

        # Validate sub-results
        if "text_a" in result:
            result["text_a"] = _validate_result(result["text_a"])
        if "text_b" in result:
            result["text_b"] = _validate_result(result["text_b"])

        return result


# ---------------------------------------------------------------------------
# Custom JSON output parser with fence-stripping
# ---------------------------------------------------------------------------

class _GeminiJsonParser(JsonOutputParser):
    """
    JsonOutputParser subclass that strips markdown code fences before parsing.
    Gemini occasionally wraps JSON in ```json … ```.
    """

    def parse(self, text: str) -> dict:
        if hasattr(text, "content"):
            text = text.content          # unwrap AIMessage if necessary
        text = _strip_fences(str(text))
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Last-resort: try the parent parser (may raise)
            return super().parse(text)


# ---------------------------------------------------------------------------
# Result validation / normalisation
# ---------------------------------------------------------------------------

VALID_LEVELS = {"Easy", "Medium", "Advanced"}

def _validate_result(result: dict) -> dict:
    """
    Ensure the API result conforms to the expected schema.
    Applies sensible defaults for missing or malformed fields.
    """
    if not isinstance(result, dict):
        raise RuntimeError(f"Unexpected API response type: {type(result)}")

    # Normalise level
    level = str(result.get("level", "Medium")).strip().title()
    if level not in VALID_LEVELS:
        level = "Medium"

    # Normalise confidence to int
    raw_conf = result.get("confidence", 75)
    if isinstance(raw_conf, str):
        raw_conf = re.sub(r"[^0-9]", "", raw_conf)
        raw_conf = int(raw_conf) if raw_conf else 75
    confidence = max(0, min(100, int(raw_conf)))

    # Normalise suggestions to list
    suggestions = result.get("suggestions", [])
    if isinstance(suggestions, str):
        suggestions = [suggestions]
    suggestions = [str(s).strip() for s in suggestions if s]

    return {
        "level":       level,
        "confidence":  confidence,
        "reason":      str(result.get("reason", "No explanation provided.")),
        "suggestions": suggestions,
    }
