"""
prompts.py - LangChain Prompt Templates for Reading Level Analyzer
Defines all prompts used for Gemini API interactions via LangChain.
"""

from langchain_core.prompts import PromptTemplate


# ---------------------------------------------------------------------------
# Primary analysis prompt
# ---------------------------------------------------------------------------
READING_LEVEL_TEMPLATE = """
You are an expert readability analyst with deep knowledge of linguistics, pedagogy,
and text comprehension research.

Analyze the provided text and classify its reading difficulty into one of:
  - Easy   (suitable for grades 1-6 / general public)
  - Medium  (suitable for grades 7-10 / high-school students)
  - Advanced (suitable for grades 11+ / college / professionals)

Consider all of the following dimensions:
  1. Vocabulary complexity – rare, technical, or domain-specific words
  2. Sentence structure   – average length, subordinate clauses, passive voice
  3. Technical terminology – jargon, acronyms, specialised concepts
  4. Conceptual depth      – abstract vs concrete ideas, assumed background knowledge
  5. Cohesion & coherence  – logical flow, use of transitions, paragraph organisation

Also provide:
  - A confidence score (0-100) expressing certainty about the classification
  - A detailed, human-readable reason (2-4 sentences) explaining the rating
  - 3-5 actionable suggestions for making the text easier to understand

TEXT TO ANALYSE:
\"\"\"
{text}
\"\"\"

Return ONLY a single valid JSON object — no markdown fences, no extra keys, no commentary.
The JSON must exactly match this schema:

{{
  "level": "<Easy|Medium|Advanced>",
  "confidence": "<integer between 0 and 100>",
  "reason": "<string>",
  "suggestions": ["<string>", "<string>", ...]
}}
"""

READING_LEVEL_PROMPT = PromptTemplate(
    input_variables=["text"],
    template=READING_LEVEL_TEMPLATE,
)


# ---------------------------------------------------------------------------
# Comparison prompt (used for side-by-side analysis)
# ---------------------------------------------------------------------------
COMPARISON_TEMPLATE = """
You are an expert readability analyst.

Compare the reading difficulty of the two texts below and classify each independently as:
  Easy | Medium | Advanced

TEXT A:
\"\"\"
{text_a}
\"\"\"

TEXT B:
\"\"\"
{text_b}
\"\"\"

Return ONLY a single valid JSON object — no markdown, no extra keys.
Schema:

{{
  "text_a": {{
    "level": "<Easy|Medium|Advanced>",
    "confidence": "<integer 0-100>",
    "reason": "<string>",
    "suggestions": ["<string>", ...]
  }},
  "text_b": {{
    "level": "<Easy|Medium|Advanced>",
    "confidence": "<integer 0-100>",
    "reason": "<string>",
    "suggestions": ["<string>", ...]
  }},
  "comparison_summary": "<string — 2-3 sentences comparing the two texts>"
}}
"""

COMPARISON_PROMPT = PromptTemplate(
    input_variables=["text_a", "text_b"],
    template=COMPARISON_TEMPLATE,
)
