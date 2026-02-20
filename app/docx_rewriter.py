"""
app/docx_rewriter.py
─────────────────────────────────────────────────
Structure-preserving DOCX rewriter.

Rules:
  - Headings           → kept EXACTLY (text and formatting)
  - Tables             → kept EXACTLY (all cells, structure)
  - References section → kept EXACTLY (nothing changed)
  - In-text citations  → preserved inside rewritten paragraphs
                         e.g. [1], (Smith, 2020), (WHO, 2019)
  - Normal paragraphs  → rewritten by LLM in human corpus style
  - Output             → new .docx file, identical structure
"""

import re
import copy
import io
from pathlib import Path
from typing import List, Tuple

import docx
from docx import Document
from docx.oxml.ns import qn

from .llm import generate_completion, LLMConfig

# ─── Patterns ─────────────────────────────────────────────────
# Matches in-text citations we must preserve:
#   (Smith, 2020)  (WHO, 2019; CDC, 2021)  [1]  [1,2,3]  [12–14]
CITATION_PATTERN = re.compile(
    r'(\([^)]*\d{4}[^)]*\)|\[\d+[\d,;\s–-]*\])'
)

# Headings that signal we are in the references section — skip everything below
REFERENCE_HEADING = re.compile(
    r'^\s*(references?|bibliography|works cited|literature cited)\s*$',
    re.IGNORECASE
)


def _is_heading(para) -> bool:
    """Return True if this paragraph is a heading style."""
    return para.style.name.startswith("Heading")


def _is_empty(para) -> bool:
    return not para.text.strip()


def _extract_citations(text: str) -> Tuple[str, list]:
    """
    Replace citations with placeholders so the LLM doesn't touch them.
    Returns (modified_text, [(placeholder, original_citation), ...])
    """
    replacements = []
    counter = [0]

    def replace(m):
        token = f"__CIT{counter[0]}__"
        replacements.append((token, m.group(0)))
        counter[0] += 1
        return token

    cleaned = CITATION_PATTERN.sub(replace, text)
    return cleaned, replacements


def _restore_citations(text: str, replacements: list) -> str:
    """Put real citations back in place of placeholders."""
    for token, original in replacements:
        text = text.replace(token, original)
    return text


def _build_rewrite_prompt(para_text: str, style_profile: dict, doc_type: str) -> str:
    """
    Build a tight, paragraph-level prompt for human-style rewriting.
    Much smaller than section prompts — fast and focused.
    """
    tone = style_profile.get("tone", "formal academic")
    formality = style_profile.get("formality_level", 8)
    hedging = ", ".join(style_profile.get("hedging_phrases", [])[:4]) or "may, suggest, indicate"
    passive_pct = style_profile.get("passive_voice_percent", 40)
    transitions = ", ".join(style_profile.get("transition_words", [])[:5]) or "however, furthermore"
    avoid = ", ".join(style_profile.get("avoided_phrases", [])[:5]) or "delve, leverage, crucial"

    return f"""You are a professional academic editor. Rewrite the following paragraph in natural human academic writing.

STYLE RULES (from corpus analysis):
- Tone: {tone}
- Formality: {formality}/10
- Passive voice: approximately {passive_pct}% of sentences
- Preferred transitions: {transitions}
- Hedging language: {hedging}
- NEVER use these AI phrases: {avoid}, "it is worth noting", "it is important to note", "navigate", "landscape", "groundbreaking", "leverage", "utilize"
- Vary sentence length naturally — mix short and long sentences
- Do NOT start with "This study", "This paper", "This research"
- If a placeholder like __CIT0__ appears in the text, keep it EXACTLY as-is

PARAGRAPH TO REWRITE:
\"\"\"{para_text}\"\"\"

Output ONLY the rewritten paragraph. No labels, no explanation."""


def rewrite_docx(
    file_bytes: bytes,
    style_profile: dict,
    doc_type: str = "Research Paper",
    progress_callback=None,
) -> bytes:
    """
    Rewrite a DOCX file paragraph by paragraph, preserving structure.

    Args:
        file_bytes:        Raw bytes of the input .docx
        style_profile:     Learned style profile dict
        doc_type:          Document type string
        progress_callback: Optional callable(current, total, text)

    Returns:
        Raw bytes of the rewritten .docx file
    """
    doc = Document(io.BytesIO(file_bytes))
    cfg = LLMConfig()

    in_references = False
    paragraphs_to_rewrite = []

    # ── Pass 1: identify which paragraphs need rewriting ──────
    for i, para in enumerate(doc.paragraphs):
        text = para.text.strip()

        # Once we hit references, stop rewriting anything
        if REFERENCE_HEADING.match(text):
            in_references = True

        if in_references or _is_heading(para) or _is_empty(para):
            continue

        # Skip very short lines (likely figure captions or isolated labels)
        if len(text.split()) < 8:
            continue

        paragraphs_to_rewrite.append(i)

    total = len(paragraphs_to_rewrite)

    # ── Pass 2: rewrite each paragraph in-place ───────────────
    for step, para_idx in enumerate(paragraphs_to_rewrite):
        para = doc.paragraphs[para_idx]
        original_text = para.text.strip()

        if progress_callback:
            progress_callback(step + 1, total, original_text[:60])

        # Protect citations
        text_with_placeholders, citation_map = _extract_citations(original_text)

        # Call LLM
        prompt = _build_rewrite_prompt(text_with_placeholders, style_profile, doc_type)
        rewritten = generate_completion(prompt, cfg).strip()

        # If LLM failed or returned empty, keep original
        if not rewritten or len(rewritten) < 10:
            continue

        # Restore citations
        rewritten = _restore_citations(rewritten, citation_map)

        # Remove wrapping quotes if the LLM added them
        if rewritten.startswith('"') and rewritten.endswith('"'):
            rewritten = rewritten[1:-1]

        # ── Replace paragraph text while preserving style/formatting ──
        # Clear all runs then write rewritten text in first run's format
        if para.runs:
            # Copy formatting from first run
            first_run = para.runs[0]
            font_name = first_run.font.name
            font_size = first_run.font.size
            bold      = first_run.bold
            italic    = first_run.italic

            # Clear all runs
            for run in para.runs:
                run.text = ""

            # Write new text into first run
            para.runs[0].text = rewritten
            if font_name:
                para.runs[0].font.name = font_name
            if font_size:
                para.runs[0].font.size = font_size
            para.runs[0].bold   = bold
            para.runs[0].italic = italic
        else:
            # No runs — add one
            para.add_run(rewritten)

    # ── Serialize back to bytes ───────────────────────────────
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
