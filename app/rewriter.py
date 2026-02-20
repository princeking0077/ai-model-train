"""
app/rewriter.py
─────────────────────────────────────────────────
Full rewriting pipeline:
  1. Read file (PDF/DOCX/TXT)
  2. Split into sections
  3. Rewrite each section via LLM using loaded style profile
  4. Humanize pass
  5. Quality check (auto-retry if failed)
  6. Reassemble and return final document text
"""

import json
import sqlite3
from pathlib import Path
from typing import Dict

from .llm import generate_completion
from .reader import extract_text, split_into_sections
from .prompts import (
    build_section_prompt,
    build_humanization_prompt,
    build_quality_check_prompt,
    build_retry_prompt,
    FULL_DOCUMENT_PROMPT,
    MASTER_SYSTEM_PROMPT,
    format_style_profile,
)
from .analyzer import DB_PATH

MAX_RETRIES = 2


def load_style_profile(profile_name: str = "default") -> dict:
    """Load a named style profile from the SQLite database."""
    if not Path(DB_PATH).exists():
        return None
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT profile_json FROM learned_styles WHERE name=?", (profile_name,))
    row = c.fetchone()
    conn.close()
    if row and row[0]:
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return None
    return None


def list_profiles() -> list:
    """Return all saved profile names."""
    if not Path(DB_PATH).exists():
        return []
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        c.execute("SELECT name FROM learned_styles ORDER BY updated_at DESC")
        rows = [r[0] for r in c.fetchall()]
    except Exception:
        rows = []
    conn.close()
    return rows


def retry_rewrite(section_text: str, section_name: str,
                  style_profile: dict, doc_type: str,
                  priority_fixes: list, prev_attempt: str) -> str:
    """Retry rewriting a section after a quality check failure."""
    prompt = build_retry_prompt(
        section_name=section_name,
        original_text=section_text,
        failed_rewrite=prev_attempt,
        style_profile=style_profile,
        doc_type=doc_type,
        priority_fixes=priority_fixes,
    )
    return generate_completion(prompt)


def reassemble_document(sections: Dict[str, str]) -> str:
    """Join all sections back into a single document string."""
    order = [
        "abstract", "introduction", "literature_review",
        "methodology", "results", "discussion", "conclusion", "body"
    ]
    pieces = []
    # Add in preferred order first
    for key in order:
        if key in sections and sections[key].strip():
            heading = key.replace("_", " ").title()
            pieces.append(f"## {heading}\n\n{sections[key].strip()}")
    # Then any remaining sections
    for key, text in sections.items():
        if key not in order and text.strip():
            heading = key.replace("_", " ").title()
            pieces.append(f"## {heading}\n\n{text.strip()}")
    return "\n\n---\n\n".join(pieces)


def rewrite_article(
    file_bytes: bytes,
    filename: str,
    doc_type: str,
    profile_name: str = "default",
    progress_callback=None,
) -> str:
    """
    Full rewriting pipeline.
    
    Args:
        file_bytes:         Raw bytes of the uploaded file.
        filename:           Original filename (used to detect extension).
        doc_type:           Document type key from DOCUMENT_TYPE_CONFIGS.
        profile_name:       Name of the style profile to use.
        progress_callback:  Optional callable(section_name, step) for UI progress.
    
    Returns:
        The fully rewritten document as a Markdown string.
    """
    # ── 1. Load Style Profile ──────────────────────────
    profile = load_style_profile(profile_name)
    if profile is None:
        raise ValueError(
            f"Style profile '{profile_name}' not found. "
            "Please build a profile first in 'Style Analysis'."
        )

    # ── 2. Extract and split text ──────────────────────
    full_text = extract_text(file_bytes, filename)
    if not full_text.strip():
        raise ValueError("Could not extract any text from the uploaded file.")

    # For long documents use full-document LLM mode (faster, one shot)
    word_count = len(full_text.split())
    sections = split_into_sections(full_text)

    rewritten_sections: Dict[str, str] = {}

    for idx, (section_name, section_text) in enumerate(sections.items()):
        if not section_text.strip():
            continue

        if progress_callback:
            progress_callback(section_name, "rewriting")

        # ── 3. Rewrite ─────────────────────────────────
        prompt = build_section_prompt(section_name, section_text, profile, doc_type)
        rewritten = generate_completion(prompt)

        # Fallback: if LLM is offline just keep original
        if not rewritten or rewritten == "{}":
            rewritten = section_text

        # ── 4. Humanise ────────────────────────────────
        if progress_callback:
            progress_callback(section_name, "humanizing")
        human_prompt = build_humanization_prompt(rewritten, profile)
        humanized = generate_completion(human_prompt) or rewritten

        # ── 5. Quality Check ───────────────────────────
        if progress_callback:
            progress_callback(section_name, "quality check")
        qc_prompt = build_quality_check_prompt(section_text, humanized, profile)
        qc_raw = generate_completion(qc_prompt)

        final_text = humanized
        try:
            qc = json.loads(qc_raw)
            if not qc.get("pass", True):
                for _ in range(MAX_RETRIES):
                    if progress_callback:
                        progress_callback(section_name, "retrying")
                    final_text = retry_rewrite(
                        section_text, section_name, profile, doc_type,
                        qc.get("priority_fixes", []), final_text
                    )
                    # Quick re-check
                    retry_qc_raw = generate_completion(
                        build_quality_check_prompt(section_text, final_text, profile)
                    )
                    try:
                        if json.loads(retry_qc_raw).get("pass", True):
                            break
                    except Exception:
                        break
        except (json.JSONDecodeError, TypeError):
            pass  # LLM offline or returned garbage — keep humanized

        rewritten_sections[section_name] = final_text

    # ── 6. Reassemble ─────────────────────────────────
    return reassemble_document(rewritten_sections)
