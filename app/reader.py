"""
app/reader.py
─────────────────────────────────────────────────
Reads a PDF or DOCX file and returns structured text with sections.
Identifies academic sections by heading keywords.
"""

import re
import io
from typing import Dict

# Section heading patterns (covers most academic structures)
SECTION_KEYWORDS = {
    "abstract":          r"\b(abstract)\b",
    "introduction":      r"\b(introduction|background)\b",
    "literature_review": r"\b(literature review|related work|prior work|theoretical framework|review of literature)\b",
    "methodology":       r"\b(method(ology|s)?|material(s and methods)?|participants?|study design|experimental design|data collection)\b",
    "results":           r"\b(results?|findings?|observations?)\b",
    "discussion":        r"\b(discussion|interpretation)\b",
    "conclusion":        r"\b(conclusion|concluding remarks?|summary and conclusion)\b",
    "references":        r"\b(references?|bibliography|works cited)\b",
}


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract full text from a PDF byte stream."""
    import pymupdf
    doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    pages = []
    for page in doc:
        pages.append(page.get_text("text"))
    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract full text from a DOCX byte stream."""
    import docx
    doc = docx.Document(io.BytesIO(file_bytes))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def extract_text(file_bytes: bytes, filename: str) -> str:
    """Route file to the correct extractor based on extension."""
    fname = filename.lower()
    if fname.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif fname.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif fname.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {filename}")


def split_into_sections(text: str) -> Dict[str, str]:
    """
    Splits academic article text into named sections.

    Strategy:
    - Split into lines
    - Detect heading lines (short lines matching section keywords)
    - Group following text under each heading
    - Falls back to treating the full article as a single "body" section
    """
    lines = text.split("\n")
    sections: Dict[str, list] = {}
    current_section = "body"
    sections[current_section] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # A heading line is typically short (< 80 chars) and matches a keyword
        if len(stripped) < 80:
            matched = None
            for section_key, pattern in SECTION_KEYWORDS.items():
                if re.search(pattern, stripped, re.IGNORECASE):
                    matched = section_key
                    break
            if matched:
                current_section = matched
                if current_section not in sections:
                    sections[current_section] = []
                continue  # Don't include the heading itself in the body text

        sections[current_section].append(stripped)

    # Convert lists to joined strings, drop empty sections and references
    result = {}
    for key, lines_list in sections.items():
        content = "\n".join(lines_list).strip()
        if content and key != "references":
            result[key] = content

    # If only body section found (no headings matched), split body into named chunks
    if list(result.keys()) == ["body"] and result.get("body"):
        body = result["body"]
        chars = len(body)
        chunk = max(chars // 4, 1)
        result = {
            "abstract":     body[:chunk],
            "introduction": body[chunk:chunk*2],
            "methodology":  body[chunk*2:chunk*3],
            "discussion":   body[chunk*3:],
        }

    return result
