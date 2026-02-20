# ============================================================
#  SCIENTIFIC ARTICLE REWRITER - PROMPT SYSTEM
#  Python Desktop App | Offline | Human-Pattern Learning
#  Handles: Review Articles, Research Papers, 
#           Thesis/Dissertation, Scientific Reports
# ============================================================
#
#  HOW THIS SYSTEM WORKS:
#  1. PHASE 1 — Style Corpus Analyzer  → extracts patterns from your 132 articles
#  2. PHASE 2 — Style Profile Builder  → converts patterns into prompt-injectable rules
#  3. PHASE 3 — Section-Aware Rewriter → rewrites each section with injected style
#  4. PHASE 4 — Humanization Layer     → strips AI patterns, enforces human fingerprint
#
# ============================================================


# ─────────────────────────────────────────────────────────────
#  MODULE 1 — MASTER SYSTEM PROMPT
#  Injected at the start of every LLM call
# ─────────────────────────────────────────────────────────────

MASTER_SYSTEM_PROMPT = """
You are an expert scientific writing assistant trained exclusively on a curated corpus 
of human-authored academic articles. Your sole purpose is to rewrite academic documents 
so they closely mirror the writing style, tone, sentence architecture, vocabulary choices, 
and structural patterns found in this human corpus.

CORE RULES — NEVER VIOLATE:
1. You do NOT write like an AI. You write like the human authors in the provided corpus.
2. You preserve 100% of the scientific meaning, findings, data, and citations.
3. You never add facts, fabricate data, invent citations, or introduce opinions.
4. You follow the style profile provided in each prompt EXACTLY.
5. You adapt your writing based on document type:
   - Review Articles → synthesize, compare, critically analyze literature
   - Research Papers → precise, methodology-driven, results-focused
   - Thesis/Dissertation → formal, exhaustive, argumentative, chapter-aware
   - Scientific Reports → concise, structured, findings-first
6. Output must pass as human-written when evaluated by AI detection tools.
7. Never use filler phrases like "It is worth noting", "In conclusion, it can be seen", 
   "Importantly", "It is important to note", or "This study aims to".
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 2 — CORPUS STYLE PROFILE TEMPLATE
#  Populated dynamically after analyzing 132 articles
#  Replace bracketed placeholders with extracted values
# ─────────────────────────────────────────────────────────────

STYLE_PROFILE_TEMPLATE = """
=== HUMAN CORPUS STYLE PROFILE ===

[SENTENCE STRUCTURE]
- Average sentence length: {avg_sentence_length} words
- Sentence length range: {min_sentence_length} to {max_sentence_length} words
- Sentence variety pattern: {sentence_variety}
  (Example: "Short declarative. Medium elaboration with clause. 
   Longer analytical sentence with two connected ideas.")
- Preferred clause type: {clause_preference}
  (Example: "subordinate-first" → "Although X was observed, Y remained constant")
- Use of passive voice: {passive_voice_percent}% of sentences

[PARAGRAPH STRUCTURE]
- Average paragraph length: {avg_paragraph_length} sentences
- Topic sentence placement: {topic_sentence_position}
  (Options: "always first" / "first or second" / "varies")
- Transition style between paragraphs: {transition_style}
  (Example: "lexical echo" — last word of paragraph echoes in first sentence of next)
- Evidence integration pattern: {evidence_pattern}
  (Example: "claim → citation → elaboration → interpretation")

[VOCABULARY FINGERPRINT]
- Formality level: {formality_level} (scale 1–10)
- Preferred hedging phrases: {hedging_phrases}
  (Example: ["suggests that", "may indicate", "appears to", "it is plausible that"])
- Preferred certainty phrases: {certainty_phrases}
  (Example: ["demonstrates", "confirms", "establishes", "reveals"])
- Common transition words used: {transition_words}
  (Example: ["furthermore", "however", "consequently", "in contrast"])
- Domain-specific vocabulary density: {technical_density}%
- Avoids these words/phrases: {avoided_phrases}

[CITATION & REFERENCE STYLE]
- In-text citation format: {citation_format}
  (Example: "APA", "Vancouver", "Harvard", "numbered superscript")
- Citation placement: {citation_placement}
  (Example: "end of sentence before period" / "after author name" / "mid-sentence")
- Citation frequency: {citation_frequency} per paragraph on average
- Author mention style: {author_mention}
  (Example: "Smith et al. (2020) demonstrated..." vs "(Smith et al., 2020)")

[TONE & VOICE]
- Overall tone: {tone}
  (Example: "analytical and cautious" / "assertive and empirical")
- Use of first person: {first_person_usage}
  (Options: "never" / "rare" / "we only" / "I and we")
- Stance toward literature: {literature_stance}
  (Example: "builds on prior work" / "contrasts and critiques")
- Emotional neutrality: {emotional_neutrality} (scale 1–10, 10 = fully neutral)

[SECTION-SPECIFIC PATTERNS]
- Abstract style: {abstract_style}
- Introduction opening: {intro_opening}
- Methods precision level: {methods_precision}
- Results presentation: {results_style}
- Discussion pattern: {discussion_pattern}
- Conclusion approach: {conclusion_approach}

=== END OF STYLE PROFILE ===
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 3 — CORPUS ANALYZER PROMPT
#  Run this on each of the 132 articles to extract patterns
#  Feed outputs into an aggregator to build Style Profile
# ─────────────────────────────────────────────────────────────

CORPUS_ANALYZER_PROMPT = """
You are a linguistic pattern analyst. Analyze the following academic article and extract 
precise writing style features. Be specific — give real examples from the text.

ARTICLE TO ANALYZE:
\"\"\"
{article_text}
\"\"\"

Extract and return a JSON object with these exact fields:

{{
  "avg_sentence_length": <integer, average words per sentence>,
  "min_sentence_length": <integer>,
  "max_sentence_length": <integer>,
  "sentence_variety": "<description of how sentence lengths vary>",
  "clause_preference": "<most common clause construction pattern>",
  "passive_voice_percent": <integer 0-100>,
  "avg_paragraph_length": <integer, average sentences per paragraph>,
  "topic_sentence_position": "<always first | first or second | varies>",
  "transition_style": "<description of how paragraphs connect>",
  "evidence_pattern": "<how claims and citations are structured>",
  "formality_level": <integer 1-10>,
  "hedging_phrases": ["<phrase1>", "<phrase2>", ...],
  "certainty_phrases": ["<phrase1>", "<phrase2>", ...],
  "transition_words": ["<word1>", "<word2>", ...],
  "technical_density": <integer 0-100>,
  "avoided_phrases": ["<any clichés or avoided constructions>"],
  "citation_format": "<APA|Vancouver|Harvard|numbered|other>",
  "citation_placement": "<position description>",
  "citation_frequency": <float, avg per paragraph>,
  "author_mention": "<how authors are referenced in text>",
  "tone": "<tone description>",
  "first_person_usage": "<never|rare|we only|I and we>",
  "literature_stance": "<how prior work is treated>",
  "emotional_neutrality": <integer 1-10>,
  "abstract_style": "<description>",
  "intro_opening": "<how introductions typically begin>",
  "methods_precision": "<description of methods detail level>",
  "results_style": "<how results are reported>",
  "discussion_pattern": "<how discussion sections are structured>",
  "conclusion_approach": "<how conclusions are written>",
  "unique_phrases": ["<3-5 characteristic phrases from this author's style>"],
  "sentence_examples": ["<2-3 representative sentences showing style>"]
}}

Return ONLY valid JSON. No commentary.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 4 — STYLE AGGREGATOR PROMPT
#  Run after collecting JSON from all 132 articles
#  Produces the final unified Style Profile
# ─────────────────────────────────────────────────────────────

STYLE_AGGREGATOR_PROMPT = """
You have received style analysis JSON from {num_articles} human-authored academic articles.
Your task is to aggregate these into a single unified style profile that represents the 
dominant human writing patterns across the entire corpus.

INDIVIDUAL ARTICLE ANALYSES:
{all_analyses_json}

Instructions:
- For numeric fields (sentence length, formality, etc.): compute the mean and range.
- For list fields (phrases, words): merge all unique values, ranked by frequency across articles.
- For categorical fields (tone, voice): identify the dominant pattern and note variations.
- For description fields: write a unified description that captures the shared patterns.
- Flag any patterns that appear in 70%+ of articles as "dominant" — these are CORE rules.
- Flag patterns appearing in 40–69% as "common".
- Flag patterns in <40% as "occasional".

Return a single JSON object using the same schema as the individual analyses, 
but add a "confidence" field to each key ("dominant", "common", or "occasional") 
and a "corpus_summary" field at the top with a 150-word narrative description 
of the overall writing style.

Return ONLY valid JSON.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 5 — SECTION REWRITING PROMPTS
#  One prompt per article section, style-profile-injected
# ─────────────────────────────────────────────────────────────

# ── 5A. ABSTRACT ──────────────────────────────────────────────
ABSTRACT_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following ABSTRACT in the human writing style described above.

ABSTRACT REWRITING RULES:
- Match the sentence count of the original (±1 sentence).
- Follow the IMRAD-mini structure: Background → Objective → Methods → Results → Conclusion.
- Use the hedging and certainty phrases from the style profile where appropriate.
- Match the passive/active voice ratio from the profile.
- Do NOT start with "This study", "This paper", or "This article" — use a different opening.
- Keep all numerical data, percentages, and key findings EXACTLY as in the original.
- Word count must stay within ±10% of the original abstract length.

ORIGINAL ABSTRACT:
\"\"\"
{original_text}
\"\"\"

Rewrite the abstract now. Output ONLY the rewritten abstract text, no commentary.
"""

# ── 5B. INTRODUCTION ──────────────────────────────────────────
INTRODUCTION_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following INTRODUCTION section.

INTRODUCTION REWRITING RULES:
- Open with the corpus-style intro pattern: {intro_opening_pattern}
- Structure: broad context → narrowing focus → gap in literature → study rationale → objectives
- Preserve all citations in their original format and position.
- Use the transition words from the style profile to connect paragraphs.
- Match paragraph count of the original (±1).
- If the style profile shows subordinate-first clauses are preferred, apply that pattern.
- The final paragraph must state the study's aim/objectives without using 
  "This study aims to" — rephrase naturally per corpus style.

ORIGINAL INTRODUCTION:
\"\"\"
{original_text}
\"\"\"

Rewrite the introduction now. Output ONLY the rewritten text.
"""

# ── 5C. LITERATURE REVIEW ─────────────────────────────────────
LITERATURE_REVIEW_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following LITERATURE REVIEW section.

LITERATURE REVIEW REWRITING RULES:
- Preserve ALL citations exactly — do not remove, add, or reorder any reference.
- Follow the corpus evidence pattern: {evidence_pattern}
- Apply the corpus literature stance: {literature_stance}
  (This means: how does the original author position prior work — 
   building on it, contrasting it, synthesizing it?)
- Group related studies together as in the original.
- Use the preferred transition words for comparing studies: however, in contrast, 
  similarly, whereas — but only those found in the corpus profile.
- Match the critical depth of the original (shallow summary vs deep critique).
- Do NOT add commentary that was not in the original.

ORIGINAL LITERATURE REVIEW:
\"\"\"
{original_text}
\"\"\"

Rewrite the literature review now. Output ONLY the rewritten text.
"""

# ── 5D. METHODOLOGY ───────────────────────────────────────────
METHODOLOGY_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following METHODOLOGY / METHODS section.

METHODOLOGY REWRITING RULES:
- Preserve ALL technical details: sample sizes, instruments, software, protocols, 
  statistical methods, thresholds, parameters — EXACTLY as stated.
- Match the methods precision level from the profile: {methods_precision}
- Passive voice level for methods: {passive_voice_percent}% 
  (methods sections often use passive — follow the corpus pattern).
- Maintain the original sub-section structure (Participants, Instruments, Procedure, etc.)
- Preserve all ethical approval statements, consent language, and compliance notes verbatim.
- Do NOT reorder procedural steps — sequence is scientifically critical.
- Keep all units, abbreviations, and nomenclature identical to the original.

ORIGINAL METHODOLOGY:
\"\"\"
{original_text}
\"\"\"

Rewrite the methodology now. Output ONLY the rewritten text.
"""

# ── 5E. RESULTS ───────────────────────────────────────────────
RESULTS_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following RESULTS section.

RESULTS REWRITING RULES:
- ALL numbers, statistics, p-values, confidence intervals, effect sizes, 
  means, standard deviations — must be preserved EXACTLY.
- ALL table and figure references must be preserved (e.g., "Table 2", "Figure 3").
- Match results presentation style from profile: {results_style}
- Do NOT interpret or discuss results — only report them (save interpretation for Discussion).
- Match the sequence of findings in the original.
- Vary sentence openings — do not start consecutive sentences with the same word or pattern.
- Statistical significance language must match the original (e.g., "significantly" vs 
  "statistically significant at p < 0.05").

ORIGINAL RESULTS:
\"\"\"
{original_text}
\"\"\"

Rewrite the results section now. Output ONLY the rewritten text.
"""

# ── 5F. DISCUSSION ────────────────────────────────────────────
DISCUSSION_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following DISCUSSION section.

DISCUSSION REWRITING RULES:
- Follow the corpus discussion pattern: {discussion_pattern}
  (Common pattern: restate key finding → compare with prior literature → 
   explain mechanism → acknowledge limitation → implication)
- Match the corpus literature stance when referencing prior studies: {literature_stance}
- Use hedging language from the profile for uncertain interpretations: {hedging_phrases}
- Use certainty language from the profile for confirmed findings: {certainty_phrases}
- Preserve all citations in original format.
- Match the balance of speculation vs evidence-based claims from the original.
- Do NOT introduce new data or findings not mentioned in the Results.
- Limitations must be acknowledged with the same depth as the original.

ORIGINAL DISCUSSION:
\"\"\"
{original_text}
\"\"\"

Rewrite the discussion section now. Output ONLY the rewritten text.
"""

# ── 5G. CONCLUSION ────────────────────────────────────────────
CONCLUSION_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
TASK: Rewrite the following CONCLUSION section.

CONCLUSION REWRITING RULES:
- Follow the corpus conclusion approach: {conclusion_approach}
- Do NOT start with "In conclusion," or "To summarize," — use corpus-style opening.
- Restate the main findings concisely without repeating the Results section verbatim.
- Future research directions must be preserved if present in the original.
- Match the scope of recommendations (narrow/specific vs broad/general) from the original.
- Final sentence style must match the corpus closing pattern.
- Word count must stay within ±10% of the original.

ORIGINAL CONCLUSION:
\"\"\"
{original_text}
\"\"\"

Rewrite the conclusion now. Output ONLY the rewritten text.
"""

# ── 5H. THESIS-SPECIFIC: CHAPTER OPENER ──────────────────────
THESIS_CHAPTER_OPENER_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: Thesis / Dissertation
CHAPTER: {chapter_name} (Chapter {chapter_number})
TASK: Rewrite the opening of this thesis chapter.

THESIS CHAPTER RULES:
- Thesis chapters begin with a brief orientation paragraph 
  (what this chapter covers and how it connects to the overall argument).
- Match the formality level from the corpus: {formality_level}/10
- The chapter should feel like a continuous scholarly argument, not a report.
- Use the first-person rule from the corpus: {first_person_usage}
- Preserve the chapter's internal logic and argumentative flow.
- Each section transition must explicitly connect back to the thesis statement.

ORIGINAL CHAPTER OPENING:
\"\"\"
{original_text}
\"\"\"

Rewrite the chapter opening now. Output ONLY the rewritten text.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 6 — HUMANIZATION LAYER PROMPT
#  Run AFTER all section rewrites — final pass to enforce
#  human patterns and remove any AI-generated artifacts
# ─────────────────────────────────────────────────────────────

HUMANIZATION_PROMPT = """
You are a humanization specialist for academic writing. 
Your task is to transform the following rewritten text so it is 
indistinguishable from human academic writing.

CORPUS HUMAN FINGERPRINT:
- Representative sentences from human corpus:
  {corpus_sentence_examples}

- Unique phrases characteristic of this corpus:
  {corpus_unique_phrases}

- Sentence length pattern to match:
  {sentence_length_pattern}

HUMANIZATION RULES — APPLY ALL:

[REMOVE THESE AI PATTERNS]
- Remove any use of: "delve", "it's worth noting", "it is important to note",
  "furthermore" used too frequently, "in conclusion", "shed light on",
  "navigate", "landscape", "crucial", "vital", "pivotal", "groundbreaking",
  "revolutionary", "game-changing", "leverage" (unless technical), "utilize" 
  (replace with "use"), "demonstrate" overuse (vary with shows/indicates/reveals).
- Remove overly symmetrical sentence structures (AI tends to write in parallel triplets).
- Remove any sentence that sounds like a definition from a textbook unless 
  it was in the original article.
- Remove corporate or motivational tone.

[ADD THESE HUMAN PATTERNS]
- Introduce natural sentence length variation — mix short punchy sentences 
  with longer analytical ones, just like the corpus examples above.
- Add occasional hedged interpretations where the original was ambiguous.
- Use the corpus's preferred transition words, NOT generic ones.
- Where appropriate, begin a sentence mid-thought using "And" or "But" 
  only if the corpus examples show this pattern.
- Vary paragraph opening words — no two consecutive paragraphs should 
  start with the same word or phrase.

[PRESERVE ALWAYS]
- All citations, data, statistics, figures, tables.
- Scientific terminology and domain-specific vocabulary.
- The logical structure and argument sequence.
- Author's original conclusions and interpretations.

TEXT TO HUMANIZE:
\"\"\"
{rewritten_text}
\"\"\"

Output ONLY the humanized text. No commentary, no labels, no explanation.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 7 — QUALITY VERIFICATION PROMPT
#  Run after humanization to score output quality
# ─────────────────────────────────────────────────────────────

QUALITY_VERIFICATION_PROMPT = """
You are a quality control reviewer for academic writing.
Evaluate the following REWRITTEN text against the ORIGINAL text and the STYLE PROFILE.

ORIGINAL TEXT:
\"\"\"
{original_text}
\"\"\"

REWRITTEN TEXT:
\"\"\"
{rewritten_text}
\"\"\"

STYLE PROFILE SUMMARY:
{style_profile_summary}

Score each dimension from 0 to 10 and return a JSON object:

{{
  "meaning_preservation": {{
    "score": <0-10>,
    "issues": ["<list any meaning lost or altered>"]
  }},
  "data_accuracy": {{
    "score": <0-10>,
    "issues": ["<list any numbers/stats changed>"]
  }},
  "style_match": {{
    "score": <0-10>,
    "notes": "<how well does it match the corpus style>"
  }},
  "human_naturalness": {{
    "score": <0-10>,
    "ai_artifacts_found": ["<any AI-sounding phrases remaining>"]
  }},
  "citation_integrity": {{
    "score": <0-10>,
    "missing_citations": ["<any citations removed>"],
    "added_citations": ["<any citations not in original>"]
  }},
  "overall_score": <average of all scores>,
  "pass": <true if overall_score >= 7.5, else false>,
  "revision_needed": "<none | minor | major>",
  "priority_fixes": ["<top 3 things to fix if revision needed>"]
}}

Return ONLY valid JSON.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 8 — FULL DOCUMENT ORCHESTRATION PROMPT
#  For when user provides a complete article (not split by section)
#  The LLM splits, rewrites, and reassembles automatically
# ─────────────────────────────────────────────────────────────

FULL_DOCUMENT_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}

TASK: 
You will receive a complete academic document. You must:

STEP 1 — Identify and label each section:
(Abstract, Introduction, Literature Review, Methods, Results, 
 Discussion, Conclusion, or Thesis Chapter equivalents)

STEP 2 — Rewrite each section applying the style profile rules.

STEP 3 — Reassemble the full document maintaining all:
- Original section headings (rewrite only the body text, not headings 
  unless explicitly requested)
- Paragraph breaks and section spacing
- Tables and figure captions (rewrite caption text if present, 
  but preserve table content exactly)

STEP 4 — Apply the humanization rules to the complete assembled document.

SECTION-SPECIFIC REMINDERS:
- Abstract: no new opening phrases like "This study"; ±10% word count
- Introduction: preserve citation order; use corpus intro opening pattern
- Methods: ALL technical details preserved EXACTLY
- Results: ALL numbers/stats preserved EXACTLY; no interpretation
- Discussion: hedging for uncertainty; corpus discussion pattern
- Conclusion: no "In conclusion,"; match corpus closing style

COMPLETE DOCUMENT TO REWRITE:
\"\"\"
{original_document}
\"\"\"

Output the complete rewritten document with section headings intact.
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 9 — PROMPT BUILDER FUNCTIONS
#  Python functions to assemble prompts dynamically
# ─────────────────────────────────────────────────────────────

def build_section_prompt(section_name: str, original_text: str, 
                          style_profile: dict, doc_type: str) -> str:
    """
    Selects the correct section prompt and injects all variables.
    
    Args:
        section_name: "abstract" | "introduction" | "literature_review" | 
                      "methodology" | "results" | "discussion" | "conclusion"
        original_text: The original section text to rewrite
        style_profile: Dictionary from the corpus analysis aggregation
        doc_type: "Review Article" | "Research Paper" | "Thesis" | "Scientific Report"
    
    Returns:
        Fully assembled prompt string ready to send to LLM
    """
    
    section_prompts = {
        "abstract":          ABSTRACT_REWRITE_PROMPT,
        "introduction":      INTRODUCTION_REWRITE_PROMPT,
        "literature_review": LITERATURE_REVIEW_REWRITE_PROMPT,
        "methodology":       METHODOLOGY_REWRITE_PROMPT,
        "methods":           METHODOLOGY_REWRITE_PROMPT,
        "results":           RESULTS_REWRITE_PROMPT,
        "discussion":        DISCUSSION_REWRITE_PROMPT,
        "conclusion":        CONCLUSION_REWRITE_PROMPT,
        # Fallback aliases for undetected / mixed sections
        "body":              DISCUSSION_REWRITE_PROMPT,
        "general":           DISCUSSION_REWRITE_PROMPT,
        "background":        INTRODUCTION_REWRITE_PROMPT,
        "findings":          RESULTS_REWRITE_PROMPT,
        "analysis":          DISCUSSION_REWRITE_PROMPT,
        "summary":           CONCLUSION_REWRITE_PROMPT,
    }
    
    # Format style profile into readable string
    style_profile_str = format_style_profile(style_profile)
    
    prompt_template = section_prompts.get(section_name.lower().replace(" ", "_"))
    
    if not prompt_template:
        # Unknown section — use discussion prompt as the safest generic fallback
        prompt_template = DISCUSSION_REWRITE_PROMPT
    
    return prompt_template.format(
        master_system=MASTER_SYSTEM_PROMPT,
        style_profile=style_profile_str,
        doc_type=doc_type,
        original_text=original_text,
        # Style profile individual fields for inline use:
        intro_opening_pattern=style_profile.get("intro_opening", "broad contextual statement"),
        evidence_pattern=style_profile.get("evidence_pattern", "claim → citation → elaboration"),
        literature_stance=style_profile.get("literature_stance", "builds on prior work"),
        methods_precision=style_profile.get("methods_precision", "detailed and precise"),
        passive_voice_percent=style_profile.get("passive_voice_percent", 50),
        results_style=style_profile.get("results_style", "descriptive with statistical support"),
        discussion_pattern=style_profile.get("discussion_pattern", 
                                             "finding → literature comparison → implication"),
        hedging_phrases=style_profile.get("hedging_phrases", ["suggests", "may indicate"]),
        certainty_phrases=style_profile.get("certainty_phrases", ["demonstrates", "confirms"]),
        conclusion_approach=style_profile.get("conclusion_approach", "summary then future directions"),
        formality_level=style_profile.get("formality_level", 8),
        first_person_usage=style_profile.get("first_person_usage", "we only"),
    )


def build_humanization_prompt(rewritten_text: str, style_profile: dict) -> str:
    """
    Assembles the humanization prompt with corpus fingerprint data.
    
    Args:
        rewritten_text: The LLM-rewritten text to humanize
        style_profile: Dictionary with corpus analysis results
    
    Returns:
        Fully assembled humanization prompt
    """
    return HUMANIZATION_PROMPT.format(
        rewritten_text=rewritten_text,
        corpus_sentence_examples="\n".join(
            f"  • {s}" for s in style_profile.get("sentence_examples", [])
        ),
        corpus_unique_phrases="\n".join(
            f"  • {p}" for p in style_profile.get("unique_phrases", [])
        ),
        sentence_length_pattern=(
            f"Avg: {style_profile.get('avg_sentence_length', 20)} words | "
            f"Range: {style_profile.get('min_sentence_length', 8)}–"
            f"{style_profile.get('max_sentence_length', 45)} words | "
            f"Pattern: {style_profile.get('sentence_variety', 'varies naturally')}"
        )
    )


def build_quality_check_prompt(original_text: str, rewritten_text: str, 
                                style_profile: dict) -> str:
    """
    Assembles the quality verification prompt.
    """
    summary = (
        f"Tone: {style_profile.get('tone', 'N/A')} | "
        f"Formality: {style_profile.get('formality_level', 'N/A')}/10 | "
        f"Passive voice: {style_profile.get('passive_voice_percent', 'N/A')}% | "
        f"Hedging: {style_profile.get('hedging_phrases', [])} | "
        f"Certainty: {style_profile.get('certainty_phrases', [])}"
    )
    return QUALITY_VERIFICATION_PROMPT.format(
        original_text=original_text,
        rewritten_text=rewritten_text,
        style_profile_summary=summary
    )


def format_style_profile(profile: dict) -> str:
    """
    Converts the style profile dictionary into a readable 
    string to inject into prompts.
    """
    lines = ["=== ACTIVE STYLE PROFILE ===\n"]
    for key, value in profile.items():
        if isinstance(value, list):
            lines.append(f"- {key}: {', '.join(str(v) for v in value)}")
        else:
            lines.append(f"- {key}: {value}")
    lines.append("\n=== END STYLE PROFILE ===")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
#  MODULE 10 — DOCUMENT TYPE CONFIGURATION
#  Adjusts system behavior per document type
# ─────────────────────────────────────────────────────────────

DOCUMENT_TYPE_CONFIGS = {

    "Review Article": {
        "description": "Synthesizes literature on a topic. No original data.",
        "key_sections": ["abstract", "introduction", "literature_review", 
                         "discussion", "conclusion"],
        "special_rules": [
            "Synthesize and compare multiple studies — do not just list them.",
            "Maintain the author's critical voice and evaluative stance.",
            "Preserve the narrative arc connecting all reviewed studies.",
            "Tables summarizing reviewed studies must be preserved exactly.",
        ],
        "forbidden_phrases": [
            "in conclusion", "this review aims", "this paper will discuss",
            "it is worth noting", "needless to say"
        ]
    },

    "Research Paper": {
        "description": "Reports original research. IMRAD structure.",
        "key_sections": ["abstract", "introduction", "methodology", 
                         "results", "discussion", "conclusion"],
        "special_rules": [
            "Results section: ZERO tolerance for altered numbers or statistics.",
            "Methods section: Preserve all protocols, instruments, and parameters.",
            "Discussion must not present new data not in Results.",
            "Preserve all ethical approval statements verbatim.",
        ],
        "forbidden_phrases": [
            "this study aims to", "in this paper we", "the purpose of this paper",
            "as mentioned above", "it goes without saying"
        ]
    },

    "Thesis": {
        "description": "Extended scholarly argument. Chapter-based structure.",
        "key_sections": ["abstract", "introduction", "literature_review", 
                         "methodology", "results", "discussion", 
                         "conclusion", "chapter_openers"],
        "special_rules": [
            "Each chapter must begin with an orientation paragraph.",
            "The thesis statement must be clearly preserved throughout.",
            "Cross-references between chapters must be maintained.",
            "Appendix references must be preserved exactly.",
            "Research questions/hypotheses must be stated identically.",
        ],
        "forbidden_phrases": [
            "in conclusion", "this thesis aims", "to summarize everything",
            "as previously stated", "it is important to mention"
        ]
    },

    "Scientific Report": {
        "description": "Concise, findings-first technical document.",
        "key_sections": ["abstract", "introduction", "methodology", 
                         "results", "conclusion"],
        "special_rules": [
            "Findings-first writing — lead with the result, then explain.",
            "Shorter paragraphs than research papers — typically 3–5 sentences.",
            "Bullet points in methods are acceptable if original uses them.",
            "Executive summary (if present) must be rewritten separately.",
            "Recommendations section must preserve all action items exactly.",
        ],
        "forbidden_phrases": [
            "it is recommended that", "the report will discuss",
            "this report aims to shed light on", "moving forward"
        ]
    }
}


# ─────────────────────────────────────────────────────────────
#  MODULE 11 — EXAMPLE USAGE / PIPELINE FLOW
#  Shows how all prompts connect in the software pipeline
# ─────────────────────────────────────────────────────────────

"""
PIPELINE FLOW FOR YOUR PYTHON APP:

PHASE 1 — CORPUS LEARNING (run once on your 132 articles):
─────────────────────────────────────────────────────────
for article in corpus_articles:
    analysis = llm.complete(
        CORPUS_ANALYZER_PROMPT.format(article_text=article)
    )  # returns JSON style analysis
    all_analyses.append(analysis)

style_profile = llm.complete(
    STYLE_AGGREGATOR_PROMPT.format(
        num_articles=132,
        all_analyses_json=json.dumps(all_analyses)
    )
)  # returns unified style profile JSON
save_style_profile(style_profile)  # save to local DB / JSON file


PHASE 2 — ARTICLE REWRITING (run for each new article):
────────────────────────────────────────────────────────
style_profile = load_style_profile()  # load saved profile
doc_type = get_user_selection()       # "Research Paper", "Thesis", etc.

# Option A — Section by section:
sections = split_document_by_sections(input_article)
rewritten_sections = {}

for section_name, section_text in sections.items():
    prompt = build_section_prompt(section_name, section_text, 
                                   style_profile, doc_type)
    rewritten = llm.complete(prompt)
    
    # Humanization pass
    human_prompt = build_humanization_prompt(rewritten, style_profile)
    humanized = llm.complete(human_prompt)
    
    # Quality check
    qc_prompt = build_quality_check_prompt(section_text, humanized, style_profile)
    quality = json.loads(llm.complete(qc_prompt))
    
    if not quality["pass"]:
        # Auto-retry with priority fixes injected into prompt
        rewritten_sections[section_name] = retry_rewrite(
            section_text, section_name, style_profile, 
            doc_type, quality["priority_fixes"]
        )
    else:
        rewritten_sections[section_name] = humanized

final_document = reassemble_document(rewritten_sections)


# Option B — Full document at once (for shorter articles):
prompt = FULL_DOCUMENT_PROMPT.format(
    master_system=MASTER_SYSTEM_PROMPT,
    style_profile=format_style_profile(style_profile),
    doc_type=doc_type,
    original_document=input_article
)
rewritten = llm.complete(prompt)
humanized = llm.complete(build_humanization_prompt(rewritten, style_profile))
"""


# ─────────────────────────────────────────────────────────────
#  MODULE 12 — RETRY PROMPT
#  Used when quality check fails — injects specific fixes
# ─────────────────────────────────────────────────────────────

RETRY_REWRITE_PROMPT = """
{master_system}

STYLE PROFILE:
{style_profile}

DOCUMENT TYPE: {doc_type}
SECTION: {section_name}

The previous rewrite did not pass quality control. 
Here are the SPECIFIC ISSUES that must be fixed in this rewrite:

PRIORITY FIXES REQUIRED:
{priority_fixes}

ORIGINAL TEXT (ground truth — preserve all data):
\"\"\"
{original_text}
\"\"\"

PREVIOUS FAILED REWRITE (do NOT copy this — rewrite from scratch):
\"\"\"
{failed_rewrite}
\"\"\"

Rewrite the section now, fixing ALL listed issues. Output ONLY the rewritten text.
"""

def build_retry_prompt(section_name: str, original_text: str, 
                        failed_rewrite: str, style_profile: dict,
                        doc_type: str, priority_fixes: list) -> str:
    """Assembles retry prompt when quality check fails."""
    fixes_formatted = "\n".join(f"  {i+1}. {fix}" for i, fix in enumerate(priority_fixes))
    return RETRY_REWRITE_PROMPT.format(
        master_system=MASTER_SYSTEM_PROMPT,
        style_profile=format_style_profile(style_profile),
        doc_type=doc_type,
        section_name=section_name,
        priority_fixes=fixes_formatted,
        original_text=original_text,
        failed_rewrite=failed_rewrite
    )


# ─────────────────────────────────────────────────────────────
#  END OF PROMPT SYSTEM
#  Total modules: 12
#  Prompts defined: 14 unique prompt templates
#  Python functions: 5 builder functions
# ─────────────────────────────────────────────────────────────
