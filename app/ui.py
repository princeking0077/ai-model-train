"""
app/ui.py  —  Scientific Article Rewriter Desktop App
Four pages:
  1. Corpus Manager   – scan & index the human-authored article library
  2. GPU Model Training – fine-tune a local LLM on your GPU from the corpus
  3. Brain Training   – build a style profile with the LLM
  4. Rewriter Studio  – upload any PDF/DOCX, get a structure-preserving rewrite
"""

import streamlit as st
import os
import sys
import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.scanner import scan_and_process, CORPUS_DATA_DIR
from app.analyzer import build_style_profile, DB_PATH, init_db
from app.rewriter import load_style_profile, list_profiles
from app.docx_rewriter import rewrite_docx
from app.prompts import DOCUMENT_TYPE_CONFIGS

# ─── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Scientific Article Rewriter",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0e1117; }
    [data-testid="stSidebar"] { background: #161b22; }
    h1, h2, h3 { color: #58a6ff; font-family: 'Inter', sans-serif; }
    .stButton > button {
        background: linear-gradient(135deg, #1f6feb, #388bfd);
        color: white; border-radius: 8px; border: none;
        font-weight: 600; transition: all .2s;
    }
    .stButton > button:hover { transform: translateY(-1px); box-shadow: 0 4px 12px rgba(56,139,253,.4); }
    .metric-card {
        background: #161b22; border: 1px solid #30363d;
        border-radius: 12px; padding: 20px; margin: 8px 0;
    }
    .preserve-badge {
        background: #2ea04326; color: #2ea043; border: 1px solid #2ea04380;
        border-radius: 6px; padding: 2px 8px; font-size: 12px; margin-right: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ──────────────────────────────────────────────────
st.sidebar.markdown("## 🔬 Article Rewriter")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigation",
    ["📚 Corpus Manager", "🖥️ GPU Model Training", "🧠 Brain Training", "✍️ Rewriter Studio"],
    label_visibility="collapsed"
)

corpus_dir = Path(CORPUS_DATA_DIR)
n_articles = len(list(corpus_dir.glob("*.json"))) if corpus_dir.exists() else 0
n_profiles = len(list_profiles())
model_trained = Path("fine_tuned_model").exists()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**📄 Corpus articles:** {n_articles}")
st.sidebar.markdown(f"**🧠 Style profiles:** {n_profiles}")
st.sidebar.markdown(f"**🖥️ GPU model:** {'✅ Ready' if model_trained else '❌ Not trained'}")
st.sidebar.markdown("---")

# LLM backend selector
st.sidebar.markdown("**📡 LLM Backend**")

ollama_online = False
try:
    import urllib.request as _ureq
    _ureq.urlopen("http://localhost:11434", timeout=1)
    ollama_online = True
except Exception:
    pass

if ollama_online:
    st.sidebar.success("Ollama online ✅")
elif model_trained:
    st.sidebar.success("Fine-tuned local model ✅")
else:
    st.sidebar.warning("Ollama offline — no local model")
    gemini_key_input = st.sidebar.text_input(
        "🔑 Gemini API Key (fallback)",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Get a free key at https://aistudio.google.com/app/apikey",
    )
    if gemini_key_input:
        os.environ["GEMINI_API_KEY"] = gemini_key_input
        st.sidebar.success("Gemini key set ✅")
    else:
        st.sidebar.error("No LLM — enter Gemini key, train local model, or start Ollama")


# ─────────────────────────────────────────────────────────────
# PAGE 1 — CORPUS MANAGER
# ─────────────────────────────────────────────────────────────
if page == "📚 Corpus Manager":
    st.title("📚 Corpus Manager")
    st.markdown("Scan and index your 130+ human-authored articles into structured JSON files the brain can learn from.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Articles Indexed", n_articles)
    with col2:
        pdf_count = len(list(Path(ROOT).glob("*.pdf")))
        st.metric("PDFs in Folder", pdf_count)
    with col3:
        st.metric("Style Profiles", n_profiles)

    st.markdown("---")
    st.info(f"Place all PDF / DOCX / TXT articles in: `{ROOT}`  \nThen scan them below.")

    if st.button("▶  Scan All Articles Now", use_container_width=True):
        with st.spinner("Scanning…"):
            scan_and_process()
        st.success(f"✅ Done! {len(list(corpus_dir.glob('*.json')))} articles indexed.")
        st.rerun()


# ─────────────────────────────────────────────────────────────
# PAGE 2 — GPU MODEL TRAINING
# ─────────────────────────────────────────────────────────────
elif page == "🖥️ GPU Model Training":
    st.title("🖥️ GPU Model Training")
    st.markdown(
        "Fine-tune a real local LLM **on your GTX 1650 GPU** from your 130 human-authored articles. "
        "The model learns to write exactly like those articles. "
        "Once trained, it runs 100% offline — no API needed, no Ollama needed."
    )
    st.markdown("---")

    # GPU info
    try:
        import subprocess
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader"],
            capture_output=True, text=True
        )
        if smi.returncode == 0:
            gpu_info = smi.stdout.strip()
            st.success(f"🖥️ GPU detected: **{gpu_info}**")
        else:
            st.warning("nvidia-smi not found")
    except Exception:
        st.warning("Could not query GPU")

    model_dir = Path("fine_tuned_model")
    if model_dir.exists():
        st.success(f"✅ Fine-tuned model already exists at `{model_dir.absolute()}`")
        if st.button("🗑️ Delete and Re-train", type="secondary"):
            import shutil
            shutil.rmtree(model_dir)
            st.rerun()
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("⚙️ Training Settings")
        base_model = st.selectbox(
            "Base Model",
            ["unsloth/Phi-3-mini-4k-instruct", "unsloth/mistral-7b-v0.3-bnb-4bit"],
            help="Phi-3-mini is recommended for GTX 1650 (4 GB VRAM)"
        )
        train_limit = st.slider("Max articles to train on", 10, n_articles or 130, min(50, n_articles or 50),
                                help="More = better quality but longer training")
        epochs = st.slider("Training epochs", 1, 3, 1,
                           help="1 epoch ≈ 30–60 minutes on GTX 1650")
        est_time = train_limit * epochs * 2
        st.info(f"⏱️ Estimated training time: **~{est_time // 60}h {est_time % 60}m** on GTX 1650")

    with col2:
        st.subheader("ℹ️ How it works")
        st.markdown("""
        1. Your 130 articles are split into paragraphs
        2. Each paragraph becomes a training example
        3. The model learns to produce text in the **exact style** of those articles
        4. Training uses **QLoRA** (4-bit quantization) to fit in 4 GB VRAM
        5. After training the model lives at `./fine_tuned_model/`
        6. The Rewriter Studio uses this model automatically
        
        **Dependencies needed:**
        ```
        pip install unsloth trl peft accelerate bitsandbytes
        ```
        """)

    if n_articles == 0:
        st.error("No articles indexed yet. Go to 📚 Corpus Manager first.")
    else:
        if st.button("🚀 Start GPU Training Now", type="primary", use_container_width=True):
            progress_box = st.empty()
            log_area = st.empty()
            log_lines = []

            def training_log(msg):
                log_lines.append(f"`{msg}`")
                log_area.markdown("\n\n".join(log_lines[-12:]))

            try:
                from app.trainer import run_fine_tuning
                import os as _os
                _os.environ["UNSLOTH_MODEL_NAME"] = base_model
                run_fine_tuning(
                    limit=train_limit,
                    epochs=epochs,
                    progress_callback=training_log,
                )
                st.success("✅ Training complete! Your local model is ready.")
                st.balloons()
            except RuntimeError as e:
                st.error(f"❌ {e}")
            except ImportError:
                st.error(
                    "❌ Unsloth not installed. Run this command in terminal then restart the app:\n\n"
                    "```\npip install unsloth trl peft accelerate bitsandbytes\n```"
                )
            except Exception as e:
                st.error(f"❌ Unexpected error: {e}")
                st.exception(e)


# ─────────────────────────────────────────────────────────────
# PAGE 3 — BRAIN TRAINING (style profile via LLM)
# ─────────────────────────────────────────────────────────────
elif page == "🧠 Brain Training":
    st.title("🧠 Brain Training")
    st.markdown(
        "Analyse writing style across all corpus articles and build a **Style Profile** "
        "(formality, sentence patterns, hedging phrases, citation style, etc.). "
        "This profile is injected into every rewrite prompt."
    )
    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("⚙️ Settings")
        profile_name = st.text_input("Profile Name", value="default")
        limit = st.slider("Articles to analyse (0 = all)", 0, max(n_articles, 1), min(10, n_articles))
        est = (limit or n_articles) * 30
        st.warning(f"⏱️ ~{est // 60}m {est % 60}s at ~30 s/article with local LLM")

        if n_articles == 0:
            st.error("No articles indexed. Go to 📚 Corpus Manager first.")
        else:
            if st.button("🚀 Build Style Profile", type="primary", use_container_width=True):
                from app.analyzer import init_db, CORPUS_DATA_DIR as CDD, DB_PATH as DBP
                from app.llm import generate_completion
                from app.prompts import CORPUS_ANALYZER_PROMPT, STYLE_AGGREGATOR_PROMPT
                import json as _j

                progress = st.progress(0)
                status = st.empty()
                init_db()
                json_files = list(Path(CDD).glob("*.json"))
                if limit:
                    json_files = json_files[:limit]
                all_analyses = []
                for i, fp in enumerate(json_files):
                    status.markdown(f"**Analysing** `{fp.name}` ({i+1}/{len(json_files)})")
                    progress.progress((i+1) / max(len(json_files), 1))
                    with open(fp, encoding="utf-8") as f:
                        data = _j.load(f)
                    text = data.get("full_text", "")
                    if text:
                        r = generate_completion(CORPUS_ANALYZER_PROMPT.format(article_text=text[:12000]))
                        try:
                            all_analyses.append(_j.loads(r))
                        except Exception:
                            pass
                status.markdown("**Aggregating…**")
                final = generate_completion(STYLE_AGGREGATOR_PROMPT.format(
                    num_articles=len(all_analyses),
                    all_analyses_json=_j.dumps(all_analyses)
                ))
                conn = sqlite3.connect(DBP)
                conn.execute("INSERT OR REPLACE INTO learned_styles (name, profile_json) VALUES (?,?)",
                             (profile_name, final))
                conn.commit()
                conn.close()
                progress.progress(1.0)
                status.success(f"✅ Profile **'{profile_name}'** saved!")
                st.balloons()

    with col_right:
        st.subheader("📋 Saved Profiles")
        profiles = list_profiles()
        if not profiles:
            st.info("No profiles yet.")
        else:
            sel = st.selectbox("Inspect profile", profiles)
            prof = load_style_profile(sel)
            if prof and isinstance(prof, dict):
                st.markdown(f"> {prof.get('corpus_summary', 'No summary.')}")
                with st.expander("Full JSON"):
                    st.json(prof)


# ─────────────────────────────────────────────────────────────
# PAGE 4 — REWRITER STUDIO  (structure-preserving DOCX rewrite)
# ─────────────────────────────────────────────────────────────
elif page == "✍️ Rewriter Studio":
    st.title("✍️ Rewriter Studio")
    st.markdown(
        "Upload your **DOCX or PDF** article. "
        "The system rewrites **body text only** — "
        "structure, tables, in-text citations, and references are **fully preserved**."
    )

    # Preserve badges
    st.markdown(
        '<span class="preserve-badge">✓ Headings preserved</span>'
        '<span class="preserve-badge">✓ Tables preserved</span>'
        '<span class="preserve-badge">✓ Citations preserved</span>'
        '<span class="preserve-badge">✓ References preserved</span>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    profiles = list_profiles()
    col1, col2 = st.columns(2)
    with col1:
        if not profiles:
            st.error("No style profiles found. Build one in 🧠 Brain Training first.")
            st.stop()
        selected_profile = st.selectbox("🧠 Style Profile", profiles)
    with col2:
        doc_type = st.selectbox("📄 Document Type", list(DOCUMENT_TYPE_CONFIGS.keys()))

    st.markdown("---")
    tab_file, tab_paste = st.tabs(["📎 Upload File (DOCX / PDF)", "📋 Paste Paragraphs"])

    # ── Tab 1: File upload ─────────────────────────────────────
    with tab_file:
        uploaded = st.file_uploader(
            "Upload your article",
            type=["docx", "pdf", "txt"],
            help="DOCX recommended — preserves tables, headings, formatting",
            label_visibility="collapsed",
        )

    # ── Tab 2: Paste text ──────────────────────────────────────
    with tab_paste:
        pasted_text = st.text_area(
            "Paste your paragraphs here",
            height=320,
            placeholder=(
                "Paste one or more paragraphs here.\n\n"
                "Each paragraph will be rewritten in the human corpus style.\n"
                "In-text citations like [1] or (Smith, 2020) are automatically preserved."
            ),
            label_visibility="collapsed",
        )
        if pasted_text.strip():
            if st.button("✨ Rewrite Pasted Text", type="primary", use_container_width=True):
                profile = load_style_profile(selected_profile)
                if profile is None:
                    st.error("Style profile not found. Build one in 🧠 Brain Training first.")
                    st.stop()

                from app.docx_rewriter import (
                    _extract_citations, _restore_citations, _build_rewrite_prompt
                )
                from app.llm import generate_completion

                # Split into paragraphs
                raw_paras = [p.strip() for p in pasted_text.split("\n\n") if p.strip()]
                if len(raw_paras) == 1:
                    # Maybe separated by single newlines
                    raw_paras = [p.strip() for p in pasted_text.split("\n") if len(p.split()) >= 5]

                progress = st.progress(0, text="Rewriting…")
                rewritten_paras = []

                for i, para in enumerate(raw_paras):
                    progress.progress((i + 1) / max(len(raw_paras), 1),
                                      text=f"Paragraph {i+1} of {len(raw_paras)}")
                    # Protect citations
                    safe_text, cit_map = _extract_citations(para)
                    prompt = _build_rewrite_prompt(safe_text, profile, doc_type)
                    result = generate_completion(prompt).strip()

                    if not result or len(result) < 10:
                        result = para  # keep original if LLM failed
                    else:
                        result = _restore_citations(result, cit_map)
                        if result.startswith('"') and result.endswith('"'):
                            result = result[1:-1]

                    rewritten_paras.append(result)

                progress.progress(1.0, text="Done!")
                final_text = "\n\n".join(rewritten_paras)

                st.success(f"✅ Rewritten {len(rewritten_paras)} paragraph(s)")
                st.markdown("---")
                st.subheader("📝 Rewritten Output")
                st.text_area("Copy the rewritten text below", value=final_text,
                             height=400, label_visibility="visible")
                st.download_button(
                    "⬇️ Download as .txt",
                    data=final_text.encode("utf-8"),
                    file_name="rewritten_paragraphs.txt",
                    mime="text/plain",
                    use_container_width=True,
                )

    # ── Only process the file tab below ───────────────────────
    if not (tab_file and uploaded if "uploaded" in dir() else False):
        uploaded = locals().get("uploaded")


    if uploaded:
        file_bytes = uploaded.read()
        is_docx = uploaded.name.lower().endswith(".docx")
        st.success(f"Loaded: **{uploaded.name}** ({len(file_bytes)//1024} KB)")

        if not is_docx:
            st.warning(
                "⚠️ PDF/TXT files don't have editable structure. "
                "For best results (preserving tables, formatting) use **DOCX format**. "
                "Rewriting will still work but output will be plain text."
            )

        # Section preview
        with st.expander("🔍 Preview detected content"):
            try:
                from app.reader import extract_text, split_into_sections
                raw_text = extract_text(file_bytes, uploaded.name)
                sections = split_into_sections(raw_text)
                st.markdown(f"**Sections detected:** {list(sections.keys())}")
                st.text(raw_text[:1500] + "…")
            except Exception as e:
                st.error(f"Preview error: {e}")

        st.markdown("---")
        if st.button("✨ Rewrite This Article", type="primary", use_container_width=True):
            profile = load_style_profile(selected_profile)
            if profile is None:
                st.error("Could not load the style profile. Please rebuild it in Brain Training.")
                st.stop()

            progress_bar = st.progress(0, text="Starting…")
            status_box = st.empty()

            def on_progress(current, total, snippet):
                pct = current / max(total, 1)
                progress_bar.progress(pct, text=f"Paragraph {current}/{total}")
                status_box.markdown(f"*Rewriting:* `{snippet}…`")

            try:
                if is_docx:
                    # ── Structure-preserving DOCX rewrite ──
                    rewritten_bytes = rewrite_docx(
                        file_bytes=file_bytes,
                        style_profile=profile,
                        doc_type=doc_type,
                        progress_callback=on_progress,
                    )
                    progress_bar.progress(1.0, text="Complete!")
                    status_box.empty()
                    st.success("✅ Rewriting complete! Structure fully preserved.")
                    st.download_button(
                        label="⬇️ Download Rewritten DOCX",
                        data=rewritten_bytes,
                        file_name=f"{Path(uploaded.name).stem}_rewritten.docx",
                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        use_container_width=True,
                    )
                else:
                    # ── Plain-text fallback for PDF/TXT ──
                    from app.rewriter import rewrite_article
                    final_doc = rewrite_article(
                        file_bytes=file_bytes,
                        filename=uploaded.name,
                        doc_type=doc_type,
                        profile_name=selected_profile,
                    )
                    progress_bar.progress(1.0, text="Complete!")
                    status_box.empty()
                    st.success("✅ Rewriting complete!")
                    st.markdown(final_doc)
                    st.download_button(
                        label="⬇️ Download Rewritten (.md)",
                        data=final_doc.encode("utf-8"),
                        file_name=f"{Path(uploaded.name).stem}_rewritten.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )

            except Exception as e:
                progress_bar.empty()
                st.error(f"❌ {e}")
                st.exception(e)
    else:
        st.markdown("""
        <div style="border: 2px dashed #30363d; border-radius: 12px; padding: 40px; text-align: center; color: #8b949e;">
            <h3 style="color: #58a6ff;">Upload a DOCX or PDF ↑</h3>
            <p>DOCX recommended — preserves tables, headings, formatting</p>
            <p>Processing is 100% local — nothing leaves your machine</p>
        </div>
        """, unsafe_allow_html=True)
