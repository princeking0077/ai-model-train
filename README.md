# Scientific Article Rewriter

An offline desktop app that **learns to write like human authors** from a corpus of scientific articles, then rewrites any uploaded document in the same human style.

---

## Quick Start

```bash
# 1. Clone
git clone https://github.com/princeking0077/ai-model-train.git
cd ai-model-train

# 2. Install Python deps (Python 3.11 recommended)
pip install -r requirements.txt

# 3. Install CUDA PyTorch (for GPU training — requires NVIDIA GPU)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 4. Place your PDF/DOCX articles in this folder, then run the app
python -m streamlit run app/ui.py
```

Open your browser at **http://localhost:8501**

---

## Workflow

| Step | Page | What it does |
|------|------|-------------|
| 1 | 📚 Corpus Manager | Scans all PDFs/DOCX → extracts text → saves to `corpus_data/` |
| 2 | 🖥️ GPU Model Training | Fine-tunes Phi-3-mini on your corpus using QLoRA (needs NVIDIA GPU) |
| 3 | 🧠 Brain Training | Builds a style profile in SQLite using LLM analysis |
| 4 | ✍️ Rewriter Studio | Upload any DOCX/PDF → get a human-style rewritten DOCX |

---

## LLM Options (pick one)

| Option | How to enable |
|--------|--------------|
| **Local GPU model** (offline) | Complete GPU Training step — uses `./fine_tuned_model/` |
| **Ollama** (offline) | `ollama serve` + `ollama pull llama3.1` |
| **Gemini API** (online, free) | Paste API key in the sidebar — get one at https://aistudio.google.com/app/apikey |

---

## GPU Training Details

- Tested on: NVIDIA GTX 1650 (4 GB VRAM)
- Base model: `microsoft/Phi-3-mini-4k-instruct`
- Quantization: 4-bit QLoRA (fits in 4 GB VRAM)
- ~1–2 hours for 50 articles, 1 epoch

---

## Project Structure

```
app/
├── ui.py            # Streamlit desktop app (4 pages)
├── trainer.py       # GPU QLoRA fine-tuning (HuggingFace PEFT)
├── docx_rewriter.py # Structure-preserving paragraph rewriter
├── rewriter.py      # Full document rewrite pipeline
├── analyzer.py      # Corpus style analysis → SQLite profile
├── scanner.py       # PDF/DOCX/TXT text extraction to JSON
├── reader.py        # Document reader + academic section splitter
├── llm.py           # LLM backend (Ollama / Gemini / local model)
├── prompts.py       # All LLM prompt templates
└── cli.py           # CLI commands (scan / analyze / rewrite)
```

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3.1` | Ollama model name |
| `OLLAMA_API` | `http://localhost:11434/api` | Ollama endpoint |
| `GEMINI_API_KEY` | — | Google Gemini API key |

---

## Rewriting Features

- ✅ Paragraph-by-paragraph rewriting (not full-document replacement)
- ✅ Headings preserved exactly
- ✅ Tables preserved exactly  
- ✅ In-text citations `[1]`, `(Smith, 2020)` auto-protected
- ✅ References section untouched
- ✅ Output as `.docx` (same formatting) or paste text
- ✅ Progress bar per paragraph
