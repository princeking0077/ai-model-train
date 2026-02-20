"""
app/llm.py
─────────────────────────────────────────────────
Flexible LLM backend adapter.

Priority order (auto-detected at runtime):
  1. Ollama (local, offline) — if running on localhost:11434
  2. Google Gemini API  — if GEMINI_API_KEY env var is set
  3. Passthrough fallback — returns original text unchanged
"""

import os
import json
import urllib.request
from pydantic import BaseModel


class LLMConfig(BaseModel):
    # Ollama settings
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.1")
    ollama_api:   str = os.getenv("OLLAMA_API",   "http://localhost:11434/api")
    # Gemini settings
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    gemini_key:   str = os.getenv("GEMINI_API_KEY", "")


def _ollama_available(config: LLMConfig) -> bool:
    """Return True if Ollama server responds."""
    try:
        urllib.request.urlopen(
            config.ollama_api.replace("/api", ""), timeout=1
        )
        return True
    except Exception:
        return False


def _call_ollama(prompt: str, config: LLMConfig) -> str:
    """Send prompt to Ollama and return the response text."""
    url  = f"{config.ollama_api}/generate"
    data = json.dumps({"model": config.ollama_model,
                       "prompt": prompt, "stream": False}).encode()
    req  = urllib.request.Request(url, data=data,
                                  headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode()).get("response", "")


def _call_gemini(prompt: str, config: LLMConfig) -> str:
    """Send prompt to Google Gemini and return the response text."""
    import google.generativeai as genai
    genai.configure(api_key=config.gemini_key)
    model = genai.GenerativeModel(config.gemini_model)
    response = model.generate_content(prompt)
    return response.text


def generate_completion(prompt: str, config: LLMConfig = None) -> str:
    """
    Route the prompt to the best available LLM backend.
    Returns the LLM response string, or empty string on failure.
    """
    if config is None:
        config = LLMConfig()

    # 1 — Try Ollama (fully offline)
    if _ollama_available(config):
        try:
            return _call_ollama(prompt, config)
        except Exception as e:
            print(f"[LLM] Ollama error: {e}")

    # 2 — Try Gemini (online, needs API key)
    if config.gemini_key:
        try:
            return _call_gemini(prompt, config)
        except Exception as e:
            print(f"[LLM] Gemini error: {e}")

    # 3 — No LLM available
    print("[LLM] No LLM backend available. Returning empty.")
    return ""
