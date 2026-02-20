import json
import sqlite3
from pathlib import Path
from .llm import generate_completion
from .prompts import CORPUS_ANALYZER_PROMPT, STYLE_AGGREGATOR_PROMPT
from .scanner import CORPUS_DATA_DIR

DB_PATH = "style_database.sqlite"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS learned_styles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE,
            profile_json TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def build_style_profile(profile_name: str = "default", limit: int = None):
    """
    Reads extracted article JSONs, runs them through the LLM analyzer,
    and builds an aggregated style profile.
    """
    init_db()
    corpus_dir = Path(CORPUS_DATA_DIR)
    json_files = list(corpus_dir.glob("*.json"))
    
    if limit is not None and limit > 0:
        json_files = json_files[:limit]
        
    if not json_files:
        print("No processed articles found. Run scan first.")
        return
    
    all_analyses = []
    
    for fpath in json_files:
        with open(fpath, 'r', encoding='utf-8') as f:
            article_data = json.load(f)
            text = article_data.get("full_text", "")
            if text:
                print(f"Analyzing {fpath.name}...")
                prompt = CORPUS_ANALYZER_PROMPT.format(article_text=text[:15000]) # Cap text for context limits
                result = generate_completion(prompt)
                try:
                    all_analyses.append(json.loads(result))
                except json.JSONDecodeError:
                    print(f"Failed to parse JSON for {fpath.name}")
                    
    print(f"Aggregating {len(all_analyses)} analyses...")
    agg_prompt = STYLE_AGGREGATOR_PROMPT.format(
        num_articles=len(all_analyses),
        all_analyses_json=json.dumps(all_analyses)
    )
    final_profile_json = generate_completion(agg_prompt)
    
    # Save to database
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT OR REPLACE INTO learned_styles (name, profile_json) VALUES (?, ?)", 
        (profile_name, final_profile_json)
    )
    conn.commit()
    conn.close()
    print(f"Saved style profile '{profile_name}' to {DB_PATH}")
