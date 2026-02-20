from fastapi import FastAPI
from .scanner import scan_and_process
from .analyzer import build_style_profile
from .rewriter import rewrite_article

app = FastAPI(title="Scientific Article Rewriter API")

@app.get("/")
def read_root():
    return {"message": "Welcome to the Scientific Article Rewriter API"}

@app.post("/scan")
def run_scan():
    # In a real app this should probably be an async task queue
    scan_and_process()
    return {"status": "success", "message": "Corpus scanning complete"}

@app.post("/analyze")
def run_analysis(profile_name: str = "default"):
    build_style_profile(profile_name)
    return {"status": "success", "message": f"Profile '{profile_name}' created"}

@app.post("/rewrite")
def run_rewrite(filepath: str, doc_type: str = "Research Paper", profile_name: str = "default"):
    try:
        rewrite_article(filepath, doc_type, profile_name)
        return {"status": "success", "message": f"Rewriting complete for {filepath}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
