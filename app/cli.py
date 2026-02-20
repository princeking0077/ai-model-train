import typer
from .scanner import scan_and_process
from .analyzer import build_style_profile
from .rewriter import rewrite_article

app = typer.Typer(help="Scientific Article Rewriter CLI")

@app.command()
def scan():
    """Scans the current directory for PDF, DOCX, and TXT files and extracts them."""
    scan_and_process()

@app.command()
def analyze(profile_name: str = typer.Option("default", help="Name of the style profile to save"), limit: int = typer.Option(0, help="Limit number of articles to analyze")):
    """Analyzes the scanned articles and builds a style profile."""
    build_style_profile(profile_name, limit)

@app.command()
def rewrite(filepath: str, doc_type: str = typer.Option("Research Paper"), profile_name: str = typer.Option("default")):
    """Rewrites a given article using the learned style profile."""
    typer.echo(f"Rewriting {filepath} as a {doc_type} using profile '{profile_name}'...")
    rewrite_article(filepath, doc_type, profile_name)

if __name__ == "__main__":
    app()
