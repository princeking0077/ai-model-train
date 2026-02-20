import os
import json
import re
import pymupdf  # PyMuPDF
import docx
from typing import Dict, List, Any

CORPUS_DATA_DIR = "corpus_data"

def ensure_corpus_dir():
    if not os.path.exists(CORPUS_DATA_DIR):
        os.makedirs(CORPUS_DATA_DIR)

def extract_text_pypdf(filepath: str) -> Dict[str, Any]:
    """
    Extracts structure from PDF using heuristics (font sizes for headers).
    """
    doc = pymupdf.open(filepath)
    extracted = {
        "title": "",
        "author": "", # Hard to extract reliably without metadata
        "abstract": "",
        "sections": [],
        "references": [],
        "footnotes": [],
        "citations": [],
        "full_text": ""
    }
    
    # Simple heuristic: Assumption is Title is largest font on first page
    # and headings are larger than body text.
    
    # This is a simplified extraction. Real-world PDF extraction is very complex.
    full_text = ""
    current_section = "Introduction" # Default start
    section_content = []
    
    for page in doc:
        blocks = page.get_text("dict")["blocks"]
        for b in blocks:
            if "lines" in b:
                for line in b["lines"]:
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        
                        size = span["size"]
                        # Heuristic for headings (tune these thresholds)
                        if size > 14: # Potential heading
                             if section_content:
                                 extracted["sections"].append({
                                     "heading": current_section,
                                     "content": "\n".join(section_content)
                                 })
                                 section_content = []
                             current_section = text
                        else:
                            section_content.append(text)
                            
                            # Naive citation detection (e.g., [1], (Smith, 2020))
                            if re.search(r'\[\d+\]', text) or re.search(r'\([A-Z][a-z]+, \d{4}\)', text):
                                extracted["citations"].append(text)

                        full_text += text + " "
    
    # Flush last section
    if section_content:
        extracted["sections"].append({
            "heading": current_section,
            "content": "\n".join(section_content)
        })

    extracted["full_text"] = full_text
    extracted["title"] = doc.metadata.get("title", "")
    extracted["author"] = doc.metadata.get("author", "")
    
    return extracted

def extract_text_docx(filepath: str) -> Dict[str, Any]:
    doc = docx.Document(filepath)
    extracted = {
        "title": doc.core_properties.title or "",
        "author": doc.core_properties.author or "",
        "abstract": "",
        "sections": [],
        "references": [],
        "citations": [],
        "full_text": ""
    }
    
    current_section = "Start"
    section_content = []
    
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
            
        style_name = para.style.name.lower()
        if 'heading' in style_name:
            if section_content:
                extracted["sections"].append({
                    "heading": current_section,
                    "content": "\n".join(section_content)
                })
                section_content = []
            current_section = text
        else:
            section_content.append(text)
            if re.search(r'\[\d+\]', text) or re.search(r'\([A-Z][a-z]+, \d{4}\)', text):
                 extracted["citations"].append(text)

    if section_content:
        extracted["sections"].append({
            "heading": current_section,
            "content": "\n".join(section_content)
        })
        
    return extracted

def extract_text_txt(filepath: str) -> Dict[str, Any]:
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
        
    return {
        "full_text": text,
        "sections": [{"heading": "Body", "content": text}]
    }

def scan_and_process():
    ensure_corpus_dir()
    supported_extensions = {'.pdf', '.docx', '.txt'}
    processed_count = 0
    errors = 0
    
    files = [f for f in os.listdir('.') if os.path.isfile(f) and os.path.splitext(f)[1].lower() in supported_extensions]
    
    print(f"Found {len(files)} potential article files.")
    
    for filename in files:
        try:
            ext = os.path.splitext(filename)[1].lower()
            data = {}
            if ext == '.pdf':
                data = extract_text_pypdf(filename)
            elif ext == '.docx':
                data = extract_text_docx(filename)
            elif ext == '.txt':
                data = extract_text_txt(filename)
            
            data["filename"] = filename
            
            output_path = os.path.join(CORPUS_DATA_DIR, f"{filename}.json")
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4)
                
            processed_count += 1
            print(f"Processed: {filename}")
            
        except Exception as e:
            print(f"Failed to process {filename}: {e}")
            errors += 1
            
    print(f"\nSummary: Successfully processed {processed_count} files. Failed: {errors}.")

if __name__ == "__main__":
    scan_and_process()
