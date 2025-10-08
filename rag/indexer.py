# rag/indexer.py
from pathlib import Path
import yaml, re
from typing import List
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Document
from llama_index.core import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.ollama import OllamaEmbedding

# --- Readers (robust across versions) ---
# Try fast PyMuPDF first; fall back to pypdf-based PDFReader
try:
    from llama_index.readers.file import PyMuPDFReader  # requires: pip install pymupdf
    HAVE_PYMUPDF = True
except Exception:
    HAVE_PYMUPDF = False

from llama_index.readers.file import PDFReader, DocxReader, MarkdownReader  # safe & common

REF_MARKERS = [r"\nreferences\b", r"\nbibliography\b", r"\nacknowledg(e)?ments\b"]

def load_config(cfg_path: str = "config.yaml"):
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)

def strip_references(text: str) -> str:
    """Remove trailing references/bibliography/acknowledgments sections (heuristic)."""
    lower = text.lower()
    cut = None
    for pat in REF_MARKERS:
        matches = list(re.finditer(pat, lower))
        if matches:
            pos = matches[-1].start()
            # only cut if marker is in the last 25% of the doc to avoid false positives
            if pos > 0.75 * len(text):
                cut = pos if (cut is None or pos < cut) else cut
    return text[:cut] if cut else text

def _make_file_extractor():
    """Prefer PyMuPDF; otherwise fall back to PDFReader. Let .txt use default reader."""
    pdf_loader = PyMuPDFReader() if HAVE_PYMUPDF else PDFReader()
    return {
        ".pdf": pdf_loader,
        ".docx": DocxReader(),
        ".md": MarkdownReader(),
        # ".txt" omitted → SimpleDirectoryReader default handles it
    }

def _log(msg: str):
    print(msg, flush=True)

def build_index(cfg_path: str = "config.yaml"):
    cfg = load_config(cfg_path)
    data_dir = cfg["paths"]["data"]
    persist_dir = cfg["paths"]["storage"]

    # Local LLM + embeddings via Ollama
    Settings.llm = Ollama(model=cfg["model"]["chat"])
    Settings.embed_model = OllamaEmbedding(model_name=cfg["model"]["embed"])

    # Some PDF readers expect a working dir; create a harmless one to avoid odd errors
    Path("static").mkdir(exist_ok=True)

    file_extractor = _make_file_extractor()

    # Robust loader: skip hidden, don’t crash on a single bad file
    reader = SimpleDirectoryReader(
        input_dir=data_dir,
        file_extractor=file_extractor,
        exclude_hidden=True,
        recursive=False,
        errors="ignore",  # skip unreadable files instead of raising
    )

    raw_docs: List[Document] = []
    try:
        raw_docs = reader.load_data()
    except Exception as e:
        _log(f"⚠️  Directory read error: {e}")

    cleaned_docs: List[Document] = []
    skipped = 0

    for d in raw_docs:
        text = getattr(d, "text", "") or ""
        fname = (d.metadata or {}).get("file_name") or "(unknown)"
        if not text or len(text.strip()) < 200:
            _log(f"⚠️  Very short/empty parse, skipping: {fname}")
            skipped += 1
            continue
        text = strip_references(text)
        cleaned_docs.append(Document(text=text, metadata=d.metadata))

    if not cleaned_docs:
        _log("⚠️  No usable documents parsed. Check your files and PDF dependencies (pymupdf/pypdf).")

    index = VectorStoreIndex.from_documents(cleaned_docs)

    storage = StorageContext.from_defaults()
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=persist_dir)

    _log(f"Indexed {len(cleaned_docs)} files (skipped {skipped}) → {persist_dir}")
