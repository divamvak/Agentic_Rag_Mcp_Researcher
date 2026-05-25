"""
ingest.py — Load documents into the knowledge base.

Reads a file or URL, splits it into chunks, and stores them in ChromaDB.
The agent can then search this knowledge base via the knowledge_server MCP.

Supported sources:
  - PDF files  (.pdf)
  - Text files (.txt, .md)
  - Web URLs   (downloads and extracts text)

Usage:
  python ingest.py path/to/paper.pdf
  python ingest.py path/to/notes.txt
  python ingest.py https://example.com/article
"""

import sys
import re
import argparse
from pathlib import Path

import httpx
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── ChromaDB setup — same config as knowledge_server.py ───────────────────
#
# Both ingest.py and knowledge_server.py point to the same DATA_DIR,
# so they share the same persistent collection.
#
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

client     = chromadb.PersistentClient(path=str(DATA_DIR))
ef         = embedding_functions.DefaultEmbeddingFunction()
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"},
)

# ── Text splitter ──────────────────────────────────────────────────────────
#
# chunk_size=500: each chunk is ~500 characters.
# chunk_overlap=50: chunks share 50 characters with the next chunk
#   so context isn't lost at the boundary between chunks.
#
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)


# ── Loaders ────────────────────────────────────────────────────────────────

def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages  = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_url(url: str) -> str:
    resp = httpx.get(url, follow_redirects=True, timeout=15)
    resp.raise_for_status()
    text = resp.text
    # Basic HTML tag stripping — sufficient for article text extraction
    if "<html" in text.lower():
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return text


# ── Core ingestion logic ───────────────────────────────────────────────────

def ingest(source: str) -> None:
    # 1. Load raw text from source
    if source.startswith("http://") or source.startswith("https://"):
        print(f"Downloading: {source}")
        text        = _load_url(source)
        source_name = source
    else:
        path = Path(source)
        if not path.exists():
            print(f"Error: file not found — {source}")
            sys.exit(1)
        print(f"Loading: {path.name}")
        text        = _load_pdf(path) if path.suffix.lower() == ".pdf" else _load_text(path)
        source_name = path.name

    if not text.strip():
        print("Error: no text could be extracted from this source.")
        sys.exit(1)

    # 2. Split into chunks
    chunks = splitter.split_text(text)
    print(f"  → {len(chunks)} chunks created")

    # 3. Upsert into ChromaDB
    # upsert = add if new, update if chunk_id already exists.
    # This means re-ingesting the same file safely updates it in place.
    collection.upsert(
        documents=chunks,
        metadatas=[{"source": source_name}] * len(chunks),
        ids=[f"{source_name}_chunk_{i}" for i in range(len(chunks))],
    )

    print(f"  → Ingested into knowledge base")
    print(f"  → Knowledge base total: {collection.count()} chunks")


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ingest a document into the knowledge base")
    parser.add_argument("source", help="File path (.pdf / .txt / .md) or URL")
    args = parser.parse_args()
    ingest(args.source)


if __name__ == "__main__":
    main()
