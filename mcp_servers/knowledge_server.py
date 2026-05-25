"""
knowledge_server.py — MCP Server for the vector knowledge base.

Exposes 3 tools to the agent:
  - add_document     : stores a text chunk in ChromaDB
  - search_documents : semantic search — returns the most relevant chunks
  - list_sources     : lists all documents currently in the knowledge base
"""

from pathlib import Path
from mcp.server.fastmcp import FastMCP
import chromadb
from chromadb.utils import embedding_functions

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── MCP server ─────────────────────────────────────────────────────────────
mcp = FastMCP("knowledge-server")

# ── ChromaDB setup ─────────────────────────────────────────────────────────
#
# PersistentClient: stores embeddings on disk (DATA_DIR).
# Documents survive server restarts.
client = chromadb.PersistentClient(path=str(DATA_DIR))

# DefaultEmbeddingFunction: uses all-MiniLM-L6-v2, runs locally — no API key needed.
ef = embedding_functions.DefaultEmbeddingFunction()

# hnsw:space=cosine: cosine similarity is better than euclidean for semantic search.
collection = client.get_or_create_collection(
    name="knowledge_base",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"},
)


# ── Tools ──────────────────────────────────────────────────────────────────

@mcp.tool()
def add_document(text: str, source: str, chunk_id: str) -> dict:
    """
    Add a text chunk to the knowledge base.
    text: the content to store.
    source: filename or URL this chunk came from (e.g. 'paper.pdf').
    chunk_id: unique id for this chunk (e.g. 'paper.pdf_chunk_3').
    """
    collection.add(
        documents=[text],
        metadatas=[{"source": source}],
        ids=[chunk_id],
    )
    return {"status": "added", "source": source, "chunk_id": chunk_id}


@mcp.tool()
def search_documents(query: str, n_results: int = 5) -> dict:
    """
    Search the knowledge base for chunks relevant to the query.
    Returns the most semantically similar chunks with relevance scores.
    n_results: how many chunks to return (1-20, default 5).
    """
    if not 1 <= n_results <= 20:
        n_results = 5

    total = collection.count()
    if total == 0:
        return {"results_found": 0, "chunks": [], "message": "Knowledge base is empty."}

    # Cannot request more results than documents exist
    actual_n = min(n_results, total)

    results = collection.query(
        query_texts=[query],
        n_results=actual_n,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "content": doc,
            "source": meta.get("source", "unknown"),
            # cosine distance (0=identical, 2=opposite) → similarity score (1=identical)
            "relevance_score": round(1 - dist, 3),
        })

    return {
        "query": query,
        "results_found": len(chunks),
        "chunks": chunks,
    }


@mcp.tool()
def list_sources() -> dict:
    """
    List all document sources in the knowledge base with their chunk counts.
    """
    total = collection.count()
    if total == 0:
        return {"total_chunks": 0, "sources": []}

    all_items = collection.get(include=["metadatas"])
    source_counts: dict[str, int] = {}
    for meta in all_items["metadatas"]:
        src = meta.get("source", "unknown")
        source_counts[src] = source_counts.get(src, 0) + 1

    return {
        "total_chunks": total,
        "sources": [
            {"source": src, "chunks": cnt}
            for src, cnt in sorted(source_counts.items())
        ],
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
