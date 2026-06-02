# Personal Research Assistant

An **Agentic RAG** assistant that answers your questions from a local knowledge base
of your own documents, and automatically falls back to **web search** when the
knowledge base doesn't have the answer.

It is built as a **ReAct agent** (LangGraph) that talks to a custom **MCP server**
exposing a ChromaDB vector store, plus Tavily for live web search.

---

## How it works

```
                        user query
                            │
                            ▼
            ┌───────────────────────────────┐
            │   ReAct Agent (LangGraph)      │
            │   model: claude-haiku-4-5      │
            └───────────────────────────────┘
                  │                   │
   search_documents()            tavily_search()
   (MCP / ChromaDB)              (web fallback)
                  │                   │
                  └────────┬──────────┘
                           ▼
                 synthesized answer
                 with cited sources
```

1. The agent **always searches the local knowledge base first** (`search_documents`).
2. If results are weak, it refines the query and searches once more.
3. If the knowledge base still can't answer, it falls back to **Tavily web search**.
4. The final answer cites every source, labeled **(Knowledge Base)** or **(Web)**.

---

## Project structure

| File | Purpose |
|------|---------|
| `agent.py` | The ReAct agent + CLI. Wires the MCP knowledge tools + Tavily into one toolset. |
| `ingest.py` | Loads a PDF / text file / URL, splits it into chunks, and stores them in ChromaDB. |
| `mcp_servers/knowledge_server.py` | MCP server exposing `search_documents`, `add_document`, `list_sources`. |
| `data/` | Persistent ChromaDB vector store (git-ignored). |
| `run.sh` | End-to-end demo: ingest the ReAct paper and ask two questions. |
| `requirements.txt` | Python dependencies. |

---

## Setup

```bash
# 1. Create & activate a virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Environment variables

Create a `.env` file in the project root:

```dotenv
ANTHROPIC_API_KEY=your-anthropic-key
TAVILY_API_KEY=your-tavily-key

# Optional — LangSmith tracing/monitoring
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-langsmith-key
LANGCHAIN_PROJECT=personal-research-assistant
```

| Variable | Required | Used for |
|----------|----------|----------|
| `ANTHROPIC_API_KEY` | ✅ | The Claude model that drives the agent. |
| `TAVILY_API_KEY` | ✅ | Web-search fallback. |
| `LANGCHAIN_*` | optional | LangSmith tracing / monitoring of agent runs. |

> Embeddings run **locally** via `all-MiniLM-L6-v2` (ChromaDB's default), so no
> separate embedding API key is needed.

---

## Usage

### 1. Ingest documents

```bash
python ingest.py react_paper.pdf          # a PDF
python ingest.py notes.txt                # a text/markdown file
python ingest.py https://example.com/post # a web page
```

Re-ingesting the same source is safe — chunks are **upserted** (updated in place),
not duplicated.

### 2. Ask questions

```bash
# One-shot
python agent.py -q "What is the ReAct method and how does it work?"

# Interactive
python agent.py
```

### 3. Quick demo

```bash
./run.sh
```

This activates the venv, ingests the bundled `react_paper.pdf`, then asks one
question answered from the knowledge base and one that falls back to web search.

---

## The MCP knowledge server

`mcp_servers/knowledge_server.py` runs over **stdio** and exposes three tools:

| Tool | Description |
|------|-------------|
| `search_documents(query, n_results=5)` | Semantic search; returns the most relevant chunks with a `relevance_score` (1 = identical, derived from cosine distance). |
| `add_document(text, source, chunk_id)` | Store a single text chunk in the vector store. |
| `list_sources()` | List every document in the knowledge base with its chunk count. |

Both `ingest.py` and the MCP server point to the **same `data/` directory** and the
same `knowledge_base` collection, so ingested documents are immediately searchable
by the agent.

---

## Tech stack

- **LangGraph** — `create_react_agent` for the reasoning/acting loop
- **LangChain** — Anthropic chat model + Tavily search tool
- **MCP** (`mcp` / `langchain-mcp-adapters`) — custom knowledge-base server
- **ChromaDB** — local persistent vector store (cosine similarity)
- **Claude Haiku 4.5** — the agent model
- **LangSmith** *(optional)* — tracing & monitoring
