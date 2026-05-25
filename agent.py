"""
agent.py — Personal Research Assistant

An Agentic RAG agent that answers questions using the knowledge base
and falls back to Tavily web search when the knowledge base is insufficient.

Flow:
  user query
      ↓
  search_documents() → grade results
      ↓ (if results insufficient)
  search_documents() with refined query
      ↓ (if still not found)
  tavily_search() for web results
      ↓
  Synthesize answer with citations
"""

import sys
import asyncio
import argparse
from pathlib import Path

from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

from langchain_anthropic import ChatAnthropic
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage

# ── MCP server config ──────────────────────────────────────────────────────
KNOWLEDGE_SERVER = Path(__file__).parent / "mcp_servers" / "knowledge_server.py"

MCP_CONFIG = {
    "knowledge": {
        "command":   sys.executable,
        "args":      [str(KNOWLEDGE_SERVER)],
        "transport": "stdio",
    }
}

# ── System prompt ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a Personal Research Assistant with access to a knowledge base and web search.

## Tool priority — always follow this order:

1. **search_documents(query)** — search the local knowledge base FIRST.
   - If results have relevance_score > 0.6 and answer the question → use them.
   - If results are weak or missing → try once more with a refined query.
   - After 2 searches, if still insufficient → move to web search.

2. **tavily_search(query)** — use ONLY if the knowledge base has no relevant information.
   - Good for: current events, general knowledge, topics not in your documents.
   - Always prefer knowledge base results over web results when both are available.

## Synthesizing your answer:

- Clearly state which information comes from the knowledge base vs. the web.
- Always cite sources: filename for knowledge base, URL for web results.
- Do NOT make up information — if neither source has an answer, say so.

## Answer format:

- Direct answer first.
- Supporting evidence with inline citations.
- End with: **Sources:** list of all sources used, labeled (Knowledge Base) or (Web).
"""


# ── Core async agent ───────────────────────────────────────────────────────

async def _run_agent(query: str) -> str:
    llm    = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)
    client = MultiServerMCPClient(MCP_CONFIG)

    # MCP tools (knowledge base) + Tavily (web search) in one list
    mcp_tools   = await client.get_tools()
    web_search  = TavilySearch(max_results=5)
    tools       = mcp_tools + [web_search]

    print(f"  Tools: {[t.name for t in tools]}\n")

    agent  = create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)
    result = await agent.ainvoke({"messages": [HumanMessage(query)]})

    return result["messages"][-1].content


def run(query: str) -> str:
    print(f"\nQuestion: {query}\n")
    return asyncio.run(_run_agent(query))


# ── CLI ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Personal Research Assistant")
    parser.add_argument("--query", "-q", type=str, help="Your question")
    args = parser.parse_args()

    query = args.query
    if not query:
        print("Personal Research Assistant")
        print("─" * 40)
        print("Make sure you have ingested documents first:")
        print("  python ingest.py path/to/document.pdf\n")
        query = input("Your question: ").strip()

    if not query:
        print("No question provided.")
        return

    answer = run(query)
    print("\n" + "=" * 60)
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()
