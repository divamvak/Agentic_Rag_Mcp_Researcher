#!/bin/bash

# 1. Activate virtual environment
source .venv/bin/activate

# 2. Ingest the ReAct paper (already downloaded)
python ingest.py react_paper.pdf

# 3. Ask a question answered from the knowledge base
python agent.py -q "What is the ReAct method and how does it work?"

# 4. Ask a question that falls back to Tavily web search
python agent.py -q "What is LangGraph?"

# 5. Interactive mode
# python agent.py
