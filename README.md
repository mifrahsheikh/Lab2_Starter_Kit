# HCCDA-AI Lab 2 — Campus Mart Customer Assistant

## Student information

- **Name:** Mifrah Anis
- **Class:** HCCDA-AI Batch 2

## Overview

Campus Mart is a customer assistant built with Retrieval-Augmented Generation (RAG) and Model Context Protocol (MCP).

- `search_policy` retrieves relevant information from `data/store_policy.txt`.
- `check_stock` is an MCP tool served by `stock_server.py` and returns product size, stock quantity, availability, and price.
- The LangChain agent chooses the relevant tool(s), or gives the required refusal when the available sources do not contain the answer.

## Requirements

Use the course environment, or install:

```bash
pip install "langchain[mcp]" langchain-text-splitters fastmcp langchain-ollama langchain-google-genai
```

For the default Ollama configuration, install and start Ollama, then pull:

```bash
ollama pull nomic-embed-text:latest
ollama pull qwen3.5:4b
```

The default chat and embedding providers are both Ollama. To use Gemini for chat, change `CHAT_MODEL` and `CHAT_PROVIDER` near the top of `agent.py`, and set `GOOGLE_API_KEY` as an environment variable. Do not put API keys in source files.

## Run

Run commands from inside the `supermarket_agent` folder:

```bash
python stock_server.py
```

The command above tests the MCP server by itself; press `Ctrl+C` to stop it. The main agent launches the MCP server automatically, so then run:

```bash
python agent.py
```

The agent runs the five lab test questions and prints the tools used and the answer for each.

## Project files

```text
supermarket_agent/
├── agent.py
├── stock_server.py
├── data/
│   └── store_policy.txt
├── screenshots/
├── README.md
└── .gitignore
```

## Screenshots

Add screenshots showing the FastMCP server startup and all five question/answer outputs. Each answer screenshot must show the question, `Tools used:` line, and answer.
