"""Campus Mart assistant: one RAG tool + one MCP tool + a grounded agent.

Run from this folder:  python agent.py
"""
import asyncio
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain.mcp import MCPAdapter
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

HERE = Path(__file__).resolve().parent

# ---- Models: use the same ones as your course project --------------------
# Ollama (local):  ollama pull qwen3.5:4b and ollama pull nomic-embed-text
# Gemini (cloud):  CHAT_PROVIDER = "google_genai", set GOOGLE_API_KEY
CHAT_MODEL = "qwen3.5:4b"
CHAT_PROVIDER = "ollama"
EMBED_MODEL = "nomic-embed-text:latest"
EMBED_PROVIDER = "ollama"

# ---- Step 2: RAG over the store policy -----------------------------------
text = (HERE / "data" / "store_policy.txt").read_text(encoding="utf-8")

# TODO 1: split the policy into 300-character chunks with 50-character overlap.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)
chunks = splitter.split_text(text)

# TODO 2: embed chunks and keep them in an in-memory vector store.
embeddings = init_embeddings(model=EMBED_MODEL, provider=EMBED_PROVIDER)
store = InMemoryVectorStore.from_texts(chunks, embeddings)


@tool
def search_policy(query: str) -> str:
    """Search the Campus Mart store policy: opening hours, returns, refunds,
    home delivery and fees, payment methods, loyalty points, damaged products.
    Use this for store-policy questions, not product stock or prices.
    """
    # TODO 3: return the three most similar policy chunks.
    docs = store.similarity_search(query, k=3)
    return "\n---\n".join(doc.page_content for doc in docs)


# ---- Step 4: the agent -----------------------------------------------------
SYSTEM_PROMPT = """
You are Campus Mart's customer assistant.

TOOL SELECTION:

1. For store policy questions, ALWAYS call search_policy.

2. For product stock, availability or prices,
   ALWAYS call check_stock.

3. If a question requires both policy and stock information,
   call BOTH tools.

ANSWERING RULES:

4. Use only information returned by the tools.

5. Follow the policy text exactly.
   Never reverse or change a policy rule.

6. IMPORTANT:
   Opened food items CANNOT be returned.
   Never say opened food items can be returned.

7. When answering stock questions, ALWAYS include:
   - Product name
   - Availability
   - Quantity
   - Price
   - Product size

8. If stock quantity is zero, clearly say the
   product is out of stock, but still provide its price.

9. Never invent information.

10. If the tools cannot answer the question,
    respond EXACTLY:

    I don't know. Please ask at the customer counter.

11. Never include the refusal sentence when
    the tools provide a valid answer.

12. Keep answers concise and accurate.
"""

QUESTIONS = [
    "Can I return an opened packet of biscuits?",
    "Is rice in stock, and what is its price?",
    "My order is Rs. 2,500. Is home delivery free?",
    "Is milk available, and can I pay with JazzCash?",
    "Who is the owner of Campus Mart?",
]


async def ask(agent, question: str) -> None:
    result = await agent.ainvoke({"messages": [HumanMessage(question)]})
    tools_used = [
        call["name"]
        for message in result["messages"]
        if isinstance(message, AIMessage)
        for call in message.tool_calls
    ]
    # Keep the output format required by the lab (including the literal 'none').
    print(f"\nQ: {question}")
    print(f"Tools used: {tools_used or 'none'}")
    print(f"A: {result['messages'][-1].text}")


async def main() -> None:
    # TODO 6: launch the MCP server, discover its tool, and give the agent both tools.
    async with MCPAdapter(HERE / "stock_server.py") as mcp:
        mcp_tools = await mcp.list_tools()
        agent = create_agent(
            model=init_chat_model(CHAT_MODEL, model_provider=CHAT_PROVIDER),
            tools=[search_policy, *mcp_tools],
            system_prompt=SYSTEM_PROMPT,
        )

        for question in QUESTIONS:
            await ask(agent, question)


if __name__ == "__main__":
    asyncio.run(main())
