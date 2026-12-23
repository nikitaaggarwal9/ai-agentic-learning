"""Parts 6–10 revision. Run: python 06_langchain_tools_agents_revision.py 6
Choose 6, 7, 8, 9 or 10. Requires GROQ_API_KEY in .env.
Install: pip install -U langchain langchain-groq python-dotenv
"""
import asyncio
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware, ToolCallLimitMiddleware, PIIMiddleware,
)
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
model = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# Part 6: @tool exposes a Python function and its schema to the model.
@tool
def check_stock(product: str) -> int:
    """Check available stock for a product."""
    return {"laptop": 12, "phone": 20, "tablet": 5}.get(product.lower(), 0)

@tool
def get_price(product: str) -> int:
    """Get product price in INR."""
    return {"laptop": 50000, "phone": 20000, "tablet": 15000}.get(product.lower(), 0)

TOOLS = [check_stock, get_price]
registry = {t.name: t for t in TOOLS}

def message(text):
    return {"messages": [{"role": "user", "content": text}]}


def part6():
    # bind_tools lets the model request tools; Python still executes them.
    response = model.bind_tools(TOOLS).invoke("Check laptop stock.")
    print(response.content)
    for call in response.tool_calls:
        print(call)
        print(registry[call["name"]].invoke(call["args"]))


def part7():
    # create_agent manages the model/tool loop and returns the final state.
    agent = create_agent(model, tools=TOOLS)
    result = agent.invoke(message("What is the laptop stock and price?"))
    print(result["messages"][-1].content)


def part8():
    # A checkpointer saves conversation state; thread_id identifies a conversation.
    # InMemorySaver is temporary: memory disappears when the process exits.
    agent = create_agent(model, tools=TOOLS, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "revision-1"}}
    for prompt in ["My name is Alex.", "What is my name?"]:
        result = agent.invoke(message(prompt), config=config)
        print(result["messages"][-1].content)


async def async_examples():
    # ainvoke returns a complete response; await lets other async tasks progress.
    response = await model.ainvoke("Explain Python in one sentence.")
    print(response.content)
    # gather runs independent async calls concurrently; results retain input order.
    results = await asyncio.gather(model.ainvoke("What is AI?"), model.ainvoke("What is RAG?"))
    for result in results:
        print(result.content)
    # astream is async token/chunk streaming; abatch is async batch execution.
    async for chunk in model.astream("Define an API briefly."):
        print(chunk.content, end="", flush=True)
    print()
    for result in await model.abatch(["Define AI.", "Define ML."], config={"max_concurrency": 2}):
        print(result.content)


def part9():
    # Streaming shows chunks as generated; it need not reduce total latency.
    # for chunk in model.stream("Explain Python briefly."):
    #     print(chunk.content, end="", flush=True)
    #     print('-------')
    # print()

    asyncio.run(async_examples())

    # # Batch handles multiple inputs; concurrency limits simultaneous calls, not total calls.
    # for result in model.batch(["Define Python.", "Define Java.", "Define SQL."], config={"max_concurrency": 2}):
    #     print("------")
    #     print(result.content)

    # # Agent updates show completed workflow steps, not just text chunks.
    # agent = create_agent(model, tools=TOOLS)
    # for update in agent.stream(message("Check laptop stock."), stream_mode="updates"):
    #     print("******* New Update *******")
    #     print(update)


def part10():
    # Middleware adds logic around agent execution; guardrails enforce constraints.
    agent = create_agent(model, tools=TOOLS, middleware=[
        ModelCallLimitMiddleware(run_limit=5),  # Maximum model calls per invocation.
        ToolCallLimitMiddleware(run_limit=4),   # Maximum tool calls per invocation.
        PIIMiddleware("email", strategy="redact", apply_to_input=True),  # Hide emails before model input.
    ])
    result = agent.invoke(message("My email is alex@example.com. Check laptop stock."))
    # print(result["messages"][-1].content)
    for msg in result["messages"]:
        print(type(msg).__name__, ":", msg.content)
    # Tracing records execution; evals measure quality (not implemented here).
    # Optional LangSmith .env settings: LANGSMITH_TRACING=true, LANGSMITH_API_KEY,
    # LANGSMITH_PROJECT=langchain-revision. Use synthetic data; traces may contain PII.
    # Never commit .env to GitHub.


if __name__ == "__main__":
    parts = {"6": part6, "7": part7, "8": part8, "9": part9, "10": part10}
    choice = sys.argv[1] if len(sys.argv) > 1 else "6"
    if choice not in parts:
        raise SystemExit("Choose a part: 6, 7, 8, 9 or 10")
    parts[choice]()
