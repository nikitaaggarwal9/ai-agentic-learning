from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.messages import SystemMessage

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import RetryPolicy
from tools import tools

load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0
)

model_with_tools = model.bind_tools(
    tools,
    parallel_tool_calls=False
)

SYSTEM_PROMPT = """
You are a customer support agent.

- Use tools for order facts and refund policy; do not invent results.
- Refunds here are simulated. Report success only when the refund tool confirms it.
"""


def call_model(state: MessagesState):

    response = model_with_tools.invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        *state["messages"]
    ])

    return {"messages": [response]}


builder = StateGraph(MessagesState)

# Retry eligible model failures; this is not a retry of the entire conversation.
builder.add_node(
    "agent",
    call_model,
    retry_policy=RetryPolicy(
        max_attempts=3,
        initial_interval=1.0,
        backoff_factor=2.0
    )
)


# Tools execute requests; their results return to the model.
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

def build_graph(checkpointer):
    return builder.compile(
        checkpointer=checkpointer
    )
