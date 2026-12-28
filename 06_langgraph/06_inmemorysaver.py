from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.messages import SystemMessage, HumanMessage

from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0
)


@tool
def check_stock(product: str) -> int:
    """Check available stock for a product."""
    inventory = {"laptop": 12, "phone": 25}
    return inventory.get(product.lower(), 0)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers."""
    return a * b


tools = [check_stock, multiply]

# Describes the tools to the model; ToolNode executes requested calls.
model_with_tools = model.bind_tools(tools)


def call_model(state: MessagesState):
    response = model_with_tools.invoke([
        SystemMessage(content="Use tools when needed. Use singular product names: laptop or phone."),
        *state["messages"]  # Unpack the conversation into this list.
    ])

    # MessagesState accumulates messages instead of replacing the history.
    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

# Route to tools if the model requests them; otherwise finish the graph.
builder.add_conditional_edges("agent", tools_condition)

# Let the model read tool results and decide what to do next.
builder.add_edge("tools", "agent")

checkpointer = InMemorySaver()

graph = builder.compile(
    checkpointer=checkpointer
)

config = {
    "configurable": {
        "thread_id": "user_1"
    }
}

result = graph.invoke(
    {"messages": [HumanMessage(content="My name is Alex.")]},
    config=config
)

print(result["messages"][-1].content)

result = graph.invoke(
    {"messages": [HumanMessage(content="What is my name?")]},
    config=config
)


print(result["messages"][-1].content)


snapshot = graph.get_state(config)

# print(snapshot.values)
# print(snapshot.next)
# print(snapshot.config)

# for message in snapshot.values["messages"]:
    # print(message.type, message.content)
