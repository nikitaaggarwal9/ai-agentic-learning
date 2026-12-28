from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# Define the shared state
class State(TypedDict):
    number: int


# Define nodes
def add_five(state: State):
    return {"number": state["number"] + 5}


def multiply_two(state: State):
    return {"number": state["number"] * 2}


# Build the graph
builder = StateGraph(State)

builder.add_node("add", add_five)
builder.add_node("multiply", multiply_two)

# Define execution flow
builder.add_edge(START, "add")
builder.add_edge("add", "multiply")
builder.add_edge("multiply", END)

# Create executable graph
graph = builder.compile()

result = graph.invoke({"number": 10})

print(result)
