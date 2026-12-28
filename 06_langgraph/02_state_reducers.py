from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
import operator


class State(TypedDict):
    score: int
    logs: Annotated[list[str], operator.add]


def node_a(state: State):
    return {
        "score": 10,
        "logs": ["Node A executed"]
    }


def node_b(state: State):
    return {
        "score": 20,
        "logs": ["Node B executed"]
    }


builder = StateGraph(State)

builder.add_node("a", node_a)
builder.add_node("b", node_b)

builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("b", END)

graph = builder.compile()

result = graph.invoke({
    "score": 0,
    "logs": []
})

print(result)
