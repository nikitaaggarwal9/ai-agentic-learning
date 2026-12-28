from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
import operator


class State(TypedDict):
    products: list[str]
    results: Annotated[list[str], operator.add]


class WorkerState(TypedDict):
    product: str


def distribute_work(state: State):
    if not state["products"]:
        return END

    return [
        Send("worker", {"product": product})
        for product in state["products"]
    ]


def worker(state: WorkerState):
    product = state["product"]

    return {"results": [f"{product} processed"]}


builder = StateGraph(State)

builder.add_node("worker", worker)

builder.add_conditional_edges(
    START,
    distribute_work
)

builder.add_edge("worker", END)

graph = builder.compile()

result = graph.invoke({
    "products": ["motor", "cable", "switch"],
    "results": []
})

print(result)