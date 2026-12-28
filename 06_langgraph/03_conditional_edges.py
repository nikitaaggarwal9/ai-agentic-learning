from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    query: str
    category: str
    response: str


def classify(state: State):
    if "payment" in state["query"].lower():
        return {"category": "billing"}

    return {"category": "technical"}


def route_query(state: State):
    return state["category"]


def billing_node(state: State):
    return {"response": "Connected to billing support."}


def technical_node(state: State):
    return {"response": "Connected to technical support."}


builder = StateGraph(State)

builder.add_node("classify", classify)
builder.add_node("billing", billing_node)
builder.add_node("technical", technical_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_query,
    {
        "billing": "billing",
        "technical": "technical"
    }
)

builder.add_edge("billing", END)
builder.add_edge("technical", END)

graph = builder.compile()

# result = graph.invoke({
#     "query": "My payment failed"
# })

# print(result)


# Our previously compiled graph becomes a subgraph
pricing_graph = graph

parent = StateGraph(State)

parent.add_node("pricing_workflow", pricing_graph)

parent.add_edge(START, "pricing_workflow")
parent.add_edge("pricing_workflow", END)

main_graph = parent.compile()

print(main_graph.invoke({"product": "motor"}))