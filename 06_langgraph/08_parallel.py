from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    product: str
    stock: int
    price: int
    shipping: int
    total: int


def check_stock(state: State):
    return {"stock": 12}


def get_price(state: State):
    return {"price": 5000}


def get_shipping(state: State):
    return {"shipping": 200}


def calculate_total(state: State):
    return {"total": state["price"] + state["shipping"]}


builder = StateGraph(State)

builder.add_node("stock", check_stock)
builder.add_node("price", get_price)
builder.add_node("shipping", get_shipping)
builder.add_node("calculate", calculate_total)

# Fan-out
builder.add_edge(START, "stock")
builder.add_edge(START, "price")
builder.add_edge(START, "shipping")

# Fan-in
builder.add_edge(
    ["stock", "price", "shipping"],
    "calculate"
)

builder.add_edge("calculate", END)

graph = builder.compile()

print(graph.invoke({"product": "motor"}))