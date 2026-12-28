from typing import TypedDict, NotRequired
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command


class State(TypedDict):
    quotation: str
    approved: NotRequired[bool]
    status: NotRequired[str]


# def approval_node(state: State):

#     decision = interrupt({
#         "question": "Approve this quotation?",
#         "quotation": state["quotation"]
#     })

#     return {"approved": decision is True}


# alternative implementation using Command without using conditional edges:
from typing import Literal

def approval_node(state) -> Command[Literal["send", "cancel"]]:

    decision = interrupt({
        "question": "Approve this quotation?",
        "quotation": state["quotation"]
    })

    approved = decision is True

    return Command(
        update={"approved": approved},
        goto="send" if approved else "cancel"
    )


# def route_decision(state: State):
#     return "send" if state["approved"] else "cancel"


def send_quotation(state: State):
    return {"status": "Quotation sent successfully"}


def cancel_quotation(state: State):
    return {"status": "Quotation rejected"}



builder = StateGraph(State)

builder.add_node("approval", approval_node)
builder.add_node("send", send_quotation)
builder.add_node("cancel", cancel_quotation)

builder.add_edge(START, "approval")

# builder.add_conditional_edges(
#     "approval",
#     route_decision,
#     {
#         "send": "send",
#         "cancel": "cancel"
#     }
# )

builder.add_edge("send", END)
builder.add_edge("cancel", END)

graph = builder.compile(
    checkpointer=InMemorySaver()
)


config = {
    "configurable": {
        "thread_id": "quote_001"
    }
}

result = graph.invoke(
    {"quotation": "10 motors for Rs. 50,000"},
    config=config
)

print(result["__interrupt__"][0].value)

choice = input("Approve? (y/n): ").strip().lower()

result = graph.invoke(
    Command(resume=choice == "y"),
    config=config
)

print(result["status"])