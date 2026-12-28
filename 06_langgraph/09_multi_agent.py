from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain.messages import AIMessage
from langgraph.types import RetryPolicy
from langgraph.errors import GraphRecursionError



load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0
)

@tool
def get_refund_policy() -> str:
    """Retrieve the refund policy."""
    return "Refunds are allowed within 7 days."


@tool
def get_troubleshooting_steps() -> str:
    """Retrieve basic troubleshooting instructions."""
    return "Restart the device and check connections."


billing_agent = create_agent(
    model=model,
    tools=[get_refund_policy],
    system_prompt="You are a billing specialist."
)

technical_agent = create_agent(
    model=model,
    tools=[get_troubleshooting_steps],
    system_prompt="You are a technical support specialist."
)


class State(MessagesState):
    next_agent: str


class Route(BaseModel):
    next_agent: Literal["billing", "technical", "finish"]


router = model.with_structured_output(Route)


def supervisor(state: State):

    decision = router.invoke([
        {
            "role": "system",
            "content": (
                "You supervise billing and technical agents. "
                "Delegate unresolved customer requests. "
                "If the request has been resolved, choose finish."
            )
        },
        *state["messages"]
    ])

    return {"next_agent": decision.next_agent}


def billing_node(state: State):

    result = billing_agent.invoke({
        "messages": state["messages"]
    })

    return {
        "messages": [
            AIMessage(
                content=result["messages"][-1].content,
                name="billing"
            )
        ]
    }


def technical_node(state: State):

    result = technical_agent.invoke({
        "messages": state["messages"]
    })

    return {
        "messages": [
            AIMessage(
                content=result["messages"][-1].content,
                name="technical"
            )
        ]
    }


def route_agent(state: State):
    return state["next_agent"]


builder = StateGraph(State)

builder.add_node("supervisor", supervisor, retry_policy=RetryPolicy(max_retries=3))
builder.add_node("billing", billing_node)
builder.add_node("technical", technical_node)

builder.add_edge(START, "supervisor")

builder.add_conditional_edges(
    "supervisor",
    route_agent,
    {
        "billing": "billing",
        "technical": "technical",
        "finish": END
    }
)

builder.add_edge("billing", "supervisor")
builder.add_edge("technical", "supervisor")

graph = builder.compile()

# result = graph.invoke(
#     {
#         "messages": [
#             {
#                 "role": "user",
#                 "content": "My laptop isn't working. "
#                            "Can I also get a refund?"
#             }
#         ]
#     },
#     config={"recursion_limit": 15}
# )

try:
    result = graph.invoke(
        {"messages": [
            {
                "role": "user",
                "content": "My laptop isn't working. "
                           "Can I also get a refund?"
            }
        ]},
        config={"recursion_limit": 15}
    )

except GraphRecursionError:
    print("Maximum execution steps reached.")



print(result["messages"][-1].content)