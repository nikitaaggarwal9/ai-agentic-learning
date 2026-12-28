from typing import TypedDict, Literal, NotRequired
from pydantic import BaseModel, ConfigDict
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0
)


class State(TypedDict):
    query: str
    category: NotRequired[str]
    response: NotRequired[str]


class Classification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["billing", "technical", "general"]


classifier = model.with_structured_output(
    Classification,
    method="json_schema"
)


def classify(state: State):
    result = classifier.invoke([
        {
            "role": "system",
            "content": (
                "Classify customer queries into "
                "billing, technical or general."
            )
        },
        {
            "role": "user",
            "content": state["query"]
        }
    ])

    return {"category": result.category}


def route_query(state: State):
    return state["category"]


def billing_node(state: State):
    return {"response": "Connected to billing support."}


def technical_node(state: State):
    return {"response": "Connected to technical support."}


def general_node(state: State):
    return {"response": "Connected to general support."}


builder = StateGraph(State)

builder.add_node("classify", classify)
builder.add_node("billing", billing_node)
builder.add_node("technical", technical_node)
builder.add_node("general", general_node)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_query,
    {
        "billing": "billing",
        "technical": "technical",
        "general": "general"
    }
)

builder.add_edge("billing", END)
builder.add_edge("technical", END)
builder.add_edge("general", END)

graph = builder.compile()

result = graph.invoke({
    "query": "I was charged twice."
})

print(result)
