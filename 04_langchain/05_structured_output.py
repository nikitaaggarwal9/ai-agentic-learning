# Structured Outputs with Pydantic (Ticket Sorter)
from typing import Literal
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field, ConfigDict

load_dotenv()


model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1
)

# Structured output: an LLM response following a predefined schema.
class TicketClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["billing", "shipping", "other"]
    priority: int = Field(ge=1, le=5)


# with_structured_output: integrates the schema, parsing and validation.
# Creating this wrapper does not make an API call.
structured_model = model.with_structured_output(
    TicketClassification,
    method="json_schema",
    strict=True
)


# invoke makes the LLM call and returns a Pydantic object on success.
result = structured_model.invoke(
    "Classify this support ticket: I was charged twice."
)

print(result)
print(result.category)  # Access fields directly; no .content needed.
print(result.model_dump())  # Convert the Pydantic object to a dictionary.


# Earlier Groq SDK approach (manual steps):
# 1. TicketClassification.model_json_schema() -> response_format schema.
# 2. raw = response.choices[0].message.content
# 3. result = TicketClassification.model_validate_json(raw)
# LangChain handles these responsibilities through its model wrapper.