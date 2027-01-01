from typing import TypedDict, Literal

from pydantic import BaseModel, Field
from langchain_core.documents import Document
from typing import Annotated
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class RAGState(TypedDict):

    question: str
    search_query: str

    route: Literal["direct", "retrieve"]

    candidates: list[Document]
    documents: list[Document]

    sufficient: bool
    missing_information: str

    attempts: int
    answer: str

    messages: Annotated[list[BaseMessage], add_messages]

    original_question: str

    citations: list[str]
    citations_valid: bool

    grounded: bool
    answer_relevant: bool
    verification_feedback: str


class RouteDecision(BaseModel):

    route: Literal["direct", "retrieve"]


class DocumentGrade(BaseModel):

    relevant: bool


class ContextGrade(BaseModel):

    sufficient: bool

    missing_information: str = Field(
        description=(
            "Information still needed to answer "
            "the question. Empty if sufficient."
        )
    )


class CitedAnswer(BaseModel):

    answer: str = Field(
        description="Answer with mandatory inline citations like [S1]."
    )

    citations: list[str] = Field(
        description="Source IDs cited in the answer"
    )


class AnswerVerification(BaseModel):

    grounded: bool

    relevant: bool

    feedback: str = Field(
        description="Unsupported claims or missing information"
    )