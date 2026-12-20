from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TicketClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["billing", "shipping", "other"]
    priority: int = Field(ge=1, le=5)
