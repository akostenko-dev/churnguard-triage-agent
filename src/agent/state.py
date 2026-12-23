from typing import Literal, TypedDict
from pydantic import BaseModel, Field
from src.schemas.models import (
    ChurnScoreResult,
    ParsedTicket,
    RetrievedChunk,
    TicketRequest,
)


# Intermediate schema populated by the LLM during response generation
class DraftReply(BaseModel):
    retention_offer: str | None = Field(
        default=None,
        description="Exact retention discount or billing credit from policy, or null if none applies.",
    )
    final_response: str = Field(
        description="Polite, clear customer support reply strictly grounded in the retrieved policies."
    )


# Shared state passed between LangGraph nodes
class TriageState(TypedDict, total=False):
    request: TicketRequest
    churn: ChurnScoreResult
    sources: list[RetrievedChunk]
    route: Literal["auto_reply", "vip_escalation", "clarification_needed", "human_review"]
    parsed: ParsedTicket
    draft: DraftReply
    grounded: bool
    trace: list[str]