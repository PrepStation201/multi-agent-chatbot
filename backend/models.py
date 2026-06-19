"""Pydantic models for grounded agent responses."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    """Traceable grounding for a factual claim."""

    document: str = Field(description="Source CSV filename")
    row_id: str = Field(description="Primary key in the source row (e.g. SCH-019)")
    row_index: int = Field(description="0-based data row index excluding header")
    attribute: str = Field(description="Column or section name")
    excerpt: str = Field(description="Relevant text snippet from the source")


class AgentResponse(BaseModel):
    """Standardized output from a specialized agent."""

    agent_name: str
    thought_process: str
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    tool_calls: list[str] = Field(default_factory=list)
    raw_data: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class SupervisorResponse(BaseModel):
    """Aggregated response from the multi-agent supervisor."""

    thought_process: str
    routing_trace: list[str] = Field(default_factory=list)
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    agent_responses: list[AgentResponse] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
