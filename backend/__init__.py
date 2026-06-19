"""TakeOne AI multi-agent production intelligence backend."""

from backend.models import AgentResponse, SourceCitation, SupervisorResponse

__all__ = [
    "AgentResponse",
    "SourceCitation",
    "SupervisorResponse",
    "TakeOneOrchestrator",
]


def __getattr__(name: str):
    if name == "TakeOneOrchestrator":
        from backend.orchestrator import TakeOneOrchestrator

        return TakeOneOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
