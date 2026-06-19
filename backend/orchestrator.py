"""Top-level orchestrator for TakeOne AI backend."""

from __future__ import annotations

import json
import sys

from backend.quiet import configure_quiet_terminal

configure_quiet_terminal()

from backend.models import SupervisorResponse
from backend.supervisor import Supervisor
from backend.vector_store import VectorStoreManager, ingest_production_binders


class TakeOneOrchestrator:
    """Initializes vector store and exposes the supervisor pipeline."""

    def __init__(self, ingest_on_init: bool = True, force_reingest: bool = False) -> None:
        self.vector_manager = VectorStoreManager()
        if ingest_on_init:
            ingest_production_binders(force=force_reingest)
        self.supervisor = Supervisor(self.vector_manager)

    def ask(self, query: str) -> SupervisorResponse:
        return self.supervisor.process(query)

    def ask_dict(self, query: str) -> dict:
        return self.ask(query).to_dict()


def print_clean_response(question: str, result: SupervisorResponse) -> None:
    """Print a readable CLI response (not raw JSON)."""
    width = 64
    print()
    print("=" * width)
    print("  TAKEONE AI — Harbor Lights Production Assistant")
    print("=" * width)
    print(f"\nQuestion:\n  {question}\n")
    print("-" * width)
    print("Answer:")
    print("-" * width)
    for line in result.answer.splitlines():
        print(f"  {line}")
    print()
    print("-" * width)
    print("Routing trace:")
    print("-" * width)
    for step in result.routing_trace:
        print(f"  {step.replace(chr(0x2192), '->')}")
    print()
    print("-" * width)
    print(f"Traceable sources ({len(result.sources)}):")
    print("-" * width)
    for i, src in enumerate(result.sources[:6], start=1):
        excerpt = src.excerpt[:100] + ("..." if len(src.excerpt) > 100 else "")
        print(f"  {i}. {src.document}  [{src.row_id}]  ({src.attribute})")
        print(f"     {excerpt}")
    if len(result.sources) > 6:
        print(f"  ... and {len(result.sources) - 6} more sources")
    print()
    print("=" * width)


if __name__ == "__main__":
    orchestrator = TakeOneOrchestrator()
    question = sys.argv[1] if len(sys.argv) > 1 else "What risks exist for Scene 47?"
    result = orchestrator.ask(question)

    # --json flag dumps full structured response for debugging
    if "--json" in sys.argv:
        sys.argv.remove("--json")
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print_clean_response(question, result)
