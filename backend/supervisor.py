"""Supervisor router — analyzes queries and delegates to specialized agents."""

from __future__ import annotations

import re
from typing import Callable

from backend.agents import BudgetAgent, LegalAgent, RiskAgent, ScheduleAgent, _extract_talent_name
from backend.formatters import format_all_agents
from backend.llm_utils import route_with_llm, synthesize_answer, template_answer
from backend.models import AgentResponse, SourceCitation, SupervisorResponse
from backend.vector_store import VectorStoreManager

AGENT_DESCRIPTIONS = {
    "budget": "Budget rollups, department spend, contingency, bond fees, overtime cost estimates.",
    "schedule": "Shooting schedule, scene dates, locations, cast requirements, talent availability.",
    "legal": "Location agreements, permits, noise restrictions, talent contract rules and riders.",
    "risk": "Cross-reference violations — schedule vs legal compliance, talent conflicts, work-hour caps.",
}


class Supervisor:
    """Central router that delegates to one or more specialized agents."""

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self.vector_manager = vector_manager or VectorStoreManager()
        self._agents: dict[str, Callable[[str], AgentResponse]] = {
            "budget": BudgetAgent().run,
            "schedule": ScheduleAgent(self.vector_manager).run,
            "legal": LegalAgent(self.vector_manager).run,
            "risk": RiskAgent(self.vector_manager).run,
        }

    def route(self, query: str) -> tuple[list[str], str]:
        """
        Determine which agent(s) should handle the query.

        Returns (agent_names, routing_reason).
        """
        q = query.lower()

        # Rule-based routing first (reliable, no quota cost).
        # LLM routing is optional — only used if rule-based finds nothing.
        selected: set[str] = set()

        budget_kw = ("budget", "cost", "contingency", "bond", "afford", "overtime", "variance", "spend", "rollup", "$")
        schedule_kw = ("scene", "schedule", "shoot", "shooting day", "when", "date", "availability", "blackout", "calendar")
        legal_kw = ("legal", "permit", "agreement", "contract", "clause", "noise", "stunt", "intimacy", "governing", "location fee")
        risk_kw = ("risk", "conflict", "violation", "compliance", "cross-reference", "flag", "issue", "problem")

        if any(k in q for k in budget_kw):
            selected.add("budget")
        if any(k in q for k in schedule_kw):
            selected.add("schedule")
        if any(k in q for k in legal_kw):
            selected.add("legal")
        if any(k in q for k in risk_kw):
            selected.add("risk")

        # Compound queries needing multiple agents.
        if ("budget" in q or "afford" in q or "pay" in q) and ("overtime" in q or "stunt" in q or "scene" in q):
            selected.update({"budget", "schedule", "legal"})

        if re.search(r"scene\s*\d+", q) and any(k in q for k in risk_kw):
            selected.update({"schedule", "risk"})

        if re.search(r"scene\s*\d+", q) and any(
            k in q for k in ("permit", "legal", "allowed", "agreement", "contract", "access", "after")
        ):
            selected.update({"schedule", "legal", "risk"})

        if any(k in q for k in ("conflict", "who has", "who's")) and "upcoming" in q:
            selected.update({"risk"})

        # Talent contract / max hours — legal lookup only (not a production-wide risk scan).
        talent = _extract_talent_name(query)
        if talent and any(k in q for k in ("hour", "max", "contract", "stunt", "overtime", "rest period")):
            selected = {"legal"}

        # Cap agent fan-out — prefer focused routing
        if "contingency" in q and "bond" not in q:
            selected.discard("schedule")
            selected.discard("legal")
            selected.discard("risk")

        if any(k in q for k in ("who has", "who's", "schedule conflict")) and "conflict" in q:
            selected.discard("schedule")
            selected.discard("budget")
            selected.add("risk")

        if any(k in q for k in ("access end", "access window", "access ends", "permitted days", "permitted hours")):
            selected.discard("schedule")
            selected.add("legal")

        if any(k in q for k in ("over budget", "overbudget", "over-budget")):
            selected.discard("schedule")
            selected.discard("legal")
            selected.discard("risk")

        if "bond" in q and "contingency" not in q and "scene" not in q:
            selected.discard("schedule")
            selected.discard("legal")
            selected.discard("risk")

        if "tbd" in q:
            selected.discard("legal")
            selected.discard("risk")
            selected.add("schedule")

        if "completed" in q and "conflict" in q:
            selected.discard("schedule")
            selected.discard("budget")
            selected.add("risk")

        if not selected:
            llm_route = route_with_llm(query, AGENT_DESCRIPTIONS)
            valid_llm = [a for a in llm_route if a in self._agents]
            if valid_llm:
                return valid_llm, f"LLM routed to: {', '.join(valid_llm)}"
            selected.add("schedule")

        agents = list(selected)
        trace = f"Rule-based router selected: {', '.join(agents)}"
        return agents, trace

    def process(self, query: str) -> SupervisorResponse:
        """Route query, execute agents, and synthesize a unified grounded response."""
        agent_names, routing_reason = self.route(query)
        routing_trace = [f"Supervisor → {routing_reason}"]

        agent_responses: list[AgentResponse] = []
        all_sources: list[SourceCitation] = []

        for name in agent_names:
            routing_trace.append(f"Supervisor → Routed to {name.title()} Agent")
            response = self._agents[name](query)
            agent_responses.append(response)
            routing_trace.append(
                f"{name.title()} Agent → tools: {', '.join(response.tool_calls)}"
            )
            all_sources.extend(response.sources)

        # Deduplicate and cap sources (avoid 50+ RAG noise pills in UI).
        seen: set[tuple[str, str]] = set()
        unique_sources: list[SourceCitation] = []
        for src in all_sources:
            key = (src.row_id, src.attribute)
            if key not in seen:
                seen.add(key)
                unique_sources.append(src)
        MAX_SOURCES = 15
        if len(unique_sources) > MAX_SOURCES:
            unique_sources = unique_sources[:MAX_SOURCES]

        # Always synthesize one clean final answer from structured findings.
        clean_context = format_all_agents(agent_responses)
        final_answer = synthesize_answer(query, clean_context)
        if not final_answer or final_answer.startswith("**"):
            final_answer = template_answer(query, clean_context)

        thought_process = "\n".join(routing_trace)

        return SupervisorResponse(
            thought_process=thought_process,
            routing_trace=routing_trace,
            answer=final_answer,
            sources=unique_sources,
            agent_responses=agent_responses,
        )
