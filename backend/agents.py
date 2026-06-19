"""Four specialized TakeOne AI agents with tool-based RAG and structured grounding."""

from __future__ import annotations

import re
from typing import Any

from backend.config import USE_LLM_FOR_AGENTS
from backend.formatters import format_tool_results
from backend.llm_utils import synthesize_answer
from backend.models import AgentResponse, SourceCitation


def _agent_answer(query: str, context: str) -> str:
    """Agents use readable formatted context; LLM only when explicitly enabled."""
    if USE_LLM_FOR_AGENTS:
        return synthesize_answer(query, context)
    return context
from backend.tools import BudgetToolkit, LegalToolkit, RiskToolkit, ScheduleToolkit
from backend.vector_store import VectorStoreManager


def _to_citations(raw_sources: list[dict[str, Any]]) -> list[SourceCitation]:
    seen: set[tuple[str, str]] = set()
    citations: list[SourceCitation] = []
    for s in raw_sources:
        key = (s.get("row_id", ""), s.get("attribute", ""))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            SourceCitation(
                document=s.get("document", s.get("source_file", "")),
                row_id=str(s.get("row_id", "")),
                row_index=int(s.get("row_index", -1)),
                attribute=s.get("attribute", ""),
                excerpt=s.get("excerpt", "")[:500],
            )
        )
    return citations


def _format_context(tool_results: list[dict[str, Any]]) -> str:
    return format_tool_results(tool_results)


class BudgetAgent:
    """Money Truth — quantitative rollups, contingency, and overtime estimates."""

    name = "budget"

    def __init__(self) -> None:
        self.tools = BudgetToolkit()

    def run(self, query: str) -> AgentResponse:
        q = query.lower()
        tool_calls: list[str] = []
        results: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        thought_parts: list[str] = ["Budget Agent activated."]

        if any(w in q for w in ("rollup", "top sheet", "top-sheet", "total", "grand")):
            tool_calls.append("get_rollups")
            data = self.tools.get_rollups()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Fetched top-sheet rollups.")

        if any(w in q for w in ("over budget", "overbudget", "over-budget")):
            tool_calls.append("get_over_budget_lines")
            data = self.tools.get_over_budget_lines()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Listed departments over budget.")

        if "contingency" in q:
            tool_calls.append("get_contingency_summary")
            data = self.tools.get_contingency_summary()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Computed contingency remaining.")

        if "bond" in q and "contingency" not in q:
            tool_calls.append("get_bond_status")
            data = self.tools.get_bond_status()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Retrieved completion bond payment status.")

        if any(w in q for w in ("overtime", "over time", "extra hours")):
            talent = _extract_talent_name(query) or "Maya Chen"
            hours = _extract_hours(query) or 4.0
            tool_calls.append("estimate_overtime_cost")
            data = self.tools.estimate_overtime_cost(talent, hours)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Estimated overtime for {talent} ({hours}h).")

        if any(w in q for w in ("afford", "cover", "pay for", "budget for", "overrun")):
            amount = _extract_amount(query)
            if amount is None and any(w in q for w in ("location", "locations", "overrun")):
                loc_data = self.tools.get_department_variance("Locations")
                if loc_data.get("is_over_budget"):
                    amount = loc_data.get("overrun_amount", 0)
                    results.append(loc_data)
                    sources.extend(loc_data.get("sources", []))
            if amount is None:
                amount = 50000
            tool_calls.append("check_affordability")
            data = self.tools.check_affordability(amount)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Checked contingency affordability for ${amount:,.0f}.")

        dept = _extract_department(query)
        if (
            "over budget" not in q
            and "overrun" not in q
            and "contingency" not in q
            and (dept or any(w in q for w in ("locations", "camera", "cast", "post")))
        ):
            tool_calls.append("get_department_lines")
            data = self.tools.get_department_lines(dept)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Queried department lines{f' for {dept}' if dept else ''}.")

        if not tool_calls:
            tool_calls.append("calculate_totals")
            data = self.tools.calculate_totals()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Defaulted to overall budget totals.")

        context = _format_context(results)
        answer = _agent_answer(query, context)
        return AgentResponse(
            agent_name=self.name,
            thought_process=" → ".join(thought_parts),
            answer=answer,
            sources=_to_citations(sources),
            tool_calls=tool_calls,
            raw_data={"results": results},
        )


class ScheduleAgent:
    """Calendar & Coverage Truths — scene dates and availability."""

    name = "schedule"

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self.tools = ScheduleToolkit(vector_manager)

    def run(self, query: str) -> AgentResponse:
        q = query.lower()
        tool_calls: list[str] = []
        results: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        thought_parts: list[str] = ["Schedule Agent activated."]

        scene = _extract_scene_number(query)
        talent = _extract_talent_name(query)
        if scene:
            tool_calls.append("get_scene")
            data = self.tools.get_scene(scene)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Looked up Scene {scene}.")

            if talent and any(w in q for w in ("available", "availability", "conflict", "blackout")):
                cast = []
                if data.get("scenes"):
                    cast = [
                        c.strip()
                        for c in (data["scenes"][0].get("cast_required") or "").split(",")
                        if c.strip()
                    ]
                if talent not in cast:
                    results.append({
                        "talent_name": talent,
                        "scene_number": scene,
                        "in_cast": False,
                        "message": f"{talent} is not listed in Scene {scene} cast ({', '.join(cast) or 'none'}).",
                    })
                    thought_parts.append(f"{talent} is not in Scene {scene} cast list.")
                else:
                    avail = self.tools.check_talent_availability(
                        talent, data["scenes"][0].get("shoot_date")
                    )
                    results.append(avail)
                    sources.extend(avail.get("sources", []))
                    thought_parts.append(f"Checked availability for {talent} on Scene {scene}.")
            elif any(w in q for w in ("available", "availability", "conflict", "blackout", "allowed")):
                tool_calls.append("check_scene_cast_conflicts")
                conflict_data = self.tools.check_scene_cast_conflicts(scene)
                results.append(conflict_data)
                sources.extend(conflict_data.get("sources", []))
                thought_parts.append("Cross-checked cast availability for scene.")

        shoot_date = _extract_date(query)
        if shoot_date:
            tool_calls.append("get_scenes_by_date")
            data = self.tools.get_scenes_by_date(shoot_date)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Retrieved scenes for {shoot_date}.")

        location = _extract_location(query)
        location_meta_query = any(
            w in q for w in ("access end", "access window", "permitted days", "permitted hours", "agreement")
        )
        if location and not location_meta_query:
            tool_calls.append("get_scenes_by_location")
            data = self.tools.get_scenes_by_location(location)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Filtered scenes at {location}.")

        if "tbd" in q:
            tool_calls.append("get_scenes_by_status")
            data = self.tools.get_scenes_by_status("TBD")
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Listed scenes with TBD status.")

        if any(w in q for w in ("shooting day", "how many days", "total days")):
            tool_calls.append("get_shooting_day_count")
            data = self.tools.get_shooting_day_count()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Counted unique shooting days.")

        if talent and any(w in q for w in ("available", "availability", "roster", "blackout")) and not scene:
            tool_calls.append("check_talent_availability")
            data = self.tools.check_talent_availability(talent, shoot_date)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Checked availability for {talent}.")

        if any(w in q for w in ("search", "find", "note", "equipment", "stunt")):
            tool_calls.append("rag_search")
            data = self.tools.rag_search(query)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Ran semantic RAG over schedule and roster.")

        if not tool_calls:
            if not any(w in q for w in ("conflict", "who has", "who's")):
                tool_calls.append("get_shooting_day_count")
                data = self.tools.get_shooting_day_count()
                results.append(data)
                sources.extend(data.get("sources", []))
                thought_parts.append("Defaulted to shooting day summary.")

        context = _format_context(results)
        answer = _agent_answer(query, context)
        return AgentResponse(
            agent_name=self.name,
            thought_process=" → ".join(thought_parts),
            answer=answer,
            sources=_to_citations(sources),
            tool_calls=tool_calls,
            raw_data={"results": results},
        )


class LegalAgent:
    """Location & People Truths — permits, clauses, and contract rules."""

    name = "legal"

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self.tools = LegalToolkit(vector_manager)

    def run(self, query: str) -> AgentResponse:
        q = query.lower()
        tool_calls: list[str] = []
        results: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        thought_parts: list[str] = ["Legal Agent activated."]

        location = _extract_location(query)
        if location:
            tool_calls.append("get_location_agreement")
            data = self.tools.get_location_agreement(location)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Retrieved agreement for {location}.")

            shoot_date = _extract_date(query)
            if shoot_date:
                tool_calls.append("check_location_day_permitted")
                day_data = self.tools.check_location_day_permitted(location, shoot_date)
                results.append(day_data)
                sources.extend(day_data.get("sources", []))
                thought_parts.append("Checked permitted days for shoot date.")

        talent = _extract_talent_name(query)
        if talent and any(
            w in q for w in ("hour", "contract", "stunt", "overtime", "rule", "permit", "max")
        ):
            tool_calls.append("get_talent_contract")
            data = self.tools.get_talent_contract(talent)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append(f"Retrieved contract rules for {talent}.")

        scene = _extract_scene_number(query)
        if scene and any(w in q for w in ("allowed", "permit", "access", "after")):
            sched = ScheduleToolkit(self.tools._vector)
            scene_rows = sched.get_scene(scene).get("scenes", [])
            if scene_rows:
                location = _extract_location(query) or scene_rows[0].get("location_name", "")
                shoot_date = scene_rows[0].get("shoot_date", "")
                if location and shoot_date:
                    tool_calls.append("check_location_day_permitted")
                    day_data = self.tools.check_location_day_permitted(location, shoot_date)
                    results.append(day_data)
                    sources.extend(day_data.get("sources", []))
                    agreement = self.tools.get_location_agreement(location)
                    results.append(agreement)
                    sources.extend(agreement.get("sources", []))
                    access_end = ""
                    if agreement.get("agreements"):
                        access_end = agreement["agreements"][0].get("access_window_end", "")
                    if access_end and shoot_date > access_end:
                        results.append({
                            "scene_number": scene,
                            "location": location,
                            "shoot_date": shoot_date,
                            "violations": [{
                                "type": "access_window_violation",
                                "shoot_date": shoot_date,
                                "access_window_end": access_end,
                            }],
                            "has_violation": True,
                        })
                    thought_parts.append(
                        f"Checked location access for Scene {scene} at {location} on {shoot_date}."
                    )

        has_structured = any(
            r.get("agreements") or r.get("contracts")
            for r in results
            if isinstance(r, dict)
        )
        needs_rag = any(
            w in q for w in ("clause", "governing", "rider", "intimacy")
        ) or (any(w in q for w in ("permit", "noise", "agreement", "legal")) and not has_structured)

        if talent and any(w in q for w in ("stunt", "permit")) and any(
            r.get("contracts") for r in results if isinstance(r, dict)
        ):
            needs_rag = False

        if needs_rag:
            tool_calls.append("rag_search")
            data = self.tools.rag_search(query)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Ran semantic RAG over legal and contract binders.")

        if not tool_calls:
            tool_calls.append("rag_search")
            data = self.tools.rag_search(query)
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Defaulted to semantic legal search.")

        context = _format_context(results)
        answer = _agent_answer(query, context)
        return AgentResponse(
            agent_name=self.name,
            thought_process=" → ".join(thought_parts),
            answer=answer,
            sources=_to_citations(sources),
            tool_calls=tool_calls,
            raw_data={"results": results},
        )


class RiskAgent:
    """Composite cross-reference agent — timeline vs compliance violations."""

    name = "risk"

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        schedule = ScheduleToolkit(vector_manager)
        legal = LegalToolkit(vector_manager)
        self.tools = RiskToolkit(schedule, legal)

    def run(self, query: str) -> AgentResponse:
        q = query.lower()
        tool_calls: list[str] = []
        results: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        thought_parts: list[str] = [
            "Risk Agent activated — cross-referencing Schedule and Legal tools."
        ]

        scene = _extract_scene_number(query)
        talent_conflict_query = any(
            w in q for w in ("who has", "who's", "schedule conflict", "cast conflict")
        ) and "conflict" in q

        if scene:
            tool_calls.extend([
                "detect_location_compliance",
                "detect_talent_conflicts",
                "detect_hours_violations",
            ])
            loc = self.tools.detect_location_compliance(scene)
            talent = self.tools.detect_talent_conflicts(scene)
            hours = self.tools.detect_hours_violations(scene)
            results.extend([loc, talent, hours])
            for r in (loc, talent, hours):
                sources.extend(r.get("sources", []))
            thought_parts.append(f"Ran full cross-reference for Scene {scene}.")
        elif talent_conflict_query:
            tool_calls.append("upcoming_talent_conflicts")
            data = self.tools.upcoming_talent_conflicts()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Scanned upcoming scenes for cast roster conflicts.")
        elif "completed" in q and "conflict" in q:
            tool_calls.append("completed_talent_conflicts")
            data = self.tools.completed_talent_conflicts()
            results.append(data)
            sources.extend(data.get("sources", []))
            thought_parts.append("Scanned completed scenes for cast roster conflicts.")
        elif any(
            w in q
            for w in ("risk", "violation", "compliance", "cross-reference", "flag", "issue", "problem")
        ):
            upcoming = "upcoming" in q
            tool_calls.append("full_risk_scan")
            data = self.tools.full_risk_scan(upcoming_only=upcoming)
            results.append(data)
            sources.extend(data.get("sources", []))
            label = "upcoming Scheduled/Hold" if upcoming else "all"
            thought_parts.append(f"Ran production-wide risk scan ({label} scenes).")
        else:
            thought_parts.append("No scene-specific or production-wide risk scan required.")

        context = _format_context(results)
        answer = _agent_answer(query, context)
        return AgentResponse(
            agent_name=self.name,
            thought_process=" → ".join(thought_parts),
            answer=answer,
            sources=_to_citations(sources),
            tool_calls=tool_calls,
            raw_data={"results": results},
        )


# ---------------------------------------------------------------------------
# Query parsing helpers
# ---------------------------------------------------------------------------

def _extract_scene_number(query: str) -> str | None:
    patterns = [
        r"scene\s*#?\s*(\d+[a-zA-Z]?)",
        r"sc\.?\s*(\d+[a-zA-Z]?)",
    ]
    for pat in patterns:
        m = re.search(pat, query, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _extract_date(query: str) -> str | None:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", query)
    return m.group(1) if m else None


def _extract_talent_name(query: str) -> str | None:
    known = [
        "Maya Chen",
        "James Okafor",
        "Lena Voss",
        "Rico Delgado",
        "Patricia Ng",
    ]
    q = query
    for name in known:
        if name.lower() in q.lower():
            return name
    return None


def _extract_location(query: str) -> str | None:
    known = [
        "Pier 9 Warehouse",
        "Pier 9",
        "Cliffside Inn",
        "Downtown Courthouse",
        "Harbor Promenade",
        "Harbor Authority Building",
        "Old Ferry Terminal",
    ]
    q = query.lower()
    for loc in known:
        if loc.lower() in q:
            return "Pier 9 Warehouse" if loc.lower() == "pier 9" else loc
    return None


def _extract_department(query: str) -> str | None:
    depts = ["Locations", "Camera", "Cast", "Post", "Art", "Sound", "Stunts"]
    q = query.lower()
    for d in depts:
        if d.lower() in q:
            return d
    return None


def _extract_hours(query: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:extra\s+)?hours?", query, re.IGNORECASE)
    return float(m.group(1)) if m else None


def _extract_amount(query: str) -> float | None:
    m = re.search(r"\$?\s*([\d,]+(?:\.\d+)?)\s*(?:k|thousand)?", query, re.IGNORECASE)
    if m:
        val = float(m.group(1).replace(",", ""))
        if "k" in query.lower() or "thousand" in query.lower():
            val *= 1000
        return val
    return None
