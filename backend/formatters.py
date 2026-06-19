"""Turn structured tool output into concise, human-readable text."""

from __future__ import annotations

import re
from typing import Any


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_scene(scene: dict[str, Any]) -> str:
    return (
        f"Scene {scene.get('scene_number')}: {scene.get('scene_description', '')} "
        f"at {scene.get('location_name')} on {scene.get('shoot_date') or 'TBD'} "
        f"({scene.get('call_time')}–{scene.get('estimated_wrap')}). "
        f"Cast: {scene.get('cast_required') or 'none'}."
    )


def format_single_result(result: dict[str, Any]) -> list[str]:
    """Format one tool result dict into readable bullet lines."""
    lines: list[str] = []

    if result.get("error"):
        lines.append(f"- Error: {result['error']}")
        return lines

    # --- Risk / location compliance (hours violations formatted in their own block) ---
    if "violations" in result and "scene_number" in result and "work_hours" not in result:
        sn = result.get("scene_number")
        loc = result.get("location", "")
        dt = result.get("shoot_date", "")
        if loc:
            lines.append(f"- Scene {sn} at {loc} on {dt}:")
        for v in result.get("violations", []):
            vtype = v.get("type", "issue").replace("_", " ")
            if vtype == "access window violation":
                detail = (
                    f"shoot {v.get('shoot_date')} after access ends {v.get('access_window_end')}"
                )
            elif vtype == "work hours violation":
                detail = (
                    f"{v.get('talent')}: {v.get('scheduled_hours')}h scheduled "
                    f"vs {v.get('max_hours')}h contract max"
                )
            else:
                detail = v.get("detail") or v.get("reason") or v.get("wrap") or ""
            if detail:
                lines.append(f"  • {vtype}: {detail}")

    # --- Talent conflicts ---
    if "conflicts" in result and "scene_number" in result:
        if result.get("has_conflict"):
            lines.append(f"- Cast conflicts on Scene {result.get('scene_number')}:")
            for c in result.get("conflicts", []):
                lines.append(f"  • {c.get('talent')}: unavailable or blacked out")
        elif result.get("cast"):
            lines.append(f"- Cast for Scene {result.get('scene_number')}: {', '.join(result['cast'])}")

    # --- Work hours ---
    if "work_hours" in result and "violations" in result:
        wh = result.get("work_hours")
        if wh:
            lines.append(f"- Scheduled work day: {wh} hours")
        for v in result.get("violations", []):
            lines.append(
                f"  • {v.get('talent')}: {v.get('scheduled_hours')}h scheduled "
                f"vs {v.get('max_hours')}h contract max"
            )

    # --- Upcoming talent conflicts ---
    if "talent_conflicts" in result:
        completed_scan = result.get("completed_scenes_scanned") is not None
        if result.get("conflict_count", 0) == 0:
            if completed_scan:
                lines.append("- No cast roster conflicts on completed scenes.")
            else:
                lines.append("- No cast roster conflicts on upcoming Scheduled/Hold scenes.")
        else:
            scope = "completed" if completed_scan else "upcoming"
            lines.append(
                f"- Cast conflicts on {scope} scenes ({result.get('conflict_count')} total):"
            )
            for talent, entries in result.get("talent_conflicts", {}).items():
                scenes = sorted(
                    {e.get("scene_number", "?") for e in entries},
                    key=lambda s: int(re.sub(r"[^0-9]", "", s) or 0),
                )
                dates = ", ".join(
                    sorted({e.get("shoot_date", "") for e in entries if e.get("shoot_date")})
                )
                scene_label = ", ".join(f"Scene {s}" for s in scenes)
                date_suffix = f" ({dates})" if dates else ""
                lines.append(f"  • {talent}: {scene_label}{date_suffix}")

    # --- Full risk scan ---
    if "violation_count" in result:
        lines.append(f"- Production-wide scan: {result.get('violation_count')} scene(s) with issues")
        for block in result.get("violations", [])[:5]:
            sn = block.get("scene_number", "?")
            issues = []
            for loc_v in block.get("location", []):
                issues.append(loc_v.get("type", "location issue"))
            if block.get("talent"):
                issues.append("talent conflict")
            if block.get("hours"):
                issues.append("hours violation")
            if issues:
                lines.append(f"  • Scene {sn}: {', '.join(issues)}")

    # --- Schedule ---
    scene_limit = 20 if result.get("count") else 3
    if result.get("count"):
        label = result.get("status") or result.get("scenes", [{}])[0].get("location_name", "matching")
        lines.append(f"- {result['count']} scene(s) found ({label}):")
    for scene in result.get("scenes", [])[:scene_limit]:
        lines.append(f"- {_fmt_scene(scene)}")

    if result.get("message"):
        lines.append(f"- {result['message']}")

    if result.get("total_shooting_days"):
        lines.append(f"- Total shooting days: {result['total_shooting_days']}")

    if result.get("has_conflict") and result.get("talent_name"):
        lines.append(f"- {result['talent_name']}: scheduling conflict detected")

    # --- Budget ---
    if "total_budgeted" in result:
        lines.append(
            f"- Budget: ${result['total_budgeted']:,.0f} planned, "
            f"${result.get('total_actual', 0):,.0f} actual"
        )
        if result.get("over_budget_departments"):
            lines.append(
                f"- Over budget: {', '.join(result['over_budget_departments'])}"
            )

    if "estimated_cost" in result:
        lines.append(
            f"- Overtime estimate for {result.get('talent_name')}: "
            f"${result['estimated_cost']:,.0f} ({result.get('extra_hours')} extra hours)"
        )

    if "affordable" in result:
        status = "Yes" if result["affordable"] else "No"
        lines.append(
            f"- Can contingency cover ${result.get('requested_amount', 0):,.0f}? {status} "
            f"(remaining: ${result.get('contingency_remaining', 0):,.0f})"
        )

    for line in result.get("rollups", [])[:3]:
        lines.append(
            f"- {line.get('description')}: "
            f"${float(line.get('budgeted_amount', 0) or 0):,.0f} budgeted"
        )

    if "contingency_remaining" in result and "contingency_budgeted" in result:
        lines.append(
            f"- Contingency remaining: ${result['contingency_remaining']:,.0f} "
            f"(budgeted ${result.get('contingency_budgeted', 0):,.0f}, "
            f"spent ${result.get('contingency_spent', 0):,.0f})"
        )
        for note in result.get("bond_status", []):
            lines.append(f"- Bond: {note}")

    if "bond_status" in result and "contingency_remaining" not in result:
        for note in result.get("bond_status", []):
            lines.append(f"- Bond: {note}")

    for row in result.get("over_budget_lines", []):
        dept = row.get("department", "")
        bud = _to_float(row.get("budgeted_amount")) or 0
        act = _to_float(row.get("actual_amount")) or 0
        over = act - bud
        lines.append(
            f"- {dept}: ${act:,.0f} actual vs ${bud:,.0f} budgeted "
            f"(OVER by ${over:,.0f})"
        )

    if result.get("is_over_budget") and result.get("department"):
        lines.append(
            f"- {result['department']} overrun: ${result.get('overrun_amount', 0):,.0f} "
            f"(budgeted ${result.get('budgeted_amount', 0):,.0f}, "
            f"actual ${result.get('actual_amount', 0):,.0f})"
        )

    for line in result.get("lines", [])[:4]:
        if line.get("line_type") in {"contingency", "bond_fee", "department_line"}:
            desc = line.get("description") or line.get("department")
            bud = line.get("budgeted_amount", "")
            act = line.get("actual_amount", "")
            if line.get("line_type") == "bond_fee" and (not act or act == "0"):
                act_label = "NOT PAID (actual $0)"
            else:
                act_label = f"${act}" if act else "pending"
            lines.append(f"- {desc}: budgeted ${bud}, actual {act_label}")

    # --- Legal ---
    for ag in result.get("agreements", [])[:2]:
        lines.append(
            f"- {ag.get('location_name')}: permitted {ag.get('permitted_days')} "
            f"{ag.get('permitted_hours')}. Status: {ag.get('status')}."
        )
        if ag.get("access_window_end"):
            lines.append(
                f"  • Access window: {ag.get('access_window_start', '?')} to "
                f"{ag.get('access_window_end')}"
            )
        if ag.get("noise_restrictions"):
            lines.append(f"  • Noise: {ag['noise_restrictions'][:100]}")
        if ag.get("notes"):
            lines.append(f"  • Notes: {ag['notes'][:120]}")

    if result.get("permitted") is False:
        lines.append(f"- Location day check FAILED: {result.get('reason')}")

    for con in result.get("contracts", [])[:2]:
        lines.append(
            f"- {con.get('talent_name')}: max {con.get('max_work_hours_per_day')}h/day, "
            f"stunt={con.get('stunt_work_permitted')}"
        )

    # --- RAG hits (top excerpts only) ---
    rag_hits = result.get("results")
    if isinstance(rag_hits, list) and rag_hits and "excerpt" in (rag_hits[0] or {}):
        seen: set[str] = set()
        for hit in rag_hits[:3]:
            excerpt = (hit.get("excerpt") or "")[:150]
            if excerpt and excerpt not in seen:
                seen.add(excerpt)
                doc = hit.get("document", "")
                rid = hit.get("row_id", "")
                lines.append(f"- [{doc} {rid}] {excerpt}")

    return lines


def format_tool_results(results: list[dict[str, Any]]) -> str:
    """Combine multiple tool results into a clean context block."""
    all_lines: list[str] = []
    for result in results:
        all_lines.extend(format_single_result(result))
    # Deduplicate while preserving order
    seen: set[str] = set()
    unique = []
    for line in all_lines:
        if line not in seen:
            seen.add(line)
            unique.append(line)
    return "\n".join(unique) if unique else "No matching production data found."


def format_agent_findings(agent_name: str, results: list[dict[str, Any]]) -> str:
    """Format one agent's tool results as a labeled section."""
    body = format_tool_results(results)
    if not body or body == "No matching production data found.":
        return ""
    return f"## {agent_name.upper()} AGENT\n{body}"


def format_all_agents(agent_responses: list[Any]) -> str:
    """Build clean multi-agent context for supervisor synthesis."""
    sections = []
    for resp in agent_responses:
        results = (resp.raw_data or {}).get("results", [])
        section = format_agent_findings(resp.agent_name, results)
        if section:
            sections.append(section)
    return "\n\n".join(sections) if sections else "No production data found."
