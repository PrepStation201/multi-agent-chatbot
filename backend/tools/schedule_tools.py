"""Structured schedule and availability tools (Calendar & Coverage Truths)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from backend.data_loaders import get_dataset, make_citation
from backend.vector_store import VectorStoreManager


def _parse_time(t: str) -> datetime | None:
    try:
        return datetime.strptime(t.strip(), "%H:%M")
    except (ValueError, AttributeError):
        return None


def _work_hours(call: str, wrap: str) -> float | None:
    start, end = _parse_time(call), _parse_time(wrap)
    if not start or not end:
        return None
    delta = end - start
    if delta.total_seconds() < 0:
        delta += timedelta(days=1)
    return round(delta.total_seconds() / 3600, 1)


def _parse_blackouts(blackout_str: str) -> list[str]:
    dates: list[str] = []
    for part in (blackout_str or "").split(";"):
        part = part.strip()
        if not part:
            continue
        if " to " in part:
            start = part.split(" to ")[0].strip()
            dates.append(start)
        else:
            dates.append(part)
    return dates


class ScheduleToolkit:
    """Scene lookups and availability cross-checks."""

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self._schedule = get_dataset("schedule")
        self._roster = get_dataset("roster")
        self._vector = vector_manager or VectorStoreManager()

    def get_scene(self, scene_number: str) -> dict[str, Any]:
        matches = [
            r
            for r in self._schedule
            if str(r.get("scene_number", "")).lower() == str(scene_number).lower()
        ]
        sources = [make_citation(r, "scene_description", r.get("scene_description", "")) for r in matches]
        return {"scenes": matches, "sources": sources}

    def get_scenes_by_date(self, shoot_date: str) -> dict[str, Any]:
        matches = [r for r in self._schedule if r.get("shoot_date") == shoot_date]
        sources = [make_citation(r, "shoot_date", f"Scene {r.get('scene_number')} at {r.get('location_name')}") for r in matches]
        return {"scenes": matches, "sources": sources}

    def get_scenes_by_location(self, location_name: str) -> dict[str, Any]:
        needle = location_name.lower()
        matches = [
            r for r in self._schedule if needle in r.get("location_name", "").lower()
        ]
        sources = [make_citation(r, "location_name", r.get("scene_description", "")) for r in matches]
        return {"scenes": matches, "sources": sources, "count": len(matches)}

    def get_scenes_by_status(self, status: str) -> dict[str, Any]:
        matches = [
            r
            for r in self._schedule
            if r.get("status", "").lower() == status.lower()
        ]
        sources = [
            make_citation(r, "status", f"Scene {r.get('scene_number')}: {r.get('scene_description', '')}")
            for r in matches
        ]
        return {"scenes": matches, "sources": sources, "count": len(matches), "status": status}

    def get_shooting_day_count(self) -> dict[str, Any]:
        dates = {
            r.get("shoot_date")
            for r in self._schedule
            if (r.get("shoot_date") or "").strip()
        }
        sources = [
            make_citation(self._schedule[0], "shoot_date", f"{len(dates)} unique shoot dates")
        ]
        return {"total_shooting_days": len(dates), "dates": sorted(dates), "sources": sources}

    def _best_roster_entry(
        self, matches: list[dict[str, Any]], shoot_date: str | None
    ) -> dict[str, Any] | None:
        """Pick the roster row whose window covers the shoot date (avoids duplicate-entry false positives)."""
        if not matches:
            return None
        if shoot_date:
            covering = [
                r
                for r in matches
                if (not r.get("available_from") or shoot_date >= r.get("available_from", ""))
                and (not r.get("available_to") or shoot_date <= r.get("available_to", ""))
            ]
            if covering:
                priority = {"Lead": 0, "Supporting": 1, "Day Player": 2}
                covering.sort(
                    key=lambda r: priority.get(r.get("priority_attachment", ""), 9)
                )
                return covering[0]
        priority = {"Lead": 0, "Supporting": 1, "Day Player": 2}
        matches_sorted = sorted(
            matches, key=lambda r: priority.get(r.get("priority_attachment", ""), 9)
        )
        return matches_sorted[0]

    def check_talent_availability(
        self, talent_name: str, shoot_date: str | None = None
    ) -> dict[str, Any]:
        needle = talent_name.lower()
        matches = [
            r
            for r in self._roster
            if needle in r.get("talent_name", "").lower()
            and "stand-in" not in r.get("talent_name", "").lower()
        ]
        conflicts: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []

        row = self._best_roster_entry(matches, shoot_date)
        if not row:
            return {
                "talent_name": talent_name,
                "roster_entries": matches,
                "conflicts": [],
                "has_conflict": False,
                "sources": [],
            }

        sources.append(make_citation(row, "available_from", row.get("notes", "")))
        avail_from = row.get("available_from", "")
        avail_to = row.get("available_to", "")
        blackouts = _parse_blackouts(row.get("blackout_dates", ""))

        if shoot_date:
            if avail_from and shoot_date < avail_from:
                conflicts.append({"type": "before_availability", "date": shoot_date, "row": row})
            if avail_to and shoot_date > avail_to:
                conflicts.append({"type": "after_availability", "date": shoot_date, "row": row})
            if shoot_date in blackouts:
                conflicts.append({"type": "blackout", "date": shoot_date, "row": row})

        return {
            "talent_name": talent_name,
            "roster_entries": [row],
            "conflicts": conflicts,
            "has_conflict": len(conflicts) > 0,
            "sources": sources,
        }

    def check_scene_cast_conflicts(self, scene_number: str) -> dict[str, Any]:
        scene_data = self.get_scene(scene_number)
        scenes = scene_data["scenes"]
        if not scenes:
            return {"error": f"Scene {scene_number} not found", "sources": []}

        scene = scenes[0]
        shoot_date = scene.get("shoot_date", "")
        cast = [
            c.strip()
            for c in (scene.get("cast_required") or "").split(",")
            if c.strip()
        ]
        all_conflicts: list[dict[str, Any]] = []
        sources = list(scene_data["sources"])

        for talent in cast:
            avail = self.check_talent_availability(talent, shoot_date or None)
            if avail["has_conflict"]:
                all_conflicts.append({"talent": talent, "details": avail["conflicts"]})
            sources.extend(avail["sources"])

        return {
            "scene_number": scene_number,
            "shoot_date": shoot_date,
            "cast": cast,
            "conflicts": all_conflicts,
            "has_conflict": len(all_conflicts) > 0,
            "sources": sources,
        }

    def get_work_hours_for_scene(self, scene_number: str) -> dict[str, Any]:
        scene_data = self.get_scene(scene_number)
        if not scene_data["scenes"]:
            return {"error": f"Scene {scene_number} not found", "sources": []}
        scene = scene_data["scenes"][0]
        hours = _work_hours(scene.get("call_time", ""), scene.get("estimated_wrap", ""))
        source = make_citation(
            scene,
            "call_time",
            f"{scene.get('call_time')}–{scene.get('estimated_wrap')} = {hours}h",
        )
        return {
            "scene_number": scene_number,
            "work_hours": hours,
            "call_time": scene.get("call_time"),
            "estimated_wrap": scene.get("estimated_wrap"),
            "sources": [source],
        }

    def rag_search(
        self, query: str, k: int = 5
    ) -> dict[str, Any]:
        """Semantic search over schedule and roster text."""
        schedule_hits = self._vector.search(
            query, k=k, source_filter="shooting_schedule.csv"
        )
        roster_hits = self._vector.search(
            query, k=k, source_filter="talent_availability_roster.csv"
        )
        combined = schedule_hits + roster_hits
        return {
            "results": combined[:k],
            "sources": [
                {key: v for key, v in hit.items() if key != "content"}
                for hit in combined[:k]
            ],
        }
