"""Composite risk detection — cross-references Calendar, Location, and People truths."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from backend.data_loaders import get_dataset, make_citation
from backend.tools.legal_tools import LegalToolkit
from backend.tools.schedule_tools import ScheduleToolkit, _work_hours


class RiskToolkit:
    """Flags timeline vs compliance violations across production binders."""

    def __init__(
        self,
        schedule_toolkit: ScheduleToolkit | None = None,
        legal_toolkit: LegalToolkit | None = None,
    ) -> None:
        self._schedule = schedule_toolkit or ScheduleToolkit()
        self._legal = legal_toolkit or LegalToolkit()
        self._schedule_rows = get_dataset("schedule")
        self._contracts = get_dataset("contracts")

    def _contract_for_talent(self, talent_name: str) -> dict[str, Any] | None:
        needle = talent_name.lower()
        for row in self._contracts:
            if needle in row.get("talent_name", "").lower() and "stand-in" not in row.get("talent_name", "").lower():
                if "ADR" not in row.get("role", ""):
                    return row
        return None

    def detect_location_compliance(self, scene_number: str) -> dict[str, Any]:
        """Cross-reference schedule shoot date/location against legal agreements."""
        scene_data = self._schedule.get_scene(scene_number)
        if not scene_data["scenes"]:
            return {"violations": [], "sources": [], "error": "Scene not found"}

        scene = scene_data["scenes"][0]
        location = scene.get("location_name", "")
        shoot_date = scene.get("shoot_date", "")
        violations: list[dict[str, Any]] = []
        sources = list(scene_data["sources"])

        if not shoot_date:
            violations.append({"type": "missing_shoot_date", "scene": scene_number})
            return {"violations": violations, "sources": sources}

        day_check = self._legal.check_location_day_permitted(location, shoot_date)
        sources.extend(day_check.get("sources", []))
        if day_check.get("permitted") is False:
            violations.append({
                "type": "permitted_days_violation",
                "scene": scene_number,
                "detail": day_check.get("reason"),
            })

        agreement_data = self._legal.get_location_agreement(location)
        if agreement_data["agreements"]:
            agreement = agreement_data["agreements"][0]
            sources.append(make_citation(agreement, "access_window_end", agreement.get("notes", "")))

            access_end = agreement.get("access_window_end", "")
            if access_end and shoot_date > access_end:
                violations.append({
                    "type": "access_window_violation",
                    "scene": scene_number,
                    "shoot_date": shoot_date,
                    "access_window_end": access_end,
                })

            permitted_hours = agreement.get("permitted_hours", "")
            wrap = scene.get("estimated_wrap", "")
            if permitted_hours and "18:00" in permitted_hours and wrap:
                wrap_time = datetime.strptime(wrap, "%H:%M")
                if wrap_time > datetime.strptime("18:00", "%H:%M"):
                    violations.append({
                        "type": "noise_curfew_violation",
                        "scene": scene_number,
                        "wrap": wrap,
                        "permitted_hours": permitted_hours,
                    })
                    sources.append(make_citation(agreement, "noise_restrictions", agreement.get("noise_restrictions", "")))

        return {
            "scene_number": scene_number,
            "location": location,
            "shoot_date": shoot_date,
            "violations": violations,
            "has_violation": len(violations) > 0,
            "sources": sources,
        }

    def detect_talent_conflicts(self, scene_number: str) -> dict[str, Any]:
        """Cross-reference scene cast against availability roster."""
        return self._schedule.check_scene_cast_conflicts(scene_number)

    def detect_hours_violations(self, scene_number: str) -> dict[str, Any]:
        """Cross-reference scene work hours against talent contract caps."""
        scene_data = self._schedule.get_scene(scene_number)
        if not scene_data["scenes"]:
            return {"violations": [], "sources": []}

        scene = scene_data["scenes"][0]
        hours = _work_hours(scene.get("call_time", ""), scene.get("estimated_wrap", ""))
        cast = [
            c.strip()
            for c in (scene.get("cast_required") or "").split(",")
            if c.strip()
        ]
        violations: list[dict[str, Any]] = []
        sources = list(scene_data["sources"])

        for talent in cast:
            contract = self._contract_for_talent(talent)
            if not contract:
                continue
            max_hours = int(contract.get("max_work_hours_per_day") or 0)
            if hours and max_hours and hours > max_hours:
                violations.append({
                    "type": "work_hours_violation",
                    "talent": talent,
                    "scheduled_hours": hours,
                    "max_hours": max_hours,
                })
                sources.append(make_citation(contract, "max_work_hours_per_day", contract.get("notes", "")))

        return {
            "scene_number": scene_number,
            "work_hours": hours,
            "violations": violations,
            "has_violation": len(violations) > 0,
            "sources": sources,
        }

    def full_risk_scan(
        self,
        scene_number: str | None = None,
        upcoming_only: bool = False,
    ) -> dict[str, Any]:
        """Run all cross-reference checks for one scene or entire schedule."""
        if scene_number:
            scenes = [str(scene_number)]
        elif upcoming_only:
            scenes = [
                r.get("scene_number", "")
                for r in self._schedule_rows
                if r.get("scene_number")
                and r.get("status") in {"Scheduled", "Hold", "TBD"}
                and (r.get("shoot_date") or "").strip()
            ]
        else:
            scenes = [
                r.get("scene_number", "")
                for r in self._schedule_rows
                if r.get("scene_number")
            ]

        all_violations: list[dict[str, Any]] = []
        all_sources: list[dict[str, Any]] = []

        for sn in scenes:
            loc = self.detect_location_compliance(sn)
            talent = self.detect_talent_conflicts(sn)
            hours = self.detect_hours_violations(sn)

            for result in (loc, talent, hours):
                all_sources.extend(result.get("sources", []))
                if result.get("has_violation") or result.get("has_conflict"):
                    all_violations.append({
                        "scene_number": sn,
                        "location": loc.get("violations", []),
                        "talent": talent.get("conflicts", []),
                        "hours": hours.get("violations", []),
                    })

        # Deduplicate sources by row_id + attribute
        seen = set()
        unique_sources = []
        for s in all_sources:
            key = (s.get("row_id"), s.get("attribute"))
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        return {
            "scenes_scanned": len(scenes),
            "violation_count": len(all_violations),
            "violations": all_violations,
            "sources": unique_sources,
        }

    def upcoming_talent_conflicts(self) -> dict[str, Any]:
        """List cast roster conflicts for upcoming Scheduled/Hold/TBD scenes only."""
        scenes = [
            r.get("scene_number", "")
            for r in self._schedule_rows
            if r.get("scene_number")
            and r.get("status") in {"Scheduled", "Hold", "TBD"}
            and (r.get("shoot_date") or "").strip()
        ]

        by_talent: dict[str, list[dict[str, Any]]] = {}
        flat_conflicts: list[dict[str, Any]] = []
        all_sources: list[dict[str, Any]] = []

        for sn in scenes:
            talent = self.detect_talent_conflicts(sn)
            all_sources.extend(talent.get("sources", []))
            if not talent.get("has_conflict"):
                continue
            shoot_date = talent.get("shoot_date", "")
            for conflict in talent.get("conflicts", []):
                name = conflict.get("talent", "")
                entry = {
                    "talent": name,
                    "scene_number": sn,
                    "shoot_date": shoot_date,
                    "details": conflict.get("details", []),
                }
                flat_conflicts.append(entry)
                by_talent.setdefault(name, []).append(entry)

        seen: set[tuple[str, str]] = set()
        unique_sources: list[dict[str, Any]] = []
        for s in all_sources:
            key = (s.get("row_id"), s.get("attribute"))
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        return {
            "upcoming_scenes_scanned": len(scenes),
            "conflict_count": len(flat_conflicts),
            "talent_conflicts": by_talent,
            "conflicts": flat_conflicts,
            "sources": unique_sources,
        }

    def completed_talent_conflicts(self) -> dict[str, Any]:
        """List cast roster conflicts on Completed scenes only."""
        scenes = [
            r.get("scene_number", "")
            for r in self._schedule_rows
            if r.get("scene_number")
            and r.get("status") == "Completed"
            and (r.get("shoot_date") or "").strip()
        ]

        by_talent: dict[str, list[dict[str, Any]]] = {}
        flat_conflicts: list[dict[str, Any]] = []
        all_sources: list[dict[str, Any]] = []

        for sn in scenes:
            talent = self.detect_talent_conflicts(sn)
            all_sources.extend(talent.get("sources", []))
            if not talent.get("has_conflict"):
                continue
            shoot_date = talent.get("shoot_date", "")
            for conflict in talent.get("conflicts", []):
                name = conflict.get("talent", "")
                entry = {
                    "talent": name,
                    "scene_number": sn,
                    "shoot_date": shoot_date,
                    "details": conflict.get("details", []),
                }
                flat_conflicts.append(entry)
                by_talent.setdefault(name, []).append(entry)

        seen: set[tuple[str, str]] = set()
        unique_sources: list[dict[str, Any]] = []
        for s in all_sources:
            key = (s.get("row_id"), s.get("attribute"))
            if key not in seen:
                seen.add(key)
                unique_sources.append(s)

        return {
            "completed_scenes_scanned": len(scenes),
            "conflict_count": len(flat_conflicts),
            "talent_conflicts": by_talent,
            "conflicts": flat_conflicts,
            "sources": unique_sources,
        }
