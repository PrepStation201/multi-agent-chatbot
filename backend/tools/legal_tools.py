"""Legal and contract semantic search tools (Location & People Truths)."""

from __future__ import annotations

from typing import Any

from backend.data_loaders import get_dataset, make_citation
from backend.vector_store import VectorStoreManager


class LegalToolkit:
    """RAG and structured lookups for location agreements and talent contracts."""

    def __init__(self, vector_manager: VectorStoreManager | None = None) -> None:
        self._legal = get_dataset("legal")
        self._contracts = get_dataset("contracts")
        self._vector = vector_manager or VectorStoreManager()

    def get_location_agreement(self, location_name: str) -> dict[str, Any]:
        needle = location_name.lower()
        matches = [
            r for r in self._legal if needle in r.get("location_name", "").lower()
        ]
        sources = [
            make_citation(r, "permitted_days", f"{r.get('permitted_days')}, {r.get('permitted_hours')}")
            for r in matches
        ]
        return {"agreements": matches, "sources": sources}

    def get_talent_contract(self, talent_name: str) -> dict[str, Any]:
        needle = talent_name.lower()
        matches = [
            r
            for c in self._contracts
            for r in [c]
            if needle in c.get("talent_name", "").lower()
            and "ADR" not in c.get("role", "")
        ]
        # Deduplicate principal photography contracts (exclude stand-ins)
        principal = [
            r for r in matches if "stand-in" not in r.get("talent_name", "").lower()
        ]
        rows = principal or matches
        sources = [
            make_citation(
                r,
                "max_work_hours_per_day",
                f"max_hours={r.get('max_work_hours_per_day')}, stunt={r.get('stunt_work_permitted')}",
            )
            for r in rows
        ]
        return {"contracts": rows, "sources": sources}

    def rag_search_legal(self, query: str, k: int = 5) -> dict[str, Any]:
        hits = self._vector.search(
            query, k=k, source_filter="legal_location_agreements.csv"
        )
        return {
            "results": hits,
            "sources": [{key: v for key, v in h.items() if key != "content"} for h in hits],
        }

    def rag_search_contracts(self, query: str, k: int = 5) -> dict[str, Any]:
        legal_hits = self._vector.search(
            query, k=k, source_filter="talent_contracts.csv"
        )
        return {
            "results": legal_hits,
            "sources": [{key: v for key, v in h.items() if key != "content"} for h in legal_hits],
        }

    def rag_search(self, query: str, k: int = 5) -> dict[str, Any]:
        """Combined semantic search over legal agreements and talent contracts."""
        legal = self.rag_search_legal(query, k=k)
        contracts = self.rag_search_contracts(query, k=k)
        combined = (legal.get("results") or []) + (contracts.get("results") or [])
        return {
            "results": combined[:k],
            "sources": (legal.get("sources") or []) + (contracts.get("sources") or [])[:k],
        }

    def check_location_day_permitted(
        self, location_name: str, shoot_date: str
    ) -> dict[str, Any]:
        """Check if shoot_date weekday is permitted for the location."""
        agreement_data = self.get_location_agreement(location_name)
        if not agreement_data["agreements"]:
            return {"permitted": None, "reason": "No agreement found", "sources": []}

        agreement = agreement_data["agreements"][0]
        permitted_days = agreement.get("permitted_days", "")
        weekday = __import__("datetime").datetime.strptime(shoot_date, "%Y-%m-%d").strftime("%a")
        day_map = {"Mon": "Mon", "Tue": "Tue", "Wed": "Wed", "Thu": "Thu", "Fri": "Fri", "Sat": "Sat", "Sun": "Sun"}
        day_abbr = day_map.get(weekday, weekday)

        permitted = True
        reason = ""
        if "Mon-Fri" in permitted_days and day_abbr in {"Sat", "Sun"}:
            permitted = False
            reason = f"{day_abbr} not in {permitted_days}"
        elif "Sat-Sun" in permitted_days and day_abbr not in {"Sat", "Sun"}:
            permitted = False
            reason = f"{day_abbr} not in {permitted_days}"

        source = make_citation(agreement, "permitted_days", reason or permitted_days)
        return {
            "location_name": location_name,
            "shoot_date": shoot_date,
            "weekday": day_abbr,
            "permitted_days": permitted_days,
            "permitted": permitted,
            "reason": reason,
            "sources": [source],
        }
