"""Quantitative budget analysis tools (Money Truth)."""

from __future__ import annotations

from typing import Any

from backend.data_loaders import get_dataset, make_citation


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class BudgetToolkit:
    """Direct CSV computations for budget rollups and contingency."""

    def __init__(self) -> None:
        self._rows = get_dataset("budget")

    def get_department_lines(
        self, department: str | None = None
    ) -> dict[str, Any]:
        lines = [
            r
            for r in self._rows
            if r.get("line_type") == "department_line"
            and (department is None or r.get("department", "").lower() == department.lower())
        ]
        sources = [
            make_citation(r, "description", f"{r.get('description')}: budgeted={r.get('budgeted_amount')}, actual={r.get('actual_amount')}")
            for r in lines
        ]
        return {"lines": lines, "sources": sources, "count": len(lines)}

    def get_rollups(self) -> dict[str, Any]:
        rollups = [r for r in self._rows if r.get("line_type") == "top_sheet_rollup"]
        sources = [make_citation(r, "description", r.get("description", "")) for r in rollups]
        return {"rollups": rollups, "sources": sources}

    def get_contingency_and_bond(self) -> dict[str, Any]:
        special = [
            r for r in self._rows if r.get("line_type") in {"contingency", "bond_fee"}
        ]
        sources = [make_citation(r, "line_type", r.get("description", "")) for r in special]
        return {"lines": special, "sources": sources}

    def get_contingency_summary(self) -> dict[str, Any]:
        """Explicit contingency remaining — avoids LLM misreading bond fee lines."""
        row = next((r for r in self._rows if r.get("line_type") == "contingency"), None)
        if not row:
            return {"error": "No contingency line", "sources": []}
        budgeted = _to_float(row.get("budgeted_amount")) or 0
        actual = _to_float(row.get("actual_amount")) or 0
        remaining = budgeted - actual
        source = make_citation(
            row,
            "budgeted_amount",
            f"budgeted={budgeted}, spent={actual}, remaining={remaining}",
        )
        bonds = [r for r in self._rows if r.get("line_type") == "bond_fee"]
        bond_notes = []
        for b in bonds:
            paid = _to_float(b.get("actual_amount")) or 0
            status = "PAID" if paid > 0 else "NOT PAID / pending"
            bond_notes.append(f"{b.get('description')}: {status} (actual=${paid:,.0f})")
        return {
            "contingency_budgeted": budgeted,
            "contingency_spent": actual,
            "contingency_remaining": remaining,
            "bond_status": bond_notes,
            "sources": [source],
        }

    def get_over_budget_lines(self) -> dict[str, Any]:
        """Return department lines where actual spend exceeds budget."""
        dept_lines = [
            r for r in self._rows if r.get("line_type") == "department_line"
        ]
        over = [
            r
            for r in dept_lines
            if (_to_float(r.get("actual_amount")) or 0)
            > (_to_float(r.get("budgeted_amount")) or 0)
        ]
        sources = [
            make_citation(
                r,
                "variance",
                f"{r.get('department')}: over by ${_to_float(r.get('variance')) or 0:,.0f}",
            )
            for r in over
        ]
        return {
            "over_budget_lines": over,
            "over_budget_departments": [r.get("department") for r in over],
            "sources": sources,
        }

    def get_bond_status(self) -> dict[str, Any]:
        """Bond fee payment status without contingency roll-up."""
        bonds = [r for r in self._rows if r.get("line_type") == "bond_fee"]
        bond_notes: list[str] = []
        sources: list[dict[str, Any]] = []
        for b in bonds:
            paid = _to_float(b.get("actual_amount")) or 0
            status = "PAID" if paid > 0 else "NOT PAID / pending"
            bond_notes.append(f"{b.get('description')}: {status} (actual=${paid:,.0f})")
            sources.append(
                make_citation(b, "actual_amount", f"{b.get('description')}: {status}")
            )
        return {"bond_status": bond_notes, "sources": sources}

    def get_department_variance(self, department: str) -> dict[str, Any]:
        """Variance for a single department (e.g. Locations overrun)."""
        row = next(
            (
                r
                for r in self._rows
                if r.get("line_type") == "department_line"
                and r.get("department", "").lower() == department.lower()
            ),
            None,
        )
        if not row:
            return {"error": f"No budget line for {department}", "sources": []}
        budgeted = _to_float(row.get("budgeted_amount")) or 0
        actual = _to_float(row.get("actual_amount")) or 0
        overrun = max(actual - budgeted, 0)
        source = make_citation(row, "variance", row.get("notes", ""))
        return {
            "department": row.get("department"),
            "description": row.get("description"),
            "budgeted_amount": budgeted,
            "actual_amount": actual,
            "overrun_amount": overrun,
            "is_over_budget": actual > budgeted,
            "sources": [source],
        }

    def calculate_totals(self) -> dict[str, Any]:
        dept_lines = [
            r for r in self._rows if r.get("line_type") == "department_line"
        ]
        total_budgeted = sum(
            _to_float(r.get("budgeted_amount")) or 0 for r in dept_lines
        )
        total_actual = sum(
            _to_float(r.get("actual_amount")) or 0 for r in dept_lines
        )
        over_budget = [
            r
            for r in dept_lines
            if (_to_float(r.get("actual_amount")) or 0)
            > (_to_float(r.get("budgeted_amount")) or 0)
        ]
        missing_actuals = [
            r for r in dept_lines if not (r.get("actual_amount") or "").strip()
        ]
        sources = []
        if over_budget:
            sources.extend(
                make_citation(r, "variance", r.get("notes", "Over budget"))
                for r in over_budget
            )
        contingency = next(
            (r for r in self._rows if r.get("line_type") == "contingency"), None
        )
        if contingency:
            sources.append(make_citation(contingency, "actual_amount", contingency.get("notes", "")))

        return {
            "total_budgeted": total_budgeted,
            "total_actual": total_actual,
            "variance": total_actual - total_budgeted,
            "over_budget_departments": [r.get("department") for r in over_budget],
            "missing_actual_count": len(missing_actuals),
            "sources": sources,
        }

    def estimate_overtime_cost(
        self,
        talent_name: str,
        extra_hours: float,
        day_rate: float | None = None,
        multiplier: float = 1.5,
    ) -> dict[str, Any]:
        """Estimate overtime cost for a talent day."""
        contracts = get_dataset("contracts")
        matches = [
            c
            for c in contracts
            if talent_name.lower() in c.get("talent_name", "").lower()
            and "ADR" not in c.get("role", "")
            and "stand-in" not in c.get("talent_name", "").lower()
        ]
        if not matches:
            return {"error": f"No contract found for {talent_name}", "sources": []}

        contract = matches[0]
        rate = day_rate or (_to_float(contract.get("base_day_rate")) or 0)
        mult = _to_float(contract.get("overtime_rate_multiplier")) or multiplier
        hourly = rate / 10  # standard 10-hour day assumption
        cost = extra_hours * hourly * mult
        source = make_citation(
            contract,
            "overtime_rate_multiplier",
            f"base_day_rate={rate}, multiplier={mult}, extra_hours={extra_hours}",
        )
        return {
            "talent_name": contract.get("talent_name"),
            "extra_hours": extra_hours,
            "estimated_cost": round(cost, 2),
            "hourly_rate": round(hourly, 2),
            "multiplier": mult,
            "sources": [source],
        }

    def check_affordability(self, amount: float) -> dict[str, Any]:
        """Check if contingency can cover an additional spend."""
        totals = self.calculate_totals()
        contingency_row = next(
            (r for r in self._rows if r.get("line_type") == "contingency"), None
        )
        if not contingency_row:
            return {"affordable": False, "reason": "No contingency line found", "sources": []}

        budgeted = _to_float(contingency_row.get("budgeted_amount")) or 0
        actual = _to_float(contingency_row.get("actual_amount")) or 0
        remaining = budgeted - actual
        source = make_citation(
            contingency_row,
            "budgeted_amount",
            f"remaining contingency: {remaining}",
        )
        return {
            "requested_amount": amount,
            "contingency_remaining": remaining,
            "affordable": amount <= remaining,
            "sources": [source],
        }
