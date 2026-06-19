"""CSV loading utilities with stable row-index metadata for grounding."""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.config import CSV_FILES


def _row_pk(filename: str, row: dict[str, str]) -> str:
    pk_map = {
        "film_budget.csv": "budget_id",
        "shooting_schedule.csv": "schedule_id",
        "legal_location_agreements.csv": "agreement_id",
        "talent_contracts.csv": "contract_id",
        "talent_availability_roster.csv": "roster_id",
    }
    key = pk_map.get(filename, "")
    return row.get(key, f"row-{row.get('_row_index', '?')}")


def load_csv(path: Path) -> list[dict[str, Any]]:
    """Load a CSV file; each row includes ``_row_index`` and ``_source_file``."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            enriched = dict(row)
            enriched["_row_index"] = idx
            enriched["_source_file"] = path.name
            enriched["_row_id"] = _row_pk(path.name, enriched)
            rows.append(enriched)
    return rows


@lru_cache(maxsize=1)
def load_all_datasets() -> dict[str, list[dict[str, Any]]]:
    """Load all production binders into memory (cached)."""
    return {name: load_csv(path) for name, path in CSV_FILES.items()}


def get_dataset(name: str) -> list[dict[str, Any]]:
    return load_all_datasets()[name]


def make_citation(
    row: dict[str, Any],
    attribute: str,
    excerpt: str | None = None,
) -> dict[str, Any]:
    """Build a source citation dict from a data row."""
    value = excerpt if excerpt is not None else str(row.get(attribute, ""))
    return {
        "document": row["_source_file"],
        "row_id": row["_row_id"],
        "row_index": row["_row_index"],
        "attribute": attribute,
        "excerpt": value[:500],
    }
