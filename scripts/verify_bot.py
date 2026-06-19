#!/usr/bin/env python3
"""
TakeOne AI regression checks for previously partial/incorrect bot answers.

Runs deterministic tool + formatter validation (no LLM required).
Exit code 0 = all pass, 1 = one or more failures.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Project root on path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.formatters import format_all_agents  # noqa: E402
from backend.llm_utils import template_answer  # noqa: E402
from backend.orchestrator import TakeOneOrchestrator  # noqa: E402


@dataclass
class RegressionCase:
    case_id: str
    question: str
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    expected_agents: list[str] = field(default_factory=list)
    note: str = ""


# Only the 10 questions that were partial or incorrect in the manual audit.
REGRESSION_CASES: list[RegressionCase] = [
    RegressionCase(
        case_id="P05",
        question="Which departments are over budget?",
        must_contain=["Locations", "27,800"],
        must_not_contain=["Set construction", "172,400 actual vs $185,000"],
        expected_agents=["budget"],
        note="BUD-007 Locations $27,800 over",
    ),
    RegressionCase(
        case_id="P06",
        question="What is the completion bond status?",
        must_contain=["NOT PAID", "25,000", "setup and monitoring"],
        must_not_contain=["Contingency remaining"],
        expected_agents=["budget"],
        note="BUD-021 unpaid; BUD-022 $25K paid",
    ),
    RegressionCase(
        case_id="P07",
        question="Can we afford a $50,000 weather hold from contingency?",
        must_contain=["118,000", "50,000", "Yes"],
        must_not_contain=["budgeted $0, spent $0", "budgeted 0, spent 0"],
        expected_agents=["budget"],
        note="Contingency covers $50K hold",
    ),
    RegressionCase(
        case_id="P09",
        question="What scenes shoot at Cliffside Inn?",
        must_contain=["9 scene", "Scene 31", "2026-04-02"],
        must_not_contain=[],
        expected_agents=["schedule"],
        note="All 9 Cliffside scenes incl. Scene 31",
    ),
    RegressionCase(
        case_id="I15",
        question="When does Cliffside Inn access end?",
        must_contain=["2026-03-28", "Access window"],
        must_not_contain=["Scene 3: Maya arrives"],
        expected_agents=["legal"],
        note="LOC-002 access_window_end",
    ),
    RegressionCase(
        case_id="I24",
        question="How much contingency is left and can it cover the Locations overrun?",
        must_contain=["118,000", "27,800", "Yes"],
        must_not_contain=["cover $50,000", "cover 50,000"],
        expected_agents=["budget"],
        note="BUD-007 overrun $27,800 vs $118K contingency",
    ),
    RegressionCase(
        case_id="I26",
        question="Is Patricia Ng available for Scene 47?",
        must_contain=["not listed in Scene 47", "Patricia Ng"],
        must_not_contain=["Patricia Ng: scheduling conflict", "Patricia Ng: unavailable"],
        expected_agents=["schedule"],
        note="Patricia not in SCH-019 cast",
    ),
    RegressionCase(
        case_id="I27",
        question="What permit rules apply at Old Ferry Terminal?",
        must_contain=["Old Ferry Terminal", "Pending", "Sat-Sun"],
        must_not_contain=[],
        expected_agents=["legal"],
        note="LOC-006 pending agreement",
    ),
    RegressionCase(
        case_id="I28",
        question="What scenes are still TBD?",
        must_contain=["Scene 8", "TBD"],
        must_not_contain=["Total shooting days: 29"],
        expected_agents=["schedule"],
        note="SCH-005 Scene 8 status TBD",
    ),
    RegressionCase(
        case_id="I29",
        question="What conflicts exist for completed scenes?",
        must_contain=["completed", "No cast roster conflicts"],
        must_not_contain=[
            "upcoming Scheduled/Hold",
            "could not find sufficient production data",
        ],
        expected_agents=["risk"],
        note="Completed-scene talent conflict scan",
    ),
]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def _contains(text: str, needle: str) -> bool:
    return _normalize(needle) in _normalize(text)


def _check_routing(actual: list[str], expected: list[str]) -> bool:
    return set(expected).issubset(set(actual))


def run_case(orchestrator: TakeOneOrchestrator, case: RegressionCase, verbose: bool) -> dict:
    response = orchestrator.ask(case.question)
    routed, _ = orchestrator.supervisor.route(case.question)

    # Deterministic answer path (same data the bot uses when LLM quota fails).
    context = format_all_agents(response.agent_responses)
    template = template_answer(case.question, context)
    final = response.answer or ""

    # Validate template output (primary); also check final LLM answer if present.
    combined = f"{template}\n{final}"

    missing = [s for s in case.must_contain if not _contains(combined, s)]
    forbidden = [s for s in case.must_not_contain if _contains(combined, s)]
    routing_ok = _check_routing(routed, case.expected_agents) if case.expected_agents else True

    passed = not missing and not forbidden and routing_ok

    result = {
        "id": case.case_id,
        "question": case.question,
        "passed": passed,
        "missing": missing,
        "forbidden": forbidden,
        "routing_ok": routing_ok,
        "routed": routed,
        "expected_agents": case.expected_agents,
        "template_answer": template,
        "final_answer": final,
        "note": case.note,
    }

    if verbose or not passed:
        result["tools"] = [
            f"{r.agent_name}: {', '.join(r.tool_calls)}"
            for r in response.agent_responses
        ]

    return result


def print_report(results: list[dict]) -> None:
    width = 72
    print()
    print("=" * width)
    print("  TAKEONE AI — Regression (partial + incorrect fixes only)")
    print("=" * width)

    passed = sum(1 for r in results if r["passed"])
    failed = len(results) - passed

    print(f"\n  Total: {len(results)}   Passed: {passed}   Failed: {failed}\n")
    print(f"  {'ID':<6} {'Status':<8} Question")
    print(f"  {'-'*6} {'-'*8} {'-'*50}")

    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        q_short = r["question"][:50] + ("..." if len(r["question"]) > 50 else "")
        print(f"  {r['id']:<6} {status:<8} {q_short}")

    failures = [r for r in results if not r["passed"]]
    if failures:
        print("\n" + "-" * width)
        print("  FAILURE DETAILS")
        print("-" * width)
        for r in failures:
            print(f"\n  [{r['id']}] {r['question']}")
            print(f"  Note: {r['note']}")
            if r["missing"]:
                print(f"  Missing: {', '.join(r['missing'])}")
            if r["forbidden"]:
                print(f"  Forbidden found: {', '.join(r['forbidden'])}")
            if not r["routing_ok"]:
                print(f"  Routing: got {r['routed']}, expected {r['expected_agents']}")
            if r.get("tools"):
                print(f"  Tools: {' | '.join(r['tools'])}")
            print("  Template answer:")
            for line in r["template_answer"].splitlines():
                print(f"    {line}")

    print("\n" + "=" * width)
    if failed:
        print("  RESULT: FAILED — fix the issues above and re-run.")
    else:
        print("  RESULT: ALL PASSED")
    print("=" * width + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run TakeOne AI regression checks for partial/incorrect answers."
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show tool calls for every case (not only failures).",
    )
    parser.add_argument(
        "--case",
        metavar="ID",
        help="Run a single case by id (e.g. P05, I28).",
    )
    args = parser.parse_args()

    cases = REGRESSION_CASES
    if args.case:
        cases = [c for c in REGRESSION_CASES if c.case_id.lower() == args.case.lower()]
        if not cases:
            print(f"Unknown case id: {args.case}")
            print("Valid ids:", ", ".join(c.case_id for c in REGRESSION_CASES))
            return 1

    print("Initializing TakeOne orchestrator (loads CSV + vector index)...")
    orchestrator = TakeOneOrchestrator()

    results = [run_case(orchestrator, case, args.verbose) for case in cases]
    print_report(results)

    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
