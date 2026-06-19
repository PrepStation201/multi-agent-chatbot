"""LLM helpers — Google Gemini, OpenAI, or rule-based fallback."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from backend.config import (
    GEMINI_MODEL,
    GOOGLE_API_KEY,
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)

logger = logging.getLogger(__name__)

# Set to True after a quota/auth failure so we skip further LLM calls this session.
_llm_disabled: bool = False


def _extract_text(content: Any) -> str:
    """Normalize LLM response content to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(block["text"])
        return "\n".join(parts)
    return str(content)


def _is_quota_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "quota" in text


def get_chat_llm():
    """Return a LangChain chat model or None if no API key is configured."""
    global _llm_disabled
    if _llm_disabled:
        return None

    provider = LLM_PROVIDER.lower()

    if provider in {"auto", "google"} and GOOGLE_API_KEY:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0,
        )

    if provider in {"auto", "openai"} and OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=OPENAI_MODEL, temperature=0)

    return None


def _safe_invoke(llm: Any, messages: list[Any], retries: int = 1) -> str | None:
    """Invoke LLM with retry on quota errors; return None on failure."""
    global _llm_disabled

    for attempt in range(retries + 1):
        try:
            response = llm.invoke(messages)
            return _extract_text(response.content)
        except Exception as exc:
            if _is_quota_error(exc) and attempt < retries:
                logger.warning("LLM quota hit, retrying in 2s...")
                time.sleep(2)
                continue
            logger.warning("LLM call failed, using template fallback: %s", exc)
            if _is_quota_error(exc):
                _llm_disabled = True
            return None
    return None


def template_answer(prompt: str, context: str) -> str:
    """Deterministic fallback — return formatted bullets directly."""
    if not context.strip() or context == "No production data found.":
        return "I could not find sufficient production data to answer that question."

    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    # Strip markdown headers from formatters
    bullets = [ln.lstrip("- ").lstrip("• ") for ln in lines if not ln.startswith("##")]
    cap = 12 if re.search(r"scene\s*\d+|risk|conflict|violation", prompt, re.I) else 8
    bullets = bullets[:cap]
    if not bullets:
        return "I could not find sufficient production data to answer that question."

    return "\n".join(f"• {b}" for b in bullets)


def synthesize_answer(prompt: str, context: str, *, force_template: bool = False) -> str:
    """Use LLM to synthesize a conversational answer; fall back on quota/errors."""
    if force_template:
        return template_answer(prompt, context)

    llm = get_chat_llm()
    if llm is None:
        return template_answer(prompt, context)

    from langchain_core.messages import HumanMessage, SystemMessage

    messages = [
        SystemMessage(
            content=(
                "You are TakeOne AI, a film production assistant for the movie 'Harbor Lights'. "
                "Answer ONLY from the Production data provided — never invent facts. "
                "If data says access_window_violation or NOT PAID, you MUST report that as a problem. "
                "If contingency_remaining is given, state that exact dollar amount. "
                "Bond fee actual $0 means NOT PAID — never say it is fully paid. "
                "Talent roles come from talent_contracts (e.g. Detective Alana Reeves) — never say 'Legal Agent'. "
                "Use 3-6 short bullet points. Include scene numbers, dates, and dollar amounts. "
                "Do NOT output JSON or raw data. Keep under 150 words."
            )
        ),
        HumanMessage(content=f"Question: {prompt}\n\nProduction data:\n{context}"),
    ]
    result = _safe_invoke(llm, messages, retries=1)
    if result is None:
        return template_answer(prompt, context)
    return result


def route_with_llm(query: str, agent_descriptions: dict[str, str]) -> list[str]:
    """Ask LLM which agents should handle the query."""
    llm = get_chat_llm()
    if llm is None:
        return []

    from langchain_core.messages import HumanMessage, SystemMessage

    agents_text = "\n".join(f"- {name}: {desc}" for name, desc in agent_descriptions.items())
    messages = [
        SystemMessage(
            content=(
                "You route film production questions to specialized agents. "
                'Return ONLY a JSON array of agent names, e.g. ["budget", "schedule"]. '
                f"Available agents:\n{agents_text}"
            )
        ),
        HumanMessage(content=query),
    ]
    content = _safe_invoke(llm, messages, retries=0)
    if not content:
        return []
    try:
        match = re.search(r"\[.*?\]", content.strip(), re.DOTALL)
        if match:
            routed = json.loads(match.group())
            return [a for a in routed if a in agent_descriptions]
    except Exception:
        pass
    return []
