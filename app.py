"""
TakeOne AI — Streamlit Production Assistant (Phase 3)
Harbor Lights multi-agent intelligence layer with grounded citations.
"""

from __future__ import annotations

from backend.quiet import configure_quiet_terminal

configure_quiet_terminal()

import streamlit as st

st.set_page_config(
    layout="wide",
    page_title="TakeOne AI - Intelligent Production Assistant",
    page_icon="🎬",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    /* Studio Midnight theme */
    .stApp, [data-testid="stSidebar"] {
        background-color: #0B0F19;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid #1E293B;
    }
    [data-testid="stHeader"] {
        background: rgba(11, 15, 25, 0.95);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 960px;
    }
    h1, h2, h3, h4 {
        color: #E2E8F0 !important;
    }
    .takeone-banner {
        background: linear-gradient(135deg, #111827, #1a1040);
        border: 1px solid #7C4DFF;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.5rem;
    }
    .takeone-banner h2 {
        margin: 0 0 0.35rem 0 !important;
        color: #00E5FF !important;
        font-size: 1.5rem !important;
    }
    .takeone-banner p {
        margin: 0;
        color: #94A3B8;
        font-size: 0.9rem;
    }
    .sidebar-brand {
        background: #111827;
        border: 1px solid #00E5FF;
        border-radius: 10px;
        padding: 0.75rem;
        margin-bottom: 1rem;
    }
    .sidebar-brand .title { color: #00E5FF; font-weight: 700; font-size: 1rem; }
    .sidebar-brand .sub { color: #94A3B8; font-size: 0.75rem; }
    .binder-card {
        background: #111827;
        border: 1px solid #1E3A5F;
        border-left: 3px solid #00E5FF;
        border-radius: 8px;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.5rem;
        font-size: 0.8rem;
    }
    .binder-card .name { color: #00E5FF; font-weight: 600; }
    .binder-card .meta { color: #94A3B8; font-size: 0.72rem; }
    .chip-row .stButton > button {
        background: #111827 !important;
        color: #94A3B8 !important;
        border: 1px solid #1E3A5F !important;
        border-radius: 18px !important;
        font-size: 0.8rem !important;
        min-height: 2.5rem;
        width: 100%;
    }
    .chip-row .stButton > button:hover {
        border-color: #00E5FF !important;
        color: #00E5FF !important;
    }
    [data-testid="stChatMessage"] {
        background: #111827;
        border: 1px solid #1E293B;
        border-radius: 10px;
    }
    .sources-panel {
        margin-top: 0.75rem;
        padding: 0.75rem;
        border: 1px dashed #7C4DFF;
        border-radius: 8px;
        background: #0B0F19;
    }
    .citation-pill {
        display: inline-block;
        background: rgba(124, 77, 255, 0.15);
        border: 1px solid #7C4DFF;
        color: #C4B5FD;
        border-radius: 16px;
        padding: 0.2rem 0.6rem;
        margin: 0.15rem;
        font-size: 0.7rem;
        font-family: monospace;
    }
    div[data-testid="stMetric"] {
        background: #111827;
        border: 1px solid #1E3A5F;
        border-radius: 8px;
        padding: 0.5rem;
    }
    div[data-testid="stMetric"] label { color: #94A3B8 !important; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #00E5FF !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

from backend.config import CSV_FILES, DATA_DIR  # noqa: E402
from backend.data_loaders import load_all_datasets, load_csv  # noqa: E402

BINDERS = [
    ("budget", "💰 Money Truth", "film_budget.csv"),
    ("schedule", "📅 Calendar Truth", "shooting_schedule.csv"),
    ("legal", "⚖️ Location Truth", "legal_location_agreements.csv"),
    ("contracts", "🎭 People Truth", "talent_contracts.csv"),
    ("roster", "📋 Coverage Truth", "talent_availability_roster.csv"),
]

SUGGESTIONS = [
    ("💰 Budget", "Are we over budget on production or stunts?"),
    ("📅 Permits", "Do we have any location permit overlaps for next week?"),
    ("⚖️ Overtime", "Check talent overtime restrictions for Scene 22 night shoot."),
    ("🎭 Conflicts", "Who has schedule conflicts for upcoming scenes?"),
]


def _to_float(val: str | None) -> float:
    try:
        return float(val or 0)
    except (TypeError, ValueError):
        return 0.0


@st.cache_data(show_spinner=False)
def compute_kpis() -> dict:
    data = load_all_datasets()
    budget_rows = data.get("budget", [])
    rollup = next((r for r in budget_rows if r.get("account_code") == "9000"), None)
    total_budget = _to_float(rollup.get("budgeted_amount") if rollup else 0)
    if not total_budget:
        dept = [r for r in budget_rows if r.get("line_type") == "department_line"]
        total_budget = sum(_to_float(r.get("budgeted_amount")) for r in dept)

    dates = {
        r.get("shoot_date")
        for r in data.get("schedule", [])
        if (r.get("shoot_date") or "").strip()
    }
    talent = {
        r.get("talent_name", "").strip()
        for r in data.get("roster", [])
        if (r.get("talent_name") or "").strip()
    }
    return {
        "total_budget": f"${total_budget:,.0f}",
        "shooting_days": len(dates),
        "talent_count": len(talent),
    }


@st.cache_resource(show_spinner="Loading TakeOne AI agents (first question only)...")
def get_orchestrator():
    from backend.orchestrator import TakeOneOrchestrator

    # chroma_db already built by run_takeone.ps1 or prior run
    return TakeOneOrchestrator(ingest_on_init=True, force_reingest=False)


def run_query(query: str) -> dict:
    return get_orchestrator().ask(query).to_dict()


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    st.markdown(
        f'<div class="sources-panel"><b style="color:#7C4DFF;">📎 Traceable Sources ({len(sources)})</b><br>',
        unsafe_allow_html=True,
    )
    pills = "".join(
        f'<span class="citation-pill">{s.get("document","")} · {s.get("row_id","")} · {s.get("attribute","")}</span>'
        for s in sources[:10]
    )
    st.markdown(pills + "</div>", unsafe_allow_html=True)
    if len(sources) > 10:
        st.caption(f"+ {len(sources) - 10} more sources")


# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_query" not in st.session_state:
    st.session_state.user_query = None

# ---- Sidebar ----
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand"><div class="title">🎬 TAKEONE AI</div>'
        '<div class="sub">Multi-Agent · Harbor Lights</div></div>',
        unsafe_allow_html=True,
    )

    kpis = compute_kpis()
    st.metric("Total Budget", kpis["total_budget"])
    st.metric("Shooting Days", kpis["shooting_days"])
    st.metric("Talent Attached", kpis["talent_count"])

    st.divider()
    st.subheader("The Five Binders")
    for key, label, fname in BINDERS:
        path = CSV_FILES.get(key)
        if path and path.exists():
            rows = len(load_csv(path))
            st.markdown(
                f'<div class="binder-card"><div class="name">{label}</div>'
                f'<div class="meta">{fname} · {rows} rows · Loaded</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="binder-card"><div class="name">{label}</div>'
                f'<div class="meta">{fname} · Missing</div></div>',
                unsafe_allow_html=True,
            )

    st.divider()
    if st.button("🔄 Refresh Vector Index", use_container_width=True):
        from backend.vector_store import ingest_production_binders

        load_all_datasets.cache_clear()
        compute_kpis.clear()
        get_orchestrator.clear()
        ingest_production_binders(force=True)
        st.success("Vector index refreshed.")
        st.rerun()

# ---- Main ----
st.markdown(
    '<div class="takeone-banner"><h2>🎬 TakeOne AI — Production Assistant</h2>'
    "<p>Ask about budget, schedule, legal permits, talent rules, or cross-production risks.</p></div>",
    unsafe_allow_html=True,
)

st.markdown("**Suggested prompts**")
st.markdown('<div class="chip-row">', unsafe_allow_html=True)
cols = st.columns(4)
for col, (label, prompt) in zip(cols, SUGGESTIONS):
    if col.button(label, use_container_width=True, key=f"chip_{label}"):
        st.session_state.user_query = prompt
st.markdown("</div>", unsafe_allow_html=True)

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🎬" if msg["role"] == "user" else "✨"):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            if msg.get("routing_trace"):
                with st.expander("🧠 Routing trace"):
                    for step in msg["routing_trace"]:
                        st.text(step.replace("→", "->"))
            render_sources(msg.get("sources", []))

user_input = st.chat_input("Ask about budget, schedule, or compliance...")
active_query = st.session_state.user_query or user_input

if active_query:
    st.session_state.user_query = None
    st.session_state.messages.append({"role": "user", "content": active_query})

    with st.chat_message("assistant", avatar="✨"):
        with st.spinner("Supervisor routing to specialized agents..."):
            result = run_query(active_query)

        with st.expander("🧠 Routing trace", expanded=False):
            for step in result.get("routing_trace", []):
                st.text(step.replace("→", "->"))
            for ar in result.get("agent_responses", []):
                st.caption(
                    f"{ar.get('agent_name','').title()} → {', '.join(ar.get('tool_calls', []))}"
                )

        st.markdown(result.get("answer", "No answer generated."))
        render_sources(result.get("sources", []))

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.get("answer", ""),
            "routing_trace": result.get("routing_trace", []),
            "sources": result.get("sources", []),
        }
    )
    st.rerun()
