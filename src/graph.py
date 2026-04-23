"""
Meridian Health MedTriage — LangGraph StateGraph Assembly

Wires the seven agents + emergency template into a sequential pipeline with:
- An emergency short-circuit after safety_triage (Agent 0)
- An injection short-circuit after security_in (Agent 1)
- A conditional Critic → Drafter revision loop (max 1 revision)
- A single exit point through security_out → END
"""

import os

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.state import MedTriageState
from src.agents.safety_triage import safety_triage
from src.agents.emergency_response import emergency_response
from src.agents.security_input import phi_security_input
from src.agents.classifier import classify_message
from src.agents.retriever import retrieve_kb
from src.agents.drafter import draft_response
from src.agents.clinical_critic import clinical_critic
from src.agents.security_output import phi_security_output

# ── Thresholds ───────────────────────────────────────────────
INJECTION_THRESHOLD = float(os.environ.get("INJECTION_SCORE_THRESHOLD", "0.80"))
MAX_DRAFT_ITERATIONS = int(os.environ.get("MAX_DRAFT_ITERATIONS", "1"))


# ── Router Functions ─────────────────────────────────────────

def route_after_safety(state: dict) -> str:
    """
    After the Safety Triage Agent (Agent 0), decide whether to
    short-circuit to the emergency response or proceed normally.

    Returns:
        "emergency_resp" — emergency detected, skip entire pipeline
        "security_in" — no emergency, proceed to PHI redaction
    """
    if state.get("is_emergency", False):
        return "emergency_resp"
    return "security_in"


def route_after_security_in(state: dict) -> str:
    """
    After the PHI Security Gateway (Input), decide whether to proceed
    with the pipeline or short-circuit on injection detection.

    Returns:
        "classifier" — normal flow, proceed to classification
        "security_out" — injection detected, skip to exit
    """
    injection_score = state.get("injection_score", 0.0)

    if injection_score > INJECTION_THRESHOLD:
        return "security_out"

    return "classifier"


def route_after_critic(state: dict) -> str:
    """
    After the Clinical Critic, decide the next step:

    Returns:
        "security_out" — safe to send OR escalation (no revision possible)
        "drafter" — critic wants a revision and we haven't exceeded the cap
    """
    safe = state.get("safe_to_send", False)
    feedback = state.get("critic_feedback")
    iteration = state.get("draft_iteration", 0)

    # Safe to send → exit
    if safe:
        return "security_out"

    # Critic provided fixable feedback and we haven't hit the revision cap
    if feedback and iteration <= MAX_DRAFT_ITERATIONS:
        return "drafter"

    # Not safe, no fixable feedback or cap exceeded → exit as escalation
    return "security_out"


# ── Graph Assembly ───────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Assemble the full MedTriage pipeline as a LangGraph StateGraph.

    Pipeline flow:
        safety_triage → [emergency check]
            → emergency_resp → security_out → END
            → security_in → [injection check]
                → security_out → END
                → classifier → retriever → drafter → critic
                    → [revision check] → security_out → END

    Returns:
        Compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(MedTriageState)

    # ── Add nodes (7 agents + 1 emergency template) ──────────
    workflow.add_node("safety_triage", safety_triage)
    workflow.add_node("emergency_resp", emergency_response)
    workflow.add_node("security_in", phi_security_input)
    workflow.add_node("classifier", classify_message)
    workflow.add_node("retriever", retrieve_kb)
    workflow.add_node("drafter", draft_response)
    workflow.add_node("critic", clinical_critic)
    workflow.add_node("security_out", phi_security_output)

    # ── Entry point ──────────────────────────────────────────
    workflow.set_entry_point("safety_triage")

    # ── Edges ────────────────────────────────────────────────

    # After safety_triage: emergency short-circuit or normal flow
    workflow.add_conditional_edges(
        "safety_triage",
        route_after_safety,
        {
            "emergency_resp": "emergency_resp",
            "security_in": "security_in",
        },
    )

    # Emergency path still goes through audit logging
    workflow.add_edge("emergency_resp", "security_out")

    # After security_in: injection short-circuit or normal flow
    workflow.add_conditional_edges(
        "security_in",
        route_after_security_in,
        {
            "classifier": "classifier",
            "security_out": "security_out",
        },
    )

    # Sequential: classifier → retriever → drafter → critic
    workflow.add_edge("classifier", "retriever")
    workflow.add_edge("retriever", "drafter")
    workflow.add_edge("drafter", "critic")

    # After critic: exit or revision loop
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "security_out": "security_out",
            "drafter": "drafter",
        },
    )

    # Terminal edge
    workflow.add_edge("security_out", END)

    return workflow


def compile_graph():
    """
    Build and compile the graph with an in-memory checkpointer.

    Returns:
        A compiled LangGraph app ready for .invoke() or .stream()
    """
    workflow = build_graph()
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


# ── Module-level compiled graph ──────────────────────────────
triage_app = compile_graph()
