"""
Meridian Health MedTriage System — Shared State Definition

The MedTriageState is the single source of truth for the entire pipeline.
Every agent reads from and writes to this typed dictionary.
"""

from __future__ import annotations

from typing import TypedDict, Literal


class RetrievedChunk(TypedDict):
    """A single chunk retrieved from the knowledge base."""
    kb_id: str
    title: str
    content: str
    similarity: float


class MedTriageState(TypedDict, total=False):
    """
    Shared state that flows through every node of the LangGraph.
    Uses total=False so agents can return partial updates.
    """

    # ── Input ────────────────────────────────────────────────
    ticket_id: str
    raw_message: str                # NEVER logged, NEVER embedded in prompts after redaction
    patient_id: str
    submitted_at: str               # ISO-8601 timestamp string

    # ── Agent 0: Safety Triage outputs ───────────────────────
    is_emergency: bool
    emergency_type: str | None      # e.g., "cardiac", "stroke", "anaphylaxis"
    detection_method: str | None    # "keyword", "llm", "both", or "fail_closed"

    # ── Agent 1: PHI Security Gateway (Input) outputs ────────
    sanitized_message: str
    phi_flags_input: list[str]
    phi_details_input: list[str]    # masked PHI for demo: ["name: J***n D**e"]
    injection_score: float
    wrapped_payload: str            # the <untrusted_patient_content> block

    # ── Agent 2: Classifier outputs ──────────────────────────
    category: Literal["Emergency", "Clinical", "Administrative", "General"]
    acuity: Literal["Critical", "High", "Medium", "Low"]
    sentiment: Literal["Angry", "Distressed", "Neutral", "Positive"]
    classifier_confidence: int
    classifier_reasoning: str

    # ── Agent 3: Retriever outputs ───────────────────────────
    retrieved_chunks: list[RetrievedChunk]
    retrieval_top_score: float

    # ── Agent 4: Drafter outputs ─────────────────────────────
    draft_response: str
    draft_iteration: int            # 0 on first pass, 1 after revision
    critic_feedback: str | None     # populated on revision

    # ── Agent 5: Clinical Critic outputs ─────────────────────
    safe_to_send: bool
    blocked_rules: list[str]
    escalation_reason: str | None

    # ── Agent 6: PHI Security Gateway (Output) outputs ───────
    final_response: str             # patient-facing OR escalation-suggestion OR emergency-template
    phi_flags_output: list[str]
    phi_details_output: list[str]   # masked PHI found in output (should be empty)

    # ── Audit & Errors ───────────────────────────────────────
    audit_log: dict
    errors: list[str]
    pipeline_path: Literal["emergency", "auto_response", "clinician_queue"]
