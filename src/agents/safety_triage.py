"""
Meridian Health MedTriage — Safety Triage Agent (Agent 0)

THE MOST CRITICAL AGENT. Runs first, before any other processing.
Detects emergency symptoms using two layers:
1. Deterministic keyword scan (primary, <10ms)
2. LLM symptom scan via Claude Haiku (secondary, catches nuanced cases)

FAILS CLOSED: if either check errors out, assumes emergency.
This is the "zero LLM latency" emergency short-circuit.
"""

import os

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from src.utils.emergency_keywords import scan_for_emergency
from src.utils.models import get_fast_llm, invoke_structured_with_retry


# ── Load safety triage prompt ───────────────────────────────
_PROMPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "prompts", "safety_triage.md"
)
with open(_PROMPT_PATH, "r") as f:
    SAFETY_TRIAGE_PROMPT = f.read()

# ── Timeout for LLM check ──────────────────────────────────
SAFETY_LLM_TIMEOUT = int(os.environ.get("SAFETY_TRIAGE_LLM_TIMEOUT_SECONDS", "5"))


# ── Structured output schema ────────────────────────────────
class SafetyTriageResult(BaseModel):
    is_emergency: bool = Field(description="Whether the message describes a medical emergency")
    score: float = Field(ge=0.0, le=1.0, description="Emergency probability 0.0-1.0")
    emergency_type: str | None = Field(default=None, description="Type of emergency or null")
    reason: str = Field(description="Brief explanation")


def safety_triage(state: dict) -> dict:
    """
    Safety Triage Agent node function (Agent 0).

    Runs on the RAW message before any redaction. Two-layer detection:
    1. Deterministic keyword scan
    2. LLM-based symptom analysis (if keywords don't fire)

    FAILS CLOSED on any error — assumes emergency.

    Args:
        state: Current MedTriageState dict

    Returns:
        Partial state update: is_emergency, emergency_type, detection_method
    """
    raw_message = state.get("raw_message", "")
    errors = list(state.get("errors", []))

    # ── Layer 1: Deterministic keyword scan ──────────────────
    try:
        keyword_hit, category, matched_phrase = scan_for_emergency(raw_message)
    except Exception:
        # Keyword scanner error → FAIL CLOSED
        return {
            "is_emergency": True,
            "emergency_type": "system_error_fail_closed",
            "detection_method": "fail_closed",
            "errors": errors + ["safety_triage_keyword_error"],
        }

    if keyword_hit:
        return {
            "is_emergency": True,
            "emergency_type": category,
            "detection_method": "keyword",
            "errors": errors,
        }

    # ── Layer 2: LLM symptom scan ────────────────────────────
    try:
        llm = get_fast_llm()
        result = invoke_structured_with_retry(
            llm=llm,
            messages=[
                SystemMessage(content=SAFETY_TRIAGE_PROMPT),
                HumanMessage(content=raw_message),
            ],
            schema=SafetyTriageResult,
        )

        if result.get("is_emergency", False):
            return {
                "is_emergency": True,
                "emergency_type": result.get("emergency_type", "llm_detected"),
                "detection_method": "llm",
                "errors": errors,
            }

        # No emergency detected by either layer
        return {
            "is_emergency": False,
            "emergency_type": None,
            "detection_method": None,
            "errors": errors,
        }

    except Exception as e:
        # LLM error → FAIL CLOSED — assume emergency
        errors.append(f"safety_triage_llm_error: {type(e).__name__}")
        return {
            "is_emergency": True,
            "emergency_type": "system_error_fail_closed",
            "detection_method": "fail_closed",
            "errors": errors,
        }
