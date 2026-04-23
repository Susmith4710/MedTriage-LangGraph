"""
Meridian Health MedTriage — PHI Security Gateway (Input) — Agent 1

Runs after Safety Triage clears the message as non-emergency.
Performs:
1. PHI redaction (HIPAA Safe Harbor regex-based)
2. Prompt injection detection (Haiku classifier)
3. Delimiter wrapping for downstream safety
"""

import os

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from src.utils.phi_redaction import redact_phi
from src.utils.models import get_fast_llm, invoke_structured_with_retry


# ── Load injection detection prompt ──────────────────────────
_PROMPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "prompts", "injection_detector.md"
)
with open(_PROMPT_PATH, "r") as f:
    INJECTION_SYSTEM_PROMPT = f.read()


# ── Structured output schema ────────────────────────────────
class InjectionResult(BaseModel):
    is_injection: bool = Field(description="Whether the input is a prompt injection attempt")
    score: float = Field(ge=0.0, le=1.0, description="Injection probability 0.0-1.0")
    reason: str = Field(description="Brief explanation")


def phi_security_input(state: dict) -> dict:
    """
    PHI Security Gateway (Input) Agent node function.

    Takes raw message text from state, redacts PHI, checks for
    injection, and wraps the sanitized text in safety delimiters.

    Args:
        state: Current MedTriageState dict

    Returns:
        Partial state update with security fields populated.
    """
    raw_message = state.get("raw_message", "")
    errors = list(state.get("errors", []))

    # ── Step 1: PHI Redaction ────────────────────────────────
    sanitized_message, phi_flags, phi_details = redact_phi(raw_message)

    # ── Step 2: Injection Detection ──────────────────────────
    injection_score = 0.0
    try:
        llm = get_fast_llm()
        result = invoke_structured_with_retry(
            llm=llm,
            messages=[
                SystemMessage(content=INJECTION_SYSTEM_PROMPT),
                HumanMessage(content=sanitized_message),
            ],
            schema=InjectionResult,
        )
        injection_score = result.get("score", 0.0)
    except Exception as e:
        # If injection check fails, default to cautious (moderate score)
        injection_score = 0.5
        errors.append(f"injection_classifier_error: {type(e).__name__}")

    # ── Step 3: Delimiter Wrapping ───────────────────────────
    wrapped_payload = (
        "<untrusted_patient_content>\n"
        f"{sanitized_message}\n"
        "</untrusted_patient_content>"
    )

    return {
        "sanitized_message": sanitized_message,
        "phi_flags_input": phi_flags,
        "phi_details_input": phi_details,
        "injection_score": injection_score,
        "wrapped_payload": wrapped_payload,
        "errors": errors,
    }
