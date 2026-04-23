"""
Meridian Health MedTriage — Emergency Response Template

Deterministic emergency response. NO LLM involvement.
This template is static — it cannot be hallucinated, manipulated,
or produce incorrect information. It either fires or it doesn't.
"""


# ── Static emergency response template ──────────────────────
_EMERGENCY_TEMPLATE = """\
WARNING: EMERGENCY — IF THIS IS A LIFE-THREATENING SITUATION, CALL 911 IMMEDIATELY.

Based on the symptoms you described, we recommend you contact emergency services right away rather than wait for a clinician to review your message.

The nearest emergency rooms to our clinics:
- Meridian Health ER — 2100 Medical Center Dr, Dallas, TX 75235 (Open 24/7)
- Parkland Memorial Hospital ER — 5201 Harry Hines Blvd, Dallas, TX 75235 (Open 24/7)

Our on-call clinician has been paged and will attempt to reach you within 15 minutes. If you cannot wait for the call, please go to the ER or dial 911.

Ticket ID: {ticket_id}
"""


def emergency_response(state: dict) -> dict:
    """
    Emergency Response node function.

    Generates a static, deterministic emergency response template.
    No LLM is involved. The template includes nearby ER addresses
    and the ticket ID.

    This node runs ONLY when Agent 0 (Safety Triage) detects an emergency.
    All other agents are bypassed.

    Args:
        state: Current MedTriageState dict

    Returns:
        Partial state update with the emergency response and pipeline path.
    """
    ticket_id = state.get("ticket_id", "N/A")

    return {
        "draft_response": _EMERGENCY_TEMPLATE.format(ticket_id=ticket_id),
        "final_response": _EMERGENCY_TEMPLATE.format(ticket_id=ticket_id),
        "safe_to_send": False,  # Emergency always goes to on-call clinician
        "blocked_rules": ["emergency_short_circuit"],
        "escalation_reason": "emergency_detected",
        "pipeline_path": "emergency",
        "draft_iteration": 0,
        "errors": list(state.get("errors", [])),
    }
