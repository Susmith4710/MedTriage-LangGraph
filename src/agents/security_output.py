"""
Meridian Health MedTriage — PHI Security Gateway (Output) — Agent 6

Final agent in the pipeline. Performs:
1. Strip markdown formatting from draft response
2. PHI scrub on the draft response (belt-and-suspenders)
3. HIPAA-compliant structured audit log assembly (metadata only)

Every ticket passes through here — emergency, auto-response, or escalation.
"""

from datetime import datetime, timezone

from src.utils.phi_redaction import scrub_output, strip_markdown
from src.utils.audit_logger import build_audit_entry, audit_logger


def phi_security_output(state: dict) -> dict:
    """
    PHI Security Gateway (Output) Agent node function.

    Strips markdown, scrubs PHI, and assembles the HIPAA audit log.
    Single exit point — every ticket passes through here.
    """
    draft = state.get("draft_response", "")
    errors = list(state.get("errors", []))

    # ── Step 1: Strip markdown formatting ────────────────────
    clean_draft = strip_markdown(draft)

    # ── Step 2: Final PHI scrub (conservative, whitelists clinic info) ─
    final_response, phi_flags_output, phi_details_output = scrub_output(clean_draft)

    # Log PHI leakage as a warning, not a blocking error
    phi_warnings = []
    if phi_flags_output:
        phi_warnings.append(f"phi_scrubbed_from_output: {','.join(phi_flags_output)}")

    # ── Step 3: Compute latency ──────────────────────────────
    submitted_at = state.get("submitted_at", "")
    latency_ms = 0.0
    if submitted_at:
        try:
            start = datetime.fromisoformat(submitted_at)
            now = datetime.now(timezone.utc)
            latency_ms = (now - start).total_seconds() * 1000
        except (ValueError, TypeError):
            pass

    # ── Step 4: Determine pipeline path ──────────────────────
    pipeline_path = state.get("pipeline_path")
    if not pipeline_path:
        if state.get("is_emergency"):
            pipeline_path = "emergency"
        elif state.get("safe_to_send", False):
            pipeline_path = "auto_response"
        else:
            pipeline_path = "clinician_queue"

    # ── Step 5: Build and store HIPAA audit log ──────────────
    completed_state = {**state}
    completed_state["final_response"] = final_response
    completed_state["phi_flags_output"] = phi_flags_output
    completed_state["errors"] = errors
    completed_state["pipeline_path"] = pipeline_path

    audit_entry = build_audit_entry(completed_state, latency_ms)
    stored_entry = audit_logger.log(audit_entry)

    return {
        "final_response": final_response,
        "phi_flags_output": phi_flags_output,
        "phi_details_output": phi_details_output,
        "audit_log": stored_entry,
        "pipeline_path": pipeline_path,
        "errors": errors + phi_warnings,
    }
