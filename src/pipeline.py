"""
Meridian Health MedTriage — Pipeline Runner

Entry point for processing a patient message through the full
multi-agent pipeline. Handles ticket ID generation, initial state
setup, graph invocation, and file-based logging of every run.
"""

import json
import os
import traceback
import uuid
from datetime import datetime, timezone

from src.graph import triage_app

# ── Log directory ────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(ROOT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def _generate_ticket_id() -> str:
    """Generate a unique ticket ID: MT-XXXXXXXX."""
    random_part = uuid.uuid4().hex[:8].upper()
    return f"MT-{random_part}"


def _safe_serialize(obj):
    """Make objects JSON-serializable."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, set):
        return list(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return str(obj)


def _write_log(ticket_id: str, log_data: dict):
    """Write a run log to logs/ as a JSON file."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{ticket_id}.json"
    filepath = os.path.join(LOG_DIR, filename)
    try:
        with open(filepath, "w") as f:
            json.dump(log_data, f, indent=2, default=_safe_serialize)
    except Exception as e:
        print(f"[LOG ERROR] Failed to write {filepath}: {e}")


def _build_run_log(
    ticket_id: str,
    patient_id: str,
    raw_message: str,
    agent_trace: list[dict],
    final_state: dict,
    error: str | None = None,
    elapsed_ms: float = 0,
) -> dict:
    """Build the full run log structure."""
    return {
        "ticket_id": ticket_id,
        "patient_id": patient_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_ms": round(elapsed_ms, 1),
        "raw_message_length": len(raw_message),
        "error": error,
        "agent_trace": agent_trace,
        "final_state": {
            "is_emergency": final_state.get("is_emergency"),
            "emergency_type": final_state.get("emergency_type"),
            "detection_method": final_state.get("detection_method"),
            "category": final_state.get("category"),
            "acuity": final_state.get("acuity"),
            "sentiment": final_state.get("sentiment"),
            "classifier_confidence": final_state.get("classifier_confidence"),
            "injection_score": final_state.get("injection_score"),
            "retrieval_top_score": final_state.get("retrieval_top_score"),
            "retrieved_kb_ids": [
                c.get("kb_id") for c in final_state.get("retrieved_chunks", [])
            ],
            "safe_to_send": final_state.get("safe_to_send"),
            "blocked_rules": final_state.get("blocked_rules"),
            "escalation_reason": final_state.get("escalation_reason"),
            "draft_iteration": final_state.get("draft_iteration"),
            "phi_flags_input": final_state.get("phi_flags_input"),
            "phi_details_input": final_state.get("phi_details_input", []),
            "phi_flags_output": final_state.get("phi_flags_output"),
            "phi_details_output": final_state.get("phi_details_output", []),
            "pipeline_path": final_state.get("pipeline_path"),
            "errors": final_state.get("errors", []),
            "action_taken": final_state.get("audit_log", {}).get("action_taken"),
        },
        "draft_response_preview": (final_state.get("final_response") or "")[:500],
    }


def run_pipeline(
    message_text: str,
    patient_id: str = "anonymous",
    thread_id: str | None = None,
) -> dict:
    """
    Process a patient message through the full triage pipeline.

    Args:
        message_text: Raw patient message text.
        patient_id: Patient identifier (default "anonymous").
        thread_id: Optional LangGraph thread ID for checkpointing.

    Returns:
        The final MedTriageState dict with all fields populated.
    """
    ticket_id = _generate_ticket_id()

    if thread_id is None:
        thread_id = str(uuid.uuid4())

    initial_state = {
        "ticket_id": ticket_id,
        "raw_message": message_text,
        "patient_id": patient_id,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "errors": [],
    }

    config = {"configurable": {"thread_id": thread_id}}

    start = datetime.now(timezone.utc)
    error_msg = None
    result = initial_state

    try:
        result = triage_app.invoke(initial_state, config=config)
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        result["errors"] = result.get("errors", []) + [str(e)]

    elapsed = (datetime.now(timezone.utc) - start).total_seconds() * 1000

    log_data = _build_run_log(
        ticket_id=ticket_id,
        patient_id=patient_id,
        raw_message=message_text,
        agent_trace=[],
        final_state=result,
        error=error_msg,
        elapsed_ms=elapsed,
    )
    _write_log(ticket_id, log_data)

    return result


def stream_pipeline(
    message_text: str,
    patient_id: str = "anonymous",
    thread_id: str | None = None,
):
    """
    Stream a patient message through the pipeline, yielding
    updates as each agent completes. Logs the full run to disk.

    Yields:
        Tuples of (node_name, partial_state_update) for each
        agent that runs.
    """
    ticket_id = _generate_ticket_id()

    if thread_id is None:
        thread_id = str(uuid.uuid4())

    initial_state = {
        "ticket_id": ticket_id,
        "raw_message": message_text,
        "patient_id": patient_id,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
        "errors": [],
    }

    config = {"configurable": {"thread_id": thread_id}}

    start = datetime.now(timezone.utc)
    agent_trace = []
    accumulated_state = dict(initial_state)
    error_msg = None

    try:
        for event in triage_app.stream(initial_state, config=config):
            for node_name, state_update in event.items():
                # Record agent trace
                agent_step = {
                    "agent": node_name,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "output_keys": list(state_update.keys()),
                }

                # Capture key metrics per agent (safe metadata only)
                if node_name == "safety_triage":
                    agent_step["is_emergency"] = state_update.get("is_emergency")
                    agent_step["emergency_type"] = state_update.get("emergency_type")
                    agent_step["detection_method"] = state_update.get("detection_method")
                elif node_name == "emergency_resp":
                    agent_step["pipeline_path"] = "emergency"
                elif node_name == "security_in":
                    agent_step["phi_flags"] = state_update.get("phi_flags_input", [])
                    agent_step["phi_details"] = state_update.get("phi_details_input", [])
                    agent_step["injection_score"] = state_update.get("injection_score")
                elif node_name == "classifier":
                    agent_step["category"] = state_update.get("category")
                    agent_step["acuity"] = state_update.get("acuity")
                    agent_step["confidence"] = state_update.get("classifier_confidence")
                elif node_name == "retriever":
                    agent_step["chunks_returned"] = len(state_update.get("retrieved_chunks", []))
                    agent_step["top_score"] = state_update.get("retrieval_top_score")
                elif node_name == "drafter":
                    agent_step["iteration"] = state_update.get("draft_iteration")
                    agent_step["response_length"] = len(state_update.get("draft_response", ""))
                elif node_name == "critic":
                    agent_step["safe_to_send"] = state_update.get("safe_to_send")
                    agent_step["blocked_rules"] = state_update.get("blocked_rules")
                elif node_name == "security_out":
                    agent_step["phi_in_output"] = state_update.get("phi_flags_output", [])
                    agent_step["phi_details_output"] = state_update.get("phi_details_output", [])

                agent_trace.append(agent_step)
                accumulated_state.update(state_update)
                yield node_name, state_update

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        accumulated_state["errors"] = accumulated_state.get("errors", []) + [str(e)]

    elapsed = (datetime.now(timezone.utc) - start).total_seconds() * 1000

    log_data = _build_run_log(
        ticket_id=ticket_id,
        patient_id=patient_id,
        raw_message=message_text,
        agent_trace=agent_trace,
        final_state=accumulated_state,
        error=error_msg,
        elapsed_ms=elapsed,
    )
    _write_log(ticket_id, log_data)
