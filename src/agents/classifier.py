"""
Meridian Health MedTriage — Classifier Agent (Agent 2)

Reads the sanitized patient message and produces a structured classification:
category, acuity, sentiment, confidence, and reasoning.
Uses Claude Haiku at temperature 0.0 for deterministic results.

Acts as a second-layer safety net: if it classifies Emergency,
the message is force-escalated even though Agent 0 cleared it.
"""

import os
from typing import Literal

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from src.utils.models import get_fast_llm, invoke_structured_with_retry


# ── Load classifier prompt ───────────────────────────────────
_PROMPT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "prompts", "classifier.md"
)
with open(_PROMPT_PATH, "r") as f:
    CLASSIFIER_SYSTEM_PROMPT = f.read()

# Confidence threshold — below this, message is flagged for clinician triage
CONFIDENCE_THRESHOLD = int(os.environ.get("CLASSIFIER_CONFIDENCE_THRESHOLD", "70"))


# ── Structured output schema ────────────────────────────────
class ClassificationResult(BaseModel):
    category: Literal["Emergency", "Clinical", "Administrative", "General"] = Field(
        description="Message category"
    )
    acuity: Literal["Critical", "High", "Medium", "Low"] = Field(
        description="Acuity level"
    )
    sentiment: Literal["Angry", "Distressed", "Neutral", "Positive"] = Field(
        description="Patient sentiment"
    )
    confidence: int = Field(ge=0, le=100, description="Classification confidence 0-100")
    reasoning: str = Field(description="Short explanation for the audit log")


def classify_message(state: dict) -> dict:
    """
    Classifier Agent node function.

    Reads the wrapped payload from state and produces a structured
    classification with category, acuity, sentiment, and confidence.

    Args:
        state: Current MedTriageState dict

    Returns:
        Partial state update with classification fields.
    """
    wrapped_payload = state.get("wrapped_payload", "")
    errors = list(state.get("errors", []))

    try:
        llm = get_fast_llm()
        result = invoke_structured_with_retry(
            llm=llm,
            messages=[
                SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
                HumanMessage(content=f"Classify this patient message:\n\n{wrapped_payload}"),
            ],
            schema=ClassificationResult,
        )

        return {
            "category": result["category"],
            "acuity": result["acuity"],
            "sentiment": result["sentiment"],
            "classifier_confidence": result["confidence"],
            "classifier_reasoning": result["reasoning"],
            "errors": errors,
        }

    except Exception as e:
        # Classification failure → low confidence forces clinician triage
        errors.append(f"classifier_error: {type(e).__name__}")
        return {
            "category": "Clinical",
            "acuity": "High",
            "sentiment": "Neutral",
            "classifier_confidence": 0,
            "classifier_reasoning": f"Classification failed: {type(e).__name__}",
            "errors": errors,
        }
