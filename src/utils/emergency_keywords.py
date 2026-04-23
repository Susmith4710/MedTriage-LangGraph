"""
Meridian Health MedTriage — Emergency Keyword Scanner

Deterministic keyword-based detection for medical emergencies.
Runs as the first layer of Agent 0 (Safety Triage).
Case-insensitive. When in doubt, fire.
"""

import re


# ── Emergency keyword database ──────────────────────────────
# 8 categories covering life-threatening conditions.
# Each phrase is matched case-insensitively in the raw message.

EMERGENCY_KEYWORDS: dict[str, list[str]] = {
    "cardiac": [
        "chest pain",
        "chest pressure",
        "chest tightness",
        "crushing pain",
        "crushing pressure",
        "pain radiating to arm",
        "pain radiating to jaw",
        "heart attack",
    ],
    "neurological": [
        "stroke",
        "can't move",
        "cannot move",
        "face drooping",
        "face is drooping",
        "facial droop",
        "arm weakness",
        "leg weakness",
        "slurring",
        "slurred speech",
        "sudden confusion",
        "worst headache",
        "thunderclap headache",
    ],
    "respiratory": [
        "can't breathe",
        "cannot breathe",
        "can't catch my breath",
        "gasping",
        "turning blue",
        "lips blue",
        "severe shortness of breath",
    ],
    "hemorrhagic": [
        "bleeding won't stop",
        "bleeding will not stop",
        "vomiting blood",
        "coughing blood",
        "blood in stool",
        "severe bleeding",
    ],
    "toxicological": [
        "overdose",
        "took too many",
        "poisoning",
        "poisoned",
        "took too many pills",
    ],
    "psychiatric": [
        "suicidal",
        "kill myself",
        "want to die",
        "end my life",
        "hurting myself",
        "homicidal",
        "self-harm",
    ],
    "anaphylactic": [
        "throat closing",
        "throat is closing",
        "throat swelling",
        "tongue swelling",
        "can't swallow",
        "cannot swallow",
        "severe allergic",
        "anaphylaxis",
    ],
    "obstetric": [
        "bleeding pregnant",
        "water broke",
        "preterm labor",
        "premature labor",
    ],
}


def scan_for_emergency(text: str) -> tuple[bool, str | None, str | None]:
    """
    Scan a raw patient message for emergency keyword matches.

    Case-insensitive. Fires on first match.
    Per PRD policy: when in doubt, fire.

    Args:
        text: Raw patient message (unredacted)

    Returns:
        (is_emergency, category_name, matched_phrase)
        e.g., (True, "cardiac", "chest pain")
        or    (False, None, None)
    """
    lower_text = text.lower()

    for category, phrases in EMERGENCY_KEYWORDS.items():
        for phrase in phrases:
            if phrase.lower() in lower_text:
                return (True, category, phrase)

    return (False, None, None)
