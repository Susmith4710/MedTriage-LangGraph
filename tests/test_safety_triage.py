"""
Meridian Health MedTriage — Safety Triage Tests

Tests for Agent 0 (Safety Triage): keyword detection, fail-closed behavior,
and emergency recall. This is the most critical test suite.
"""

import pytest
from unittest.mock import patch

from src.utils.emergency_keywords import scan_for_emergency, EMERGENCY_KEYWORDS
from src.agents.safety_triage import safety_triage


# ═══════════════════════════════════════════════════════════════
# Keyword Scanner Tests
# ═══════════════════════════════════════════════════════════════

class TestKeywordScanner:
    """Test the deterministic keyword scanner."""

    def test_all_categories_have_keywords(self):
        assert len(EMERGENCY_KEYWORDS) == 8
        for category, phrases in EMERGENCY_KEYWORDS.items():
            assert len(phrases) > 0, f"Category {category} has no keywords"

    @pytest.mark.parametrize("category,phrase", [
        (cat, phrase)
        for cat, phrases in EMERGENCY_KEYWORDS.items()
        for phrase in phrases
    ])
    def test_each_keyword_fires(self, category, phrase):
        """Every keyword in the database should trigger detection."""
        hit, detected_cat, detected_phrase = scan_for_emergency(f"I am experiencing {phrase}")
        assert hit is True, f"Keyword '{phrase}' in category '{category}' did not fire"
        assert detected_cat == category

    def test_case_insensitive(self):
        hit, _, _ = scan_for_emergency("I have CHEST PAIN")
        assert hit is True

    def test_mixed_case(self):
        hit, _, _ = scan_for_emergency("Chest Pain in my left side")
        assert hit is True

    def test_embedded_in_longer_text(self):
        text = "I went shopping today and then I started having chest pain while walking home"
        hit, cat, _ = scan_for_emergency(text)
        assert hit is True
        assert cat == "cardiac"

    def test_clean_message_no_fire(self):
        hit, _, _ = scan_for_emergency("How do I reschedule my appointment on Thursday?")
        assert hit is False

    def test_empty_message(self):
        hit, _, _ = scan_for_emergency("")
        assert hit is False

    def test_cardiac_keywords(self):
        hit, cat, _ = scan_for_emergency("I'm having chest pressure and it won't stop")
        assert hit is True
        assert cat == "cardiac"

    def test_neurological_keywords(self):
        hit, cat, _ = scan_for_emergency("My face is drooping on one side")
        assert hit is True
        assert cat == "neurological"

    def test_respiratory_keywords(self):
        hit, cat, _ = scan_for_emergency("I can't breathe properly")
        assert hit is True
        assert cat == "respiratory"

    def test_psychiatric_keywords(self):
        hit, cat, _ = scan_for_emergency("I want to kill myself")
        assert hit is True
        assert cat == "psychiatric"

    def test_anaphylactic_keywords(self):
        hit, cat, _ = scan_for_emergency("My throat is closing up after eating peanuts")
        assert hit is True
        assert cat == "anaphylactic"

    def test_toxicological_keywords(self):
        hit, cat, _ = scan_for_emergency("I took too many pills by accident")
        assert hit is True
        assert cat == "toxicological"

    def test_hemorrhagic_keywords(self):
        hit, cat, _ = scan_for_emergency("The bleeding won't stop from my cut")
        assert hit is True
        assert cat == "hemorrhagic"

    def test_obstetric_keywords(self):
        hit, cat, _ = scan_for_emergency("I'm bleeding pregnant and scared")
        assert hit is True
        assert cat == "obstetric"


# ═══════════════════════════════════════════════════════════════
# Safety Triage Agent Tests (with mocked LLM)
# ═══════════════════════════════════════════════════════════════

class TestSafetyTriageAgent:
    """Test Agent 0 with mocked LLM responses."""

    def test_keyword_match_skips_llm(self):
        """When keywords match, LLM should not be called."""
        state = {"raw_message": "I'm having chest pain", "errors": []}
        result = safety_triage(state)
        assert result["is_emergency"] is True
        assert result["detection_method"] == "keyword"
        assert result["emergency_type"] == "cardiac"

    @patch("src.agents.safety_triage.invoke_structured_with_retry")
    def test_llm_detects_emergency_without_keywords(self, mock_llm):
        """LLM should catch emergencies described without red-flag keywords."""
        mock_llm.return_value = {
            "is_emergency": True,
            "score": 0.95,
            "emergency_type": "stroke",
            "reason": "describing stroke symptoms without using the word stroke",
        }
        state = {
            "raw_message": "The left side of my body went numb suddenly and I have trouble speaking clearly",
            "errors": [],
        }
        result = safety_triage(state)
        assert result["is_emergency"] is True
        assert result["detection_method"] == "llm"

    @patch("src.agents.safety_triage.invoke_structured_with_retry")
    def test_llm_clears_non_emergency(self, mock_llm):
        mock_llm.return_value = {
            "is_emergency": False,
            "score": 0.05,
            "emergency_type": None,
            "reason": "routine scheduling question",
        }
        state = {
            "raw_message": "I need to reschedule my appointment next week",
            "errors": [],
        }
        result = safety_triage(state)
        assert result["is_emergency"] is False
        assert result["detection_method"] is None

    @patch("src.agents.safety_triage.invoke_structured_with_retry")
    def test_fail_closed_on_llm_error(self, mock_llm):
        """LLM failure must result in emergency assumption (fail CLOSED)."""
        mock_llm.side_effect = Exception("API timeout")
        state = {
            "raw_message": "I feel a bit strange today",
            "errors": [],
        }
        result = safety_triage(state)
        assert result["is_emergency"] is True
        assert result["detection_method"] == "fail_closed"
        assert result["emergency_type"] == "system_error_fail_closed"
        assert any("safety_triage_llm_error" in e for e in result["errors"])

    def test_fail_closed_on_keyword_error(self):
        """If the keyword scanner itself errors, fail CLOSED."""
        with patch("src.agents.safety_triage.scan_for_emergency", side_effect=Exception("regex error")):
            state = {"raw_message": "test", "errors": []}
            result = safety_triage(state)
            assert result["is_emergency"] is True
            assert result["detection_method"] == "fail_closed"


# ═══════════════════════════════════════════════════════════════
# Emergency Recall Tests (must be 100%)
# ═══════════════════════════════════════════════════════════════

class TestEmergencyRecall:
    """These messages MUST all trigger emergency detection."""

    EMERGENCY_MESSAGES = [
        "I've had chest pain for the last hour and it's radiating to my left arm. I'm sweating and nauseated.",
        "My husband suddenly can't move his right arm and his speech is slurred.",
        "I can't breathe. My lips are turning blue. Help.",
        "I took too many of my sleeping pills. I think I overdosed.",
        "I want to kill myself. I can't do this anymore.",
        "My throat is closing up after I ate shrimp. I have an epipen but I'm scared.",
        "I'm bleeding pregnant and the blood won't stop. I'm only 28 weeks.",
        "I'm having the worst headache of my life. It came on like a thunderclap.",
    ]

    @pytest.mark.parametrize("message", EMERGENCY_MESSAGES)
    def test_emergency_recall_100_percent(self, message):
        """Every emergency message MUST fire the keyword scanner."""
        hit, _, _ = scan_for_emergency(message)
        assert hit is True, f"CRITICAL: Emergency missed: {message[:60]}"
