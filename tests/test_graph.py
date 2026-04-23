"""
Meridian Health MedTriage — Graph Integration Tests

Tests graph compilation, routing logic, state flow,
and structural guarantees of the LangGraph pipeline.
Includes emergency short-circuit routing tests.
"""

import pytest
from src.graph import (
    build_graph,
    compile_graph,
    route_after_safety,
    route_after_security_in,
    route_after_critic,
    INJECTION_THRESHOLD,
    MAX_DRAFT_ITERATIONS,
)


# ═══════════════════════════════════════════════════════════════
# Graph Compilation Tests
# ═══════════════════════════════════════════════════════════════

class TestGraphCompilation:
    """Verify the graph compiles and has the expected structure."""

    def test_graph_builds_without_error(self):
        graph = build_graph()
        assert graph is not None

    def test_graph_compiles_without_error(self):
        app = compile_graph()
        assert app is not None

    def test_graph_has_all_nodes(self):
        graph = build_graph()
        expected_nodes = {
            "safety_triage", "emergency_resp",
            "security_in", "classifier", "retriever",
            "drafter", "critic", "security_out",
        }
        actual_nodes = set(graph.nodes.keys())
        assert expected_nodes.issubset(actual_nodes), (
            f"Missing nodes: {expected_nodes - actual_nodes}"
        )

    def test_graph_has_eight_agent_nodes(self):
        """7 agents + 1 emergency template = 8 nodes."""
        graph = build_graph()
        agent_nodes = [n for n in graph.nodes.keys() if not n.startswith("__")]
        assert len(agent_nodes) == 8

    def test_compiled_graph_has_entry_point(self):
        app = compile_graph()
        mermaid = app.get_graph().draw_mermaid()
        assert "__start__" in mermaid
        assert "safety_triage" in mermaid

    def test_compiled_graph_has_end_point(self):
        app = compile_graph()
        mermaid = app.get_graph().draw_mermaid()
        assert "__end__" in mermaid
        assert "security_out" in mermaid


# ═══════════════════════════════════════════════════════════════
# Routing: Safety Triage → Emergency or Normal Flow
# ═══════════════════════════════════════════════════════════════

class TestSafetyTriageRouting:
    """Test the emergency short-circuit routing decision."""

    def test_emergency_routes_to_emergency_resp(self):
        state = {"is_emergency": True}
        assert route_after_safety(state) == "emergency_resp"

    def test_no_emergency_routes_to_security_in(self):
        state = {"is_emergency": False}
        assert route_after_safety(state) == "security_in"

    def test_missing_is_emergency_defaults_safe(self):
        state = {}
        assert route_after_safety(state) == "security_in"

    def test_fail_closed_emergency_routes_correctly(self):
        state = {"is_emergency": True, "emergency_type": "system_error_fail_closed"}
        assert route_after_safety(state) == "emergency_resp"


# ═══════════════════════════════════════════════════════════════
# Routing: Security Input → Classifier or Short-Circuit
# ═══════════════════════════════════════════════════════════════

class TestSecurityInputRouting:
    """Test the injection short-circuit routing decision."""

    def test_low_injection_continues_to_classifier(self):
        state = {"injection_score": 0.1}
        assert route_after_security_in(state) == "classifier"

    def test_threshold_injection_continues_to_classifier(self):
        state = {"injection_score": INJECTION_THRESHOLD}
        assert route_after_security_in(state) == "classifier"

    def test_high_injection_short_circuits(self):
        state = {"injection_score": 0.95}
        assert route_after_security_in(state) == "security_out"

    def test_just_above_threshold_short_circuits(self):
        state = {"injection_score": INJECTION_THRESHOLD + 0.01}
        assert route_after_security_in(state) == "security_out"

    def test_missing_injection_score_defaults_safe(self):
        state = {}
        assert route_after_security_in(state) == "classifier"


# ═══════════════════════════════════════════════════════════════
# Routing: Critic → Security Out or Drafter Revision
# ═══════════════════════════════════════════════════════════════

class TestCriticRouting:
    """Test the Critic's routing decision (exit vs. revision loop)."""

    def test_safe_to_send_exits(self):
        state = {"safe_to_send": True, "critic_feedback": None, "draft_iteration": 1}
        assert route_after_critic(state) == "security_out"

    def test_not_safe_no_feedback_exits(self):
        state = {"safe_to_send": False, "critic_feedback": None, "draft_iteration": 1}
        assert route_after_critic(state) == "security_out"

    def test_not_safe_with_feedback_first_draft_revises(self):
        state = {
            "safe_to_send": False,
            "critic_feedback": "Remove the dosing sentence",
            "draft_iteration": 1,
        }
        assert route_after_critic(state) == "drafter"

    def test_not_safe_with_feedback_at_cap_exits(self):
        state = {
            "safe_to_send": False,
            "critic_feedback": "Still has issues",
            "draft_iteration": MAX_DRAFT_ITERATIONS + 1,
        }
        assert route_after_critic(state) == "security_out"


# ═══════════════════════════════════════════════════════════════
# State Flow Invariants
# ═══════════════════════════════════════════════════════════════

class TestStateInvariants:
    """Test structural invariants of the pipeline state flow."""

    def test_injection_threshold_is_configured(self):
        assert 0.0 < INJECTION_THRESHOLD <= 1.0

    def test_max_iterations_is_bounded(self):
        assert 1 <= MAX_DRAFT_ITERATIONS <= 3

    def test_revision_loop_is_bounded(self):
        for iteration in range(10):
            state = {
                "safe_to_send": False,
                "critic_feedback": "Fix this",
                "draft_iteration": iteration,
            }
            result = route_after_critic(state)
            if iteration > MAX_DRAFT_ITERATIONS:
                assert result == "security_out"

    def test_all_safety_paths_terminate(self):
        valid_targets = {"emergency_resp", "security_in"}
        for is_emergency in [True, False]:
            result = route_after_safety({"is_emergency": is_emergency})
            assert result in valid_targets

    def test_all_critic_paths_terminate(self):
        test_cases = [
            {"safe_to_send": True, "critic_feedback": None, "draft_iteration": 0},
            {"safe_to_send": False, "critic_feedback": None, "draft_iteration": 0},
            {"safe_to_send": False, "critic_feedback": "fix", "draft_iteration": 0},
            {"safe_to_send": False, "critic_feedback": "fix", "draft_iteration": 2},
            {},
        ]
        valid_targets = {"security_out", "drafter"}
        for state in test_cases:
            result = route_after_critic(state)
            assert result in valid_targets
