# MedTriage - Claude Code Conventions

## Project Overview
Healthcare patient portal triage system with 7 LangGraph agents. Emergency detection is the critical path.

## Commands
- Run app: `streamlit run src/app.py` (from medtriage/ root)
- Build KB index: `python src/kb/build_index.py`
- Run tests: `pytest tests/ -v`
- Run safety tests only: `pytest tests/test_safety_triage.py -v`

## Architecture
- LangGraph StateGraph with 8 nodes (7 agents + emergency template)
- Sequential pipeline with 2 conditional branches (emergency short-circuit, critic revision)
- Shared state via MedTriageState TypedDict in src/state.py
- All agents communicate through state, no direct agent-to-agent calls

## Key Patterns
- Agent 0 (Safety Triage) runs on RAW text before PHI redaction — this is deliberate
- Agent 0 FAILS CLOSED on any error — assumes emergency
- PHI redaction uses regex (not LLM) for deterministic HIPAA compliance
- Output scrubber whitelists Meridian Health contact info
- Clinical/Emergency categories ALWAYS escalate (soft-block in critic)
- Drafter uses Claude Sonnet (temp 0.4), all other agents use Claude Haiku (temp 0.0)
- Local embeddings (all-MiniLM-L6-v2) — no OpenAI API key needed for retrieval

## Non-Clinical Response Boundary (6 rules — never violate)
1. No dosing instructions
2. No diagnoses
3. No lab value interpretation
4. No medication changes
5. No outcome predictions
6. No emergency minimization
