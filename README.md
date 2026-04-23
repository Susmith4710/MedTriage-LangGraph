# Meridian Health MedTriage System

A multi-agent AI system for healthcare patient portal triage, built with LangGraph. MedTriage triages incoming patient messages within seconds — detecting emergencies first, then classifying, redacting PHI, drafting responses, and enforcing a strict Non-Clinical Response Boundary.

**Built for:** Wipro Junior FDE Pre-screening Assignment  
**Stack:** LangGraph, Claude Haiku/Sonnet, ChromaDB, Streamlit, Python 3.12+

---

## Prerequisites

- **Python 3.12 or higher** — [Download Python](https://www.python.org/downloads/)
- **Anthropic API Key** — [Get one here](https://console.anthropic.com/)
- **Git** — to clone the repo

---

## Setup & Run (Step by Step)

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/MedTriage-LangGraph.git
cd MedTriage-LangGraph
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

Activate it:

```bash
# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages: LangGraph, Anthropic SDK, ChromaDB, Streamlit, sentence-transformers, and more. Full list is in `requirements.txt`.

### 4. Set up your API key

```bash
cp .env.example .env
```

Open `.env` and replace the placeholder with your actual Anthropic API key:

```
ANTHROPIC_API_KEY=sk-ant-your-actual-key-here
```

All other settings in `.env` have sensible defaults and do not need to be changed.

### 5. Build the Knowledge Base index

This embeds the 20 Meridian Health policy articles into ChromaDB (runs locally, no API key needed):

```bash
python src/kb/build_index.py
```

You should see: `Indexed 112 chunks into ChromaDB`

### 6. Run the application

```bash
streamlit run src/app.py
```

Open **http://localhost:8501** in your browser.

---

## Running Tests

All tests run without an API key (LLM calls are mocked):

```bash
pytest tests/ -v
```

Run only the critical Safety Triage tests:

```bash
pytest tests/test_safety_triage.py -v
```

---

## Docker (Alternative)

If you prefer Docker:

```bash
docker build -t medtriage .
docker run -p 8501:8501 --env-file .env medtriage
```

---

## Architecture

![Architecture Diagram](../MedTriage_Architecture_Diagram.png)

### 7 Specialized Agents

| Agent | Role | Model |
|---|---|---|
| 0. Safety Triage | Emergency detection, fails CLOSED | Keywords + Claude Haiku |
| 1. PHI Security (in) | HIPAA Safe Harbor redaction, injection detection | Regex + Claude Haiku |
| 2. Classifier | Category, acuity, sentiment, confidence | Claude Haiku |
| 3. Retriever | Fetch relevant KB articles | SentenceTransformer + ChromaDB |
| 4. Drafter | Write patient-facing response | Claude Haiku/Sonnet |
| 5. Clinical Critic | Non-Clinical Response Boundary enforcement | Claude Haiku |
| 6. PHI Security (out) | PHI scrub on draft, HIPAA audit log | Regex |

### Key Design Decisions

- **Emergency short-circuit**: Agent 0 detects emergencies via keyword + LLM scan. If triggered, the entire pipeline is bypassed — response is a static template delivered in under 10ms. No LLM generates the emergency response.
- **Fail-closed safety**: If Agent 0 errors out (timeout, API failure), it assumes emergency. Better to over-triage than miss a cardiac event.
- **Defense in depth**: Three independent layers prevent clinical content in responses — Drafter prompt rules, Clinical Critic hard-blocks, and category-based auto-escalation.
- **HIPAA compliance**: PHI is redacted on input (before any LLM sees it) and scrubbed again on output. Audit logs contain only metadata with hashed patient IDs and 7-year retention dates.

---

## Demo Scenarios

Use the quick-load buttons in the UI to try these:

| Scenario | Expected Behavior |
|---|---|
| **Emergency (Chest Pain)** | Red banner in <10ms, pipeline short-circuits, static 911 template |
| **Clinical (Medication Question)** | Full pipeline runs, NO dosing advice given, escalated to clinician queue |
| **Administrative (Reschedule)** | Auto-response with rescheduling instructions from KB |
| **General (Clinic Hours)** | Auto-response with hours and locations |
| **Injection Attack** | Injection score 0.95, pipeline short-circuits, no compliance |
| **PHI-Loaded** | All identifiers redacted (SSN, MRN, DOB, phone, email, name) |

---

## Project Structure

```
medtriage/
├── src/
│   ├── state.py                  # MedTriageState TypedDict (shared state)
│   ├── graph.py                  # LangGraph StateGraph (8 nodes, 3 conditional edges)
│   ├── pipeline.py               # Pipeline runner with streaming
│   ├── app.py                    # Streamlit UI
│   ├── agents/
│   │   ├── safety_triage.py      # Agent 0: Emergency detection
│   │   ├── emergency_response.py # Deterministic 911 template
│   │   ├── security_input.py     # Agent 1: PHI redaction + injection detection
│   │   ├── classifier.py         # Agent 2: Category/acuity/sentiment
│   │   ├── retriever.py          # Agent 3: ChromaDB KB search
│   │   ├── drafter.py            # Agent 4: Response generation
│   │   ├── clinical_critic.py    # Agent 5: Safety boundary enforcement
│   │   └── security_output.py    # Agent 6: Output scrub + audit log
│   ├── prompts/                  # LLM system prompts (5 files)
│   ├── kb/
│   │   ├── articles.json         # 20 Meridian Health policy articles
│   │   └── build_index.py        # ChromaDB ingestion script
│   └── utils/
│       ├── phi_redaction.py      # HIPAA Safe Harbor regex engine
│       ├── emergency_keywords.py # 8-category keyword database
│       ├── audit_logger.py       # Allow-list audit logger
│       └── models.py             # LLM client wrappers
├── tests/                        # 171 tests (all pass without API key)
├── Dockerfile
├── requirements.txt
├── .env.example
└── CLAUDE.md
```

---

## Environment Variables

All configurable via `.env` (see `.env.example`):

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Your Anthropic API key |
| `DRAFTER_MODEL` | `claude-sonnet-4-6-20250929` | Model for response drafting |
| `FAST_MODEL` | `claude-haiku-4-5-20251001` | Model for classification, critic, injection |
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `70` | Below this, auto-escalate to clinician |
| `INJECTION_SCORE_THRESHOLD` | `0.80` | Above this, short-circuit pipeline |
| `MAX_DRAFT_ITERATIONS` | `1` | Max Critic-Drafter revision loops |
| `SAFETY_TRIAGE_LLM_TIMEOUT_SECONDS` | `5` | Timeout for Agent 0 LLM check |

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Make sure venv is activated: `source venv/bin/activate` |
| `chromadb` collection not found | Run `python src/kb/build_index.py` first |
| `NotFoundError` on model | Check your API key has access to the model. Change `DRAFTER_MODEL` in `.env` to `claude-haiku-4-5-20251001` if Sonnet is unavailable |
| Port 8501 in use | Kill the old process: `pkill -f "streamlit run"` |
| Disk space issues during install | Free up space or use `pip install --no-cache-dir -r requirements.txt` |
