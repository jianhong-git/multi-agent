# Multi-Agent Financial Advisory System

Multi-agent system using **LangGraph**, **Pydantic V2**, **Strategy Pattern**, and **async concurrency**.

---

## Quick Start

```bash
# Setup (Python 3.9+)
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run
python main.py balanced              # Single profile
python main.py all                   # Compare 3 profiles
python main.py balanced --interactive  # Client interactive mode
python main.py balanced --hitl         # Advisor review mode

# Test
pytest                               # 199 tests, 95% coverage
```

---

## Architecture

**Three Agents:**
- **Client**: Generates queries, evaluates advice
- **Advisor**: Orchestrates, applies guardrails (sole interface)
- **Analyst**: Concurrent research (internet + KB via `asyncio.gather`)

**Flow:**
`Client Query -> Advisor Task -> Analyst Research -> Advisor Respond -> Evaluate (satisfied? -> Conclusion : Loop)`

**LangGraph**: 7 nodes, conditional routing, max 5 iterations

---

## Key Features

**Design Patterns:**
- Strategy Pattern: `AdvisorStrategy` (ABC) -> `RiskBasedAdvisorStrategy`
- Dependency Injection: Tools/strategies injected into agents
- State Machine: LangGraph with Pydantic V2 (14-field TypedDict)

**Engineering:**
- Pydantic V2: All models (46 field validators across messages + profiles)
- Async: `asyncio.gather()` for parallel tool execution
- Guardrails: 24 regex patterns filter prohibited language, replace with `[FILTERED]`
- Citations: KB (relevance=1.0), Internet (relevance=0.7)
- HITL: Optional human review breakpoint

**Testing**: 95% coverage, 199 tests across 13 test files

---

## Project Structure

```
src/
├── models/         # State (14 fields), Messages (7 classes), Profiles (Pydantic V2)
├── agents/         # Client, Advisor, Analyst
├── strategies/     # base.py (ABC), risk_based.py (concrete)
├── tools/          # internet_search.py (2s timeout), knowledge_store.py
├── compliance/     # validators.py (5 stub validators)
├── guardrails.py   # ContentFilter (24 patterns)
├── graph.py        # LangGraph (7 nodes)
└── utils.py

tests/              # 13 files, 199 tests
main.py             # Entry point (3 pre-configured profiles + CLI)
knowledge_base.json # 10 financial topics
```

---

## Sample Profiles

- **Conservative Carol** (55, low risk, $370k assets) → 70% bonds, 30% stocks
- **Balanced Ben** (35, medium risk, $130k assets) → 60% stocks, 40% bonds
- **Aggressive Amy** (28, high risk, $45k assets) → 85% stocks, 15% bonds

Run `python main.py all` to compare recommendations side by side.

---

## CLI Options

```bash
python main.py <profile> [options]
```

**Profiles**: `conservative` | `balanced` | `aggressive` | `all`

**Options**:
- `--interactive`: Client interactive mode — type your own follow-up questions
- `--no-follow-ups`: Single iteration only (no follow-ups)
- `--hitl`: Human-in-the-loop mode — review recommendations before sending
- `--save FILE`: Save output to JSON file

### Mode Comparison

| Mode | When You Interact | What You Do | Use Case |
| :--- | :--- | :--- | :--- |
| **Interactive** (`--interactive`) | AFTER recommendation is shown | Ask follow-up questions as the client | Exploratory |
| **HITL** (`--hitl`) | BEFORE recommendation reaches client | Review/approve/reject advisor's response | Compliance/Safety |
| **Automated** (default) | Never | System uses pre-defined follow-ups | Demo, comparison, automated testing |

**Key Differences:**
- **Interactive**: You ARE the client → ask questions after seeing advice
- **HITL**: You REVIEW for the client → approve/reject before client sees it

---

## Testing

```bash
pytest                                   # All 199 tests
pytest --cov=src                         # With coverage report
pytest tests/test_compliance.py -v       # Compliance validators only
pytest tests/test_integration.py -v      # Full pipeline tests
```

**Test Breakdown** (199 tests across 13 files):

| File | Tests | Coverage Area |
| :--- | :---: | :--- |
| `test_models.py` | 19 | Pydantic V2 validation |
| `test_guardrails.py` | 12 | 24 regex pattern matching |
| `test_strategies.py` | 23 | Strategy methods (research, goals, queries) |
| `test_agents.py` | 20 | Client, Advisor, Analyst behaviour |
| `test_tools.py` | 20 | Internet search & knowledge store |
| `test_tools_edge_cases.py` | 17 | Tool error handling & edge cases |
| `test_integration.py` | 14 | Full agent pipeline loops |
| `test_graph.py` | 21 | LangGraph node functions & routing |
| `test_multi_iteration.py` | 11 | Follow-up conversation flows |
| `test_conclusion.py` | 10 | ConversationConclusion generation |
| `test_edge_cases.py` | 6 | Cross-cutting edge cases |
| `test_utils.py` | 5 | Logger setup |
| `test_compliance.py` | 21 | 5 compliance validators |

---

## LangGraph Nodes

```
client_query_node    → generates initial/follow-up query, handles interactive input
advisor_task_node    → translates query to AnalystTask via strategy
analyst_research_node → concurrent internet + KB search (asyncio.gather)
advisor_respond_node  → formulates recommendation, applies guardrails, prints output
hitl_review_node     → optional human approval gate
evaluate_node        → checks goal satisfaction, increments iteration counter
conclusion_node      → produces ConversationConclusion with metrics
```

**Conditional routing:**
- `client_query` → `conclusion` (if resolved) or `advisor_task`
- `evaluate` → `conclusion` (if resolved) or `client_query`

---

## Dependencies

- **Core**: `langgraph`, `langchain-core`, `pydantic>=2.0`, `httpx`, `duckduckgo-search`
- **Testing**: `pytest`, `pytest-asyncio`, `pytest-mock`, `pytest-cov`

No API keys required — works offline using the local knowledge base.

---

## ⚠️ Production Considerations

**This is a demo. NOT production-ready.**

**Compliance Stubs Included** (showing awareness):
- `src/compliance/validators.py` — 5 validators: PII redaction, prompt injection detection, topic compliance, suitability check, disclaimer injection
- `tests/test_compliance.py` — 21 tests passing
- Run: `pytest tests/test_compliance.py -v`

**Critical Missing for Production:**
- 🔴 Authentication, encryption, audit trails
- 🔴 PII protection (stub only, not integrated into pipeline)
- 🔴 Off-topic filtering (accepts any question)
- 🔴 Legal disclaimers (requires legal review before deployment)
- 🔴 Rate limiting and abuse prevention

**Estimated production timeline**: 4–5 weeks with legal/security review
