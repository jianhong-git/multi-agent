# Architecture & Design Patterns

## Overview

The Multi-Agent Financial Advisory System is a **modular, async-first architecture** using **LangGraph** as the orchestration layer. It combines three autonomous agents with specialized responsibilities, coordinated via a state machine that implements the **Strategy Pattern** and **Dependency Injection**.

---

## Core Components

### 1. **Three-Agent Model**

#### **ClientAgent** (`src/agents/client.py`)
- **Role**: Represents the financial advisory client
- **Responsibilities**:
  - Generate initial queries from client profile
  - Generate follow-up queries based on unmet goals
  - Evaluate whether recommendations address all goals
- **Key Methods**:
  - `generate_initial_query()`: Creates opening query with profile info
  - `generate_follow_up_query()`: Detects unmet goals and formulates focused questions
  - `evaluate_recommendation()`: Checks if advice covers all objectives

#### **AdvisorAgent** (`src/agents/advisor.py`)
- **Role**: Orchestrator and guardrail enforcer (sole interface for recommendations)
- **Responsibilities**:
  - Convert client queries into research tasks (via injected strategy)
  - Formulate personalized recommendations from research
  - Apply compliance guardrails before returning advice
- **Key Methods**:
  - `create_analyst_task()`: Extracts search queries using strategy
  - `formulate_recommendation()`: Generates tailored advice + applies filters
- **Injected Dependencies**: `AdvisorStrategy`, `ContentFilter`

#### **AnalystAgent** (`src/agents/analyst.py`)
- **Role**: Concurrent research executor
- **Responsibilities**:
  - Execute multiple search queries in parallel
  - Aggregate results from internet + knowledge base
  - Create citations with relevance scores
- **Concurrency**: Uses `asyncio.gather()` to execute all queries simultaneously
- **Sources**:
  - Internet (DuckDuckGo, relevance=0.7)
  - Knowledge Base (internal JSON, relevance=1.0)

---

## Design Patterns

### **1. Strategy Pattern**
Located in `src/strategies/`

```
AdvisorStrategy (ABC)
├── should_request_research(query, profile) → bool
├── prioritize_goals(goals, profile) → List[str]
└── extract_search_queries(query, profile) → List[str]

RiskBasedAdvisorStrategy (Concrete)
└── Adapts behavior based on risk tolerance (low/medium/high) and age
```

**Benefits**:
- Easy to swap strategies without modifying advisor
- Testable in isolation
- Risk-aware query extraction

### **2. Dependency Injection**
Agents receive tools and strategies via constructor:

```python
advisor = AdvisorAgent(
    strategy=RiskBasedAdvisorStrategy(),
    guardrails=ContentFilter()
)

analyst = AnalystAgent(
    internet_tool=InternetSearchTool(),
    knowledge_tool=KnowledgeStoreTool()
)
```

**Benefits**:
- Loose coupling between components
- Easy to mock for testing
- Runtime flexibility

### **3. State Machine (LangGraph)**
Located in `src/graph.py`

**7 Nodes**:
1. `client_query_node`: Generate/receive client query
2. `advisor_task_node`: Convert query to search task
3. `analyst_research_node`: Execute concurrent research
4. `advisor_respond_node`: Formulate recommendation + apply guardrails
5. `hitl_review_node`: Optional human approval step
6. `evaluate_node`: Check client satisfaction
7. `conclusion_node`: Finalize session

**Flow Logic**:
```
START
  ↓
client_query_node
  ↓
[is_resolved=True?] ──→ conclusion_node → END
  ↓ NO
advisor_task_node
  ↓
analyst_research_node
  ↓
advisor_respond_node
  ↓
[hitl_enabled?] → hitl_review_node
  ↓ (approved or N/A)
evaluate_node
  ↓
[max_iterations reached?] → conclusion_node → END
  ↓ NO
[loop back to client_query_node]
```

**Conditional Routing**:
- If `is_resolved=True` → Conclusion
- If `max_iterations` exceeded → Conclusion
- If `hitl_enabled` and recommendation rejected → Loop to re-research
- Otherwise → Continue to evaluation

---

## Data Model

### **State** (`src/models/state.py`)
LangGraph **TypedDict** with 14 fields:

```python
class State(TypedDict):
    conversation_history: List[Dict]      # All messages so far
    client_profile: ClientProfile         # Client info
    current_query: ClientQuery            # Latest question
    current_task: AnalystTask            # Latest research task
    research_data: AnalystResponse       # Latest research results
    current_recommendation: AdvisorRecommendation  # Latest advice
    conclusion: ConversationConclusion   # Final session summary
    is_resolved: bool                    # Client satisfied?
    current_iteration: int               # Loop counter (1-based)
    max_iterations: int                  # Max allowed loops
    interactive_mode: bool               # User can input follow-ups?
    hitl_enabled: bool                   # Human review required?
    no_follow_ups: bool                  # Skip loops?
    error_message: Optional[str]         # Any error that occurred
```

### **Message Types** (`src/models/messages.py`)
- `ClientQuery`: Contains text, profile_name, is_follow_up flag
- `AnalystTask`: Contains search_queries, context, priority
- `AnalystResponse`: Contains internet_results, knowledge_base_results, citations
- `AdvisorRecommendation`: Contains formatted advice, guardrail_violations
- `ConversationConclusion`: Contains session summary, next steps

---

## Key Features

### **Concurrency & Performance**
- **Async/Await**: All I/O operations are non-blocking
- **Parallel Research**: All 4+ search queries execute simultaneously via `asyncio.gather()`
- **Timeout Management**: 2-second timeout on internet searches (prevents hanging)
- **Fast Execution**: Typical session completes in 2-3 seconds

### **Security & Compliance**
- **Guardrails**: 24 regex patterns filter prohibited language → replaced with `[FILTERED]`
- **PII Detection**: Detects and redacts SSN, email, phone, credit cards
- **Prompt Injection Prevention**: 5 patterns detect jailbreak attempts
- **Topic Compliance**: Validates content relevance to allowed topics
- **Suitability Checks**: Prevents unsuitable advice for risk profile

### **Observability**
- **Structured Logging**: Info + debug levels via `setup_logger()`
- **Iteration Tracking**: Logs iteration count, violations, sources
- **Error Messages**: Graceful degradation with informative errors

---

## Dependencies

### **Core**
- `langgraph`: State machine orchestration
- `langchain-core`: Base abstractions
- `pydantic>=2.0.0`: Data validation + field validators

### **Tools**
- `ddgs>=5.0.0`: DuckDuckGo search (deprecated package removed)
- `httpx>=0.27.0`: Async HTTP client

### **Testing**
- `pytest>=8.0.0`, `pytest-asyncio>=0.23.0`, `pytest-cov>=4.1.0`, `pytest-mock>=3.14.0`

---

## Running the System

```bash
# Single profile (no follow-ups)
python main.py balanced --no-follow-ups

# Interactive mode (user provides follow-ups)
python main.py balanced --interactive

# Human-in-the-loop review
python main.py balanced --hitl

# Compare all profiles
python main.py all
```

---

## Future Extensibility

### Easy to Add
1. **New Strategies**: Implement `AdvisorStrategy` interface
2. **New Tools**: Add to tools/ and inject into AnalystAgent
3. **Custom Guardrails**: Extend `ContentFilter` with additional patterns
4. **LLM Integration**: Replace strategy logic with LLM-powered extraction

### Architectural Strengths
- ✅ Clear boundaries between agents
- ✅ Pluggable strategies and tools
- ✅ State machine makes control flow explicit
- ✅ Pydantic validation ensures data integrity
- ✅ Async-first design scales to high concurrency
