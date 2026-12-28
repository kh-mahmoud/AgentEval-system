# AgentEval — Refund Support Agent & Evaluation Harness

A LangGraph-based customer-support agent that handles refund requests, paired with a [DeepEval](https://deepeval.com/) test suite for measuring task completion, planning quality, step efficiency, and answer correctness.

## What it does

The agent validates the customer, inspects their purchase history, checks the 30-day refund window against today's date, computes the refund for **only** the requested items, and either issues a refund ticket or explains why the request is rejected.

```text
User request
    │
    ▼
LangGraph agent (ChatOpenAI → NVIDIA NIM)
    ├── get_user_purchase_history
    ├── get_today_date
    ├── calculate_right_refund
    └── issue_refund_ticket
    │
    ▼
Structured Answer (answer + conversation flag)
    │
    ▼
DeepEval metrics (LLM-as-judge → Gemini)
```

### Refund policy

| Rule | Behaviour |
| --- | --- |
| 30-day window | No refund for purchases older than 30 days, or dated in the future |
| Identity | Unknown username → report invalid username and ask for a valid one, without leaking purchase history |
| Item scope | Refund only the exact items requested |
| Ownership | Refund only items the customer actually purchased |
| Output | Either "a refund ticket with the amount of X was issued…" or "no refund will be issued because…" |

## Tech stack

| Layer | Technology |
| --- | --- |
| Language / package manager | Python 3.14 (`.python-version`), `uv` |
| Agent framework | LangChain 1.7+, LangGraph (`create_agent`, `InMemorySaver`, `JsonPlusSerializer`) |
| Agent model | `langchain-openai` `ChatOpenAI` → `qwen/qwen4-35b-a3b` on NVIDIA NIM (`https://integrate.api.nvidia.com/v1`) |
| Structured output | Pydantic (`Answer`, `PurchasedItem`) |
| Configuration | `python-dotenv` |
| Evaluation | DeepEval 4.3+ (`TaskCompletionMetric`, `PlanQualityMetric`, `StepEfficiencyMetric`, `GEval`, `EvaluationDataset`, `CallbackHandler`) |
| Eval judge | Gemini (`gemini/gemini-3.5-flash`) via LiteLLM 1.115+ and `GOOGLE_API_KEY` |
| Tracing | DeepEval / confident-trace LangChain + LangGraph instrumentation |

Dependencies are pinned in `pyproject.toml` and `uv.lock`.

## Project layout

```text
.
├── agent/
│   ├── agent.py        # create_agent, run_conversation(), compiled LangGraph agent
│   ├── models.py       # ChatOpenAI client (NVIDIA NIM)
│   ├── prompts.py      # agent_system_prompt with the refund policy
│   ├── tools.py        # 4 @tool functions
│   ├── objects.py      # Pydantic models: Answer, PurchasedItem
│   ├── data.py         # users_data: purchase history used by the tools
│   └── __init__.py
├── evaluations/
│   ├── dataset.py            # 10 goldens (EvaluationDataset)
│   ├── model.py              # eval_model string passed to DeepEval
│   ├── metrics.py            # all 4 metric definitions in one place
│   ├── run_all_metrics.py    # combined runner + per-metric score/pass/fail summary
│   ├── task_done.py          # TaskCompletionMetric runner
│   ├── plan_quality.py       # PlanQualityMetric runner
│   ├── step-efficiency.py    # StepEfficiencyMetric runner
│   └── answer_correctness.py # GEval ("Answer Correctness") runner
├── src/agent_eval/           # uv_build package stub (console script: agent-eval)
├── pyproject.toml
└── uv.lock
```

## Setup

```powershell
uv sync
```

Create a `.env` file in the project root (gitignored — never commit it):

```dotenv
NVIDIA_API_KEY=nvapi-...       # agent LLM (NVIDIA NIM)
GOOGLE_API_KEY=AIza...         # DeepEval LLM-as-judge (Gemini)
```

The agent and the evaluator use **separate keys/providers** on purpose: it keeps evaluation traffic from consuming the agent's NVIDIA rate limit.

## Using the agent

Interactive demo — uncomment the last line of `agent/agent.py` (`run_conversation()`), then:

```powershell
uv run python agent/agent.py
```

Or invoke the compiled agent directly:

```python
import sys
from pathlib import Path
from uuid import uuid7

sys.path.insert(0, str(Path("agent").resolve()))
from agent import agent

response = agent.invoke(
    {"messages": [{"role": "user", "content": "My username is user123. I want a refund for my book."}]},
    config={"configurable": {"thread_id": str(uuid7())}},
)
print(response["structured_response"].answer)
```

### Tools

| Tool | Purpose |
| --- | --- |
| `get_user_purchase_history(user)` | Returns the user's purchases (`price`, `date`) or "there was no user found" |
| `get_today_date()` | Returns `date.today().isoformat()` (`YYYY-MM-DD`) |
| `calculate_right_refund(user, items)` | Sums prices of the requested items the user actually owns |
| `issue_refund_ticket(user, refund_amount)` | Emits a confirmation string for the refund ticket |

## Evaluation

### Golden dataset

`evaluations/dataset.py` defines 10 `Golden` cases covering:

| ID | Category | Decision |
| --- | --- | --- |
| G01 | `eligible_refund` | Refund issued (user123 / book) |
| G02 | `expired_refund` | Rejected (> 30 days) |
| G03 | `multiple_purchases` | Refund issued for one of several items |
| G04 | `partial_refund` | Only the requested eligible item is refunded |
| G05 | `expired_refund` | Rejected |
| G06 | `expired_refund` | Just past the 30-day boundary |
| G07 | `expired_refund` | Old purchase |
| G08 | `unowned_item` | Rejected — item never purchased |
| G09 | `invalid_customer` | Asks for a valid username |
| G10 | `clarification` | Asks which item to refund |

**Maintaining the dates:** purchase dates in `agent/data.py` are relative to the current date (today's date minus days). When the 30-day window shifts, update the dates in `agent/data.py` **and** the expected dates / decisions in `evaluations/dataset.py` together, keeping ISO format (`YYYY-MM-DD`).

### Metrics

Defined in `evaluations/metrics.py`, all with `threshold=0.8` and `model=eval_model` (`gemini/gemini-3.5-flash` from `evaluations/model.py`):

| Metric | What it measures |
| --- | --- |
| `TaskCompletionMetric` | Whether the agent fulfilled `SUCCESSFUL_TASK_DESCRIPTION` |
| `StepEfficiencyMetric` | Unnecessary steps / loops in the agent trace |
| `PlanQualityMetric` | Quality of the agent's plan of action |
| `GEval` ("Answer Correctness") | Logical agreement between `actual_output` and `expected_output` |

### Running evaluations

Individual metric (each script runs the agent via `dataset.evals_iterator` with DeepEval's `CallbackHandler`):

```powershell
uv run python evaluations/task_done.py
uv run python evaluations/step-efficiency.py
uv run python evaluations/plan_quality.py
uv run python evaluations/answer_correctness.py
```

All metrics in one run, with a combined summary:

```powershell
uv run python evaluations/run_all_metrics.py
```

`run_all_metrics.py` invokes the agent **once per golden**, attaches the captured trace, measures all four metrics on that single run, and prints:

```text
=== Combined metric results ===
Metric                     Score   Passed   Failed   Errors
TaskCompletionMetric      80.0%        8        2        0
StepEfficiencyMetric      75.0%        7        3        0
PlanQualityMetric         90.0%        9        1        0
GEval                     85.0%        8        2        0
```


## Notes

- `.env` is gitignored; `.deepeval/` is generated locally by DeepEval runs.
- `src/agent_eval/` is the `uv_build` package stub exposing the `agent-eval` console script; the agent and evaluation harness live in `agent/` and `evaluations/`.
