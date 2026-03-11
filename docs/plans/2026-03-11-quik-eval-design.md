# quik-eval: LLM Fingerprint Evaluation Tool

## Overview

A minimalist evaluation tool that generates a quick capability fingerprint for small (<20B parameter) LLMs. Runs 90 deterministic tasks across 9 categories, all using constrained decoding via GBNF grammars through a llama.cpp server.

## Architecture

**Two-process architecture:**
- **Backend:** Python + FastAPI — eval engine, GBNF grammar generation, scoring, WebSocket streaming
- **Frontend:** React + TypeScript (Vite) — minimalist UI, live progress, results visualization

No LangGraph. Plain async Python with a plugin architecture for eval categories.

## llama.cpp Integration

- **Server:** `https://llama.ai.rkth.io` (router mode, multiple models)
- **Model listing:** `GET /v1/models`
- **Completions:** `POST /v1/chat/completions` with extra llama.cpp params passed in the request body (`grammar`, `top_k`, `repeat_penalty`, etc.)
- **Streaming:** `stream: true` for SSE, parse `timings` from final chunk for tokens/sec stats

### Configurable Sampling Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `temperature` | 0.1 | Low for deterministic eval |
| `top_p` | 0.9 | Nucleus sampling |
| `top_k` | 40 | Top-k filtering |
| `min_p` | 0.05 | Min probability threshold |
| `repeat_penalty` | 1.1 | Repetition suppression |
| `n_predict` | 512 | Max tokens |
| `seed` | 42 | Reproducibility |

## Project Structure

```
quik-eval/
├── backend/
│   ├── main.py                    # FastAPI app, WebSocket, routes
│   ├── config.py                  # Settings (llama.cpp URL, defaults)
│   ├── llama_client.py            # HTTP client for llama.cpp API
│   ├── eval_engine.py             # Orchestrator: runs categories, aggregates
│   ├── models.py                  # Pydantic models (EvalRun, TaskResult, etc.)
│   ├── categories/
│   │   ├── base.py                # EvalCategory ABC + EvalTask dataclass
│   │   ├── structured_output.py
│   │   ├── information_extraction.py
│   │   ├── instruction_following.py
│   │   ├── arithmetic.py
│   │   ├── code_generation.py
│   │   ├── table_query.py
│   │   ├── retrieval.py
│   │   ├── tool_selection.py
│   │   └── formatting.py
│   ├── grammars.py                # GBNF grammar builders
│   ├── scorers.py                 # Scoring functions
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/
│   │   │   ├── ModelSelector.tsx
│   │   │   ├── SamplingConfig.tsx
│   │   │   ├── EvalRunner.tsx
│   │   │   ├── ResultsView.tsx
│   │   │   ├── TaskDetail.tsx
│   │   │   └── LiveStats.tsx
│   │   ├── hooks/
│   │   │   └── useWebSocket.ts
│   │   ├── types.ts
│   │   └── styles/
│   │       └── global.css
│   ├── package.json
│   └── vite.config.ts
└── docs/
    └── plans/
```

## Eval Category Plugin Architecture

```python
class EvalCategory(ABC):
    name: str
    tasks: list[EvalTask]  # 10 tasks per category

    @abstractmethod
    def gbnf_grammar(self, task: EvalTask) -> str: ...

    @abstractmethod
    def score(self, task: EvalTask, response: str) -> TaskScore: ...
```

Each `EvalTask` is a dataclass: `prompt`, `expected_output`, `metadata`.

## 9 Eval Categories

### 1. Structured Output Compliance
- **Purpose:** Can the model produce valid JSON matching a schema?
- **GBNF:** JSON schema grammar per task (enforces exact field names and types)
- **Scoring:** 0.4 * JSON_valid + 0.6 * field_correctness
- **Tasks 1-3 (easy):** Extract 2-3 fields from a sentence
- **Tasks 4-7 (medium):** Extract from multi-sentence text, mixed types
- **Tasks 8-10 (hard):** Nested objects, arrays, optional fields from complex text

### 2. Information Extraction
- **Purpose:** Extract structured data from natural language
- **GBNF:** JSON grammar with specific field keys
- **Scoring:** Field precision/recall averaged
- **Easy → Hard:** Single entity from clear text → multiple entities from ambiguous context

### 3. Instruction Following (Constraint Satisfaction)
- **Purpose:** Can the model follow precise formatting constraints?
- **GBNF:** JSON wrapper for countable outputs (`{"words": [...], "count": N}`)
- **Scoring:** Binary constraint satisfaction, averaged
- **Easy → Hard:** "Write 3 words" → "4-line poem, 5 words per line, acrostic LOVE"

### 4. Arithmetic & Symbolic Reasoning
- **Purpose:** Basic math capability
- **GBNF:** `{"answer": <number>}`
- **Scoring:** Exact numeric match (1.0 or 0.0)
- **Easy → Hard:** `15 + 8` → `(45 * 12 - 30) / 6 + 17`

### 5. Code Generation (Test-Based)
- **Purpose:** Generate correct Python functions
- **GBNF:** `{"code": "<string>"}`
- **Scoring:** pass_rate = tests_passed / tests_total
- **Execution:** subprocess with timeout (10s)
- **Easy → Hard:** `is_even(n)` → `merge_sorted_lists(list1, list2)` with edge cases

### 6. Table Query Reasoning
- **Purpose:** Reason over structured tabular data
- **GBNF:** `{"answer": <number or string>}`
- **Scoring:** Exact match
- **Easy → Hard:** Single lookup → multi-step aggregation with filtering

### 7. Retrieval from Context
- **Purpose:** Find specific information in longer text
- **GBNF:** `{"answer": "<string>"}`
- **Scoring:** Exact match (case-insensitive, trimmed)
- **Easy → Hard:** Name in 2 paragraphs → detail in 5 paragraphs with distractors

### 8. Tool Selection
- **Purpose:** Choose correct tool and arguments for a query
- **GBNF:** `{"tool": "<string>", "arguments": {...}}`
- **Scoring:** 0.5 * correct_tool + 0.5 * correct_args
- **Easy → Hard:** 2 tools, obvious match → 5 tools, ambiguous query

### 9. Formatting / Transformation
- **Purpose:** Transform data between formats
- **GBNF:** Task-specific (CSV grammar, markdown table grammar, etc.)
- **Scoring:** Structural match / string match
- **Easy → Hard:** 3-item list to CSV → nested JSON to markdown table

## Scoring

- **Per-task:** Category-specific scoring function (see above)
- **Per-category:** Average of 10 task scores (0.0 to 1.0)
- **Overall fingerprint:** Equal-weighted average of 9 category scores

## Task Design

- 10 tasks per category, 90 total
- Graduated difficulty: tasks 1-3 easy, 4-7 medium, 8-10 hard
- Real-world agentic use cases for sub-20B models
- Structured prompt format: system context → input data → instruction → output format

## WebSocket Protocol

### Server → Client

| Type | Fields | Purpose |
|------|--------|---------|
| `task_start` | category, taskIndex, taskName | Task beginning |
| `token` | text | Streaming token output |
| `stats` | tokensPerSec, latencyMs, tokensGenerated | Live stats (~500ms) |
| `task_complete` | category, taskIndex, score, response, expected, details | Task finished |
| `category_complete` | category, score | Category finished |
| `eval_complete` | overallScore, results | All done |
| `error` | message | Error occurred |

### Client → Server

| Type | Fields | Purpose |
|------|--------|---------|
| `start_eval` | model, categories, samplingParams | Begin evaluation |
| `cancel` | — | Stop current eval |

## UI Design

### Three-Screen Flow

**Screen 1: Setup**
- Model selector dropdown (from `/v1/models`)
- Collapsible sampling parameters panel
- Category checkboxes (all on by default)
- "Run Evaluation" button

**Screen 2: Live Execution**
- Overall progress bar (X/90 tasks)
- Current category + task indicator
- Live stats strip: tokens/sec, latency, elapsed time
- Streaming token output
- Per-category progress checkmarks

**Screen 3: Results**
- Fingerprint radar chart (9 axes, 0-1 scale)
- Category score cards in grid
- Drill-down: click category → see all 10 tasks
- Task detail: prompt, response, expected, score, token stats
- Export JSON button

### Visual Language
- Background: `#FAFAF9` (warm off-white)
- Text: `#1A1A1A` (near-black)
- Accent: `#2563EB` (muted blue)
- Font: system stack (`-apple-system, Inter, sans-serif`), 16px base
- Spacing: 24-48px padding/margins
- No borders, shadows, gradients, or rounded corners
- Separation through whitespace only

## Persistence

- No database
- JSON file export/import for results
- Results live in memory during session

## Run Modes

- **Full fingerprint:** All 9 categories, 90 tasks
- **Selective:** Pick individual categories to run
