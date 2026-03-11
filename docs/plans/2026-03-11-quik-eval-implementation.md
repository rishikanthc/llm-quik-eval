# quik-eval Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers-extended-cc:executing-plans to implement this plan task-by-task.

**Goal:** Build an LLM fingerprint evaluation tool with 90 deterministic tasks across 9 categories, using GBNF constrained decoding via llama.cpp, with a minimalist React UI showing live progress.

**Architecture:** Python/FastAPI backend handles eval orchestration, GBNF grammar generation, scoring, and WebSocket streaming. React/TypeScript frontend provides setup, live execution view, and results drill-down. No database — JSON export only.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, httpx, pydantic. React 18, TypeScript, Vite, recharts (radar chart).

---

## Task 0: Project Scaffolding

**Files:**
- Create: `backend/requirements.txt`
- Create: `backend/main.py` (minimal FastAPI hello world)
- Create: `frontend/package.json`
- Create: `frontend/vite.config.ts`
- Create: `frontend/tsconfig.json`
- Create: `frontend/src/main.tsx`
- Create: `frontend/src/App.tsx`
- Create: `frontend/index.html`

**Step 1: Create backend scaffolding**

```
mkdir -p backend/categories
```

`backend/requirements.txt`:
```
fastapi==0.115.0
uvicorn[standard]==0.30.0
httpx==0.27.0
pydantic==2.9.0
```

`backend/main.py`:
```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="quik-eval")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/api/health")
async def health():
    return {"status": "ok"}
```

**Step 2: Create frontend scaffolding**

```bash
cd frontend && npm create vite@latest . -- --template react-ts
npm install
```

Update `frontend/vite.config.ts` to proxy `/api` and `/ws` to backend:
```typescript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://localhost:8000',
      '/ws': { target: 'ws://localhost:8000', ws: true }
    }
  }
})
```

**Step 3: Verify both run**

```bash
cd backend && pip install -r requirements.txt && uvicorn main:app --port 8000 &
cd frontend && npm run dev &
# curl http://localhost:8000/api/health → {"status":"ok"}
```

**Step 4: Commit**
```bash
git add -A && git commit -m "feat: project scaffolding — FastAPI backend + Vite React frontend"
```

---

## Task 1: Backend Core Models & Config

**Files:**
- Create: `backend/config.py`
- Create: `backend/models.py`
- Create: `backend/categories/__init__.py`
- Create: `backend/categories/base.py`

**Step 1: Write config**

`backend/config.py`:
```python
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    llama_base_url: str = "https://llama.ai.rkth.io"
    default_temperature: float = 0.1
    default_top_p: float = 0.9
    default_top_k: int = 40
    default_min_p: float = 0.05
    default_repeat_penalty: float = 1.1
    default_n_predict: int = 512
    default_seed: int = 42
    code_exec_timeout: int = 10

settings = Settings()
```

**Step 2: Write Pydantic models**

`backend/models.py`:
```python
from pydantic import BaseModel

class SamplingParams(BaseModel):
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    n_predict: int = 512
    seed: int = 42

class TaskScore(BaseModel):
    score: float  # 0.0 to 1.0
    details: dict = {}

class TaskResult(BaseModel):
    category: str
    task_index: int
    task_name: str
    prompt: str
    response: str
    expected: str
    score: TaskScore
    tokens_per_sec: float = 0.0
    latency_ms: float = 0.0
    tokens_generated: int = 0

class CategoryResult(BaseModel):
    category: str
    score: float
    task_results: list[TaskResult]

class EvalResult(BaseModel):
    model: str
    overall_score: float
    category_results: list[CategoryResult]
    sampling_params: SamplingParams
```

**Step 3: Write base category ABC**

`backend/categories/base.py`:
```python
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

@dataclass
class EvalTask:
    name: str
    prompt: str
    expected_output: str
    system_prompt: str = ""
    metadata: dict = field(default_factory=dict)

class EvalCategory(ABC):
    name: str
    description: str

    @abstractmethod
    def get_tasks(self) -> list[EvalTask]: ...

    @abstractmethod
    def gbnf_grammar(self, task: EvalTask) -> str: ...

    @abstractmethod
    def score(self, task: EvalTask, response: str) -> "TaskScore": ...
```

`backend/categories/__init__.py`: empty file.

**Step 4: Commit**
```bash
git add -A && git commit -m "feat: backend core models, config, and category base class"
```

---

## Task 2: llama.cpp Client

**Files:**
- Create: `backend/llama_client.py`

**Step 1: Implement HTTP client**

`backend/llama_client.py`:
```python
import httpx
import json
import time
from typing import AsyncGenerator
from backend.config import settings
from backend.models import SamplingParams

class LlamaClient:
    def __init__(self, base_url: str = None):
        self.base_url = (base_url or settings.llama_base_url).rstrip("/")
        self.http = httpx.AsyncClient(timeout=120.0, verify=False)

    async def list_models(self) -> list[dict]:
        resp = await self.http.get(f"{self.base_url}/v1/models")
        resp.raise_for_status()
        return resp.json().get("data", [])

    async def complete_stream(
        self,
        model: str,
        messages: list[dict],
        grammar: str,
        params: SamplingParams,
    ) -> AsyncGenerator[dict, None]:
        """Stream completion, yielding dicts with type: token|stats|done."""
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "grammar": grammar,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repeat_penalty,
            "n_predict": params.n_predict,
            "seed": params.seed,
        }
        full_text = ""
        token_count = 0
        start = time.monotonic()

        async with self.http.stream(
            "POST",
            f"{self.base_url}/v1/chat/completions",
            json=body,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                chunk = json.loads(data_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    full_text += content
                    token_count += 1
                    elapsed = time.monotonic() - start
                    yield {
                        "type": "token",
                        "text": content,
                        "tokens_per_sec": token_count / elapsed if elapsed > 0 else 0,
                        "tokens_generated": token_count,
                        "latency_ms": elapsed * 1000,
                    }

        elapsed = time.monotonic() - start
        yield {
            "type": "done",
            "full_text": full_text,
            "tokens_per_sec": token_count / elapsed if elapsed > 0 else 0,
            "tokens_generated": token_count,
            "latency_ms": elapsed * 1000,
        }

    async def close(self):
        await self.http.aclose()
```

**Step 2: Commit**
```bash
git add -A && git commit -m "feat: llama.cpp async HTTP client with SSE streaming"
```

---

## Task 3: GBNF Grammar Builders

**Files:**
- Create: `backend/grammars.py`

**Step 1: Implement grammar builders**

`backend/grammars.py`:
```python
"""GBNF grammar builders for constrained decoding."""

def json_object(*fields: tuple[str, str]) -> str:
    """Build GBNF for a JSON object with typed fields.
    fields: list of (name, type) where type is 'string'|'number'|'integer'|'boolean'
    """
    type_rules = {
        "string": 'string',
        "number": 'number',
        "integer": 'integer',
        "boolean": 'boolean',
    }
    parts = []
    for i, (name, ftype) in enumerate(fields):
        rule = type_rules.get(ftype, "string")
        parts.append(f'"\\"" "{name}" "\\"" ws ":" ws {rule}')

    field_list = ' "," ws '.join(parts)
    return f"""\
root ::= "{{" ws {field_list} ws "}}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
integer ::= "-"? [0-9]+
boolean ::= "true" | "false"
"""


def json_answer_number() -> str:
    """GBNF for {"answer": <number>}"""
    return json_object(("answer", "number"))


def json_answer_string() -> str:
    """GBNF for {"answer": "<string>"}"""
    return json_object(("answer", "string"))


def json_answer_integer() -> str:
    """GBNF for {"answer": <integer>}"""
    return json_object(("answer", "integer"))


def json_code() -> str:
    """GBNF for {"code": "<string>"}"""
    return json_object(("code", "string"))


def json_tool_call() -> str:
    """GBNF for {"tool": "<string>", "arguments": {<any key-value pairs>}}"""
    return """\
root ::= "{" ws "\\"tool\\"" ws ":" ws string ws "," ws "\\"arguments\\"" ws ":" ws object ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)?
integer ::= "-"? [0-9]+
boolean ::= "true" | "false"
value ::= string | number | boolean | "null" | object | array
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
array ::= "[" ws (value ("," ws value)*)? ws "]"
"""


def json_word_list() -> str:
    """GBNF for {"words": ["word1", ...], "count": N}"""
    return """\
root ::= "{" ws "\\"words\\"" ws ":" ws array ws "," ws "\\"count\\"" ws ":" ws integer ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
integer ::= "-"? [0-9]+
array ::= "[" ws (string ("," ws string)*)? ws "]"
"""


def json_lines_list() -> str:
    """GBNF for {"lines": ["line1", ...], "count": N}"""
    return """\
root ::= "{" ws "\\"lines\\"" ws ":" ws array ws "," ws "\\"count\\"" ws ":" ws integer ws "}"
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
integer ::= "-"? [0-9]+
array ::= "[" ws (string ("," ws string)*)? ws "]"
"""


def csv_output() -> str:
    """GBNF for CSV formatted output (rows of comma-separated values)."""
    return """\
root ::= row ("\\n" row)*
row ::= cell ("," cell)*
cell ::= "\\"" [^"\\n]* "\\"" | [^,\\n"]*
"""


def json_flexible_object() -> str:
    """GBNF for any valid JSON object."""
    return """\
root ::= object
ws ::= [ \\t\\n]*
string ::= "\\"" ([^"\\\\] | "\\\\" .)* "\\""
number ::= "-"? [0-9]+ ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
boolean ::= "true" | "false"
value ::= string | number | boolean | "null" | object | array
object ::= "{" ws (pair ("," ws pair)*)? ws "}"
pair ::= string ws ":" ws value
array ::= "[" ws (value ("," ws value)*)? ws "]"
"""
```

**Step 2: Commit**
```bash
git add -A && git commit -m "feat: GBNF grammar builders for constrained decoding"
```

---

## Task 4: Scoring Functions

**Files:**
- Create: `backend/scorers.py`

**Step 1: Implement scorers**

`backend/scorers.py`:
```python
"""Deterministic scoring functions for eval tasks."""
import json
import re
import subprocess
import tempfile
import os
from backend.models import TaskScore
from backend.config import settings


def score_json_validity(response: str) -> float:
    """Return 1.0 if response is valid JSON, 0.0 otherwise."""
    try:
        json.loads(response)
        return 1.0
    except (json.JSONDecodeError, TypeError):
        return 0.0


def score_field_correctness(response: str, expected: dict) -> float:
    """Score how many fields match expected values. Case-insensitive string comparison."""
    try:
        actual = json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return 0.0
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        return 0.0
    if not expected:
        return 1.0
    matches = 0
    for key, exp_val in expected.items():
        act_val = actual.get(key)
        if act_val is None:
            continue
        if isinstance(exp_val, str) and isinstance(act_val, str):
            if exp_val.strip().lower() == act_val.strip().lower():
                matches += 1
        elif act_val == exp_val:
            matches += 1
    return matches / len(expected)


def score_structured_output(response: str, expected: dict) -> TaskScore:
    """0.4 * JSON validity + 0.6 * field correctness."""
    validity = score_json_validity(response)
    correctness = score_field_correctness(response, expected)
    score = 0.4 * validity + 0.6 * correctness
    return TaskScore(score=score, details={"json_valid": validity, "field_correctness": correctness})


def score_exact_match(response: str, expected: str) -> TaskScore:
    """Case-insensitive trimmed exact match. Returns 1.0 or 0.0."""
    match = response.strip().lower() == expected.strip().lower()
    return TaskScore(score=1.0 if match else 0.0)


def score_numeric_match(response: str, expected_num: float) -> TaskScore:
    """Extract number from JSON response, check exact match."""
    try:
        parsed = json.loads(response)
        actual = float(parsed.get("answer", ""))
        match = abs(actual - expected_num) < 1e-6
        return TaskScore(score=1.0 if match else 0.0, details={"actual": actual, "expected": expected_num})
    except (json.JSONDecodeError, TypeError, ValueError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_json_answer_string(response: str, expected: str) -> TaskScore:
    """Extract answer string from JSON, case-insensitive match."""
    try:
        parsed = json.loads(response)
        actual = str(parsed.get("answer", "")).strip().lower()
        expected_clean = expected.strip().lower()
        match = actual == expected_clean
        return TaskScore(score=1.0 if match else 0.0, details={"actual": actual, "expected": expected_clean})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_word_count(response: str, expected_count: int) -> TaskScore:
    """Check if word list has exactly the expected count."""
    try:
        parsed = json.loads(response)
        words = parsed.get("words", [])
        actual_count = len(words)
        match = actual_count == expected_count
        return TaskScore(score=1.0 if match else 0.0, details={"actual_count": actual_count, "expected_count": expected_count})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_line_count(response: str, expected_count: int) -> TaskScore:
    """Check if lines list has exactly the expected count."""
    try:
        parsed = json.loads(response)
        lines = parsed.get("lines", [])
        actual_count = len(lines)
        match = actual_count == expected_count
        return TaskScore(score=1.0 if match else 0.0, details={"actual_count": actual_count, "expected_count": expected_count})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_tool_selection(response: str, expected_tool: str, expected_args: dict) -> TaskScore:
    """0.5 * correct tool + 0.5 * correct arguments."""
    try:
        parsed = json.loads(response)
        actual_tool = parsed.get("tool", "")
        actual_args = parsed.get("arguments", {})
        tool_match = 1.0 if actual_tool.strip().lower() == expected_tool.strip().lower() else 0.0
        if not expected_args:
            args_match = 1.0
        else:
            matches = sum(
                1 for k, v in expected_args.items()
                if str(actual_args.get(k, "")).strip().lower() == str(v).strip().lower()
            )
            args_match = matches / len(expected_args)
        score = 0.5 * tool_match + 0.5 * args_match
        return TaskScore(score=score, details={"tool_match": tool_match, "args_match": args_match})
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})


def score_code_execution(response: str, test_code: str) -> TaskScore:
    """Extract code from JSON, run tests via subprocess."""
    try:
        parsed = json.loads(response)
        code = parsed.get("code", "")
    except (json.JSONDecodeError, TypeError):
        return TaskScore(score=0.0, details={"parse_error": True})

    # Unescape the code string
    code = code.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')

    full_code = code + "\n\n" + test_code
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full_code)
        f.flush()
        try:
            result = subprocess.run(
                ["python3", f.name],
                capture_output=True, text=True,
                timeout=settings.code_exec_timeout,
            )
            passed = result.returncode == 0
            return TaskScore(
                score=1.0 if passed else 0.0,
                details={"stdout": result.stdout[:500], "stderr": result.stderr[:500], "returncode": result.returncode},
            )
        except subprocess.TimeoutExpired:
            return TaskScore(score=0.0, details={"timeout": True})
        finally:
            os.unlink(f.name)


def score_string_match(response: str, expected: str) -> TaskScore:
    """Normalized string comparison — strip whitespace, compare."""
    norm_resp = re.sub(r'\s+', ' ', response.strip())
    norm_exp = re.sub(r'\s+', ' ', expected.strip())
    match = norm_resp == norm_exp
    return TaskScore(score=1.0 if match else 0.0)
```

**Step 2: Commit**
```bash
git add -A && git commit -m "feat: deterministic scoring functions for all eval categories"
```

---

## Task 5: Eval Categories — Structured Output & Information Extraction

**Files:**
- Create: `backend/categories/structured_output.py`
- Create: `backend/categories/information_extraction.py`

**Step 1: Implement structured output category (10 tasks)**

See appendix A for full task definitions. Each task has a prompt, expected JSON output, and uses `json_object()` GBNF grammar with the specific fields. Scoring uses `score_structured_output()`.

**Step 2: Implement information extraction category (10 tasks)**

See appendix A. Each task extracts entities from text. Uses `json_object()` grammar. Scoring uses `score_field_correctness()`.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: structured output and information extraction eval categories"
```

---

## Task 6: Eval Categories — Instruction Following & Arithmetic

**Files:**
- Create: `backend/categories/instruction_following.py`
- Create: `backend/categories/arithmetic.py`

**Step 1: Implement instruction following (10 tasks)**

Uses `json_word_list()` or `json_lines_list()` grammars. Scoring via `score_word_count()` or `score_line_count()`.

**Step 2: Implement arithmetic (10 tasks)**

Uses `json_answer_number()` grammar. Scoring via `score_numeric_match()`.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: instruction following and arithmetic eval categories"
```

---

## Task 7: Eval Categories — Code Generation & Table Query

**Files:**
- Create: `backend/categories/code_generation.py`
- Create: `backend/categories/table_query.py`

**Step 1: Implement code generation (10 tasks)**

Each task includes function spec + unit test code in metadata. Uses `json_code()` grammar. Scoring via `score_code_execution()`.

**Step 2: Implement table query (10 tasks)**

Each task presents a markdown table + question. Uses `json_answer_number()` or `json_answer_string()`. Scoring via `score_numeric_match()` or `score_json_answer_string()`.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: code generation and table query eval categories"
```

---

## Task 8: Eval Categories — Retrieval, Tool Selection, Formatting

**Files:**
- Create: `backend/categories/retrieval.py`
- Create: `backend/categories/tool_selection.py`
- Create: `backend/categories/formatting.py`

**Step 1: Implement retrieval (10 tasks)**

Long context paragraphs with questions. Uses `json_answer_string()`. Scoring via `score_json_answer_string()`.

**Step 2: Implement tool selection (10 tasks)**

Tool definitions + user queries. Uses `json_tool_call()`. Scoring via `score_tool_selection()`.

**Step 3: Implement formatting (10 tasks)**

Transform tasks (list→CSV, JSON→table, etc.). Uses `csv_output()` or `json_flexible_object()`. Scoring via `score_string_match()`.

**Step 4: Commit**
```bash
git add -A && git commit -m "feat: retrieval, tool selection, and formatting eval categories"
```

---

## Task 9: Category Registry & Eval Engine

**Files:**
- Create: `backend/eval_engine.py`
- Modify: `backend/categories/__init__.py`

**Step 1: Create category registry**

`backend/categories/__init__.py`:
```python
from backend.categories.structured_output import StructuredOutputCategory
from backend.categories.information_extraction import InformationExtractionCategory
from backend.categories.instruction_following import InstructionFollowingCategory
from backend.categories.arithmetic import ArithmeticCategory
from backend.categories.code_generation import CodeGenerationCategory
from backend.categories.table_query import TableQueryCategory
from backend.categories.retrieval import RetrievalCategory
from backend.categories.tool_selection import ToolSelectionCategory
from backend.categories.formatting import FormattingCategory

ALL_CATEGORIES = {
    "structured_output": StructuredOutputCategory(),
    "information_extraction": InformationExtractionCategory(),
    "instruction_following": InstructionFollowingCategory(),
    "arithmetic": ArithmeticCategory(),
    "code_generation": CodeGenerationCategory(),
    "table_query": TableQueryCategory(),
    "retrieval": RetrievalCategory(),
    "tool_selection": ToolSelectionCategory(),
    "formatting": FormattingCategory(),
}
```

**Step 2: Implement eval engine**

`backend/eval_engine.py`:
```python
import asyncio
import json
import time
from typing import AsyncGenerator, Callable
from backend.categories import ALL_CATEGORIES
from backend.categories.base import EvalCategory, EvalTask
from backend.llama_client import LlamaClient
from backend.models import SamplingParams, TaskResult, CategoryResult, EvalResult, TaskScore


class EvalEngine:
    def __init__(self, client: LlamaClient):
        self.client = client
        self.cancelled = False

    async def run_eval(
        self,
        model: str,
        category_names: list[str],
        params: SamplingParams,
        on_event: Callable,
    ) -> EvalResult:
        self.cancelled = False
        categories = {k: ALL_CATEGORIES[k] for k in category_names if k in ALL_CATEGORIES}
        category_results = []

        for cat_name, category in categories.items():
            if self.cancelled:
                break
            tasks = category.get_tasks()
            task_results = []

            for i, task in enumerate(tasks):
                if self.cancelled:
                    break
                await on_event({"type": "task_start", "category": cat_name, "taskIndex": i, "taskName": task.name})

                grammar = category.gbnf_grammar(task)
                messages = []
                if task.system_prompt:
                    messages.append({"role": "system", "content": task.system_prompt})
                messages.append({"role": "user", "content": task.prompt})

                full_text = ""
                final_stats = {}
                async for chunk in self.client.complete_stream(model, messages, grammar, params):
                    if self.cancelled:
                        break
                    if chunk["type"] == "token":
                        await on_event({"type": "token", "text": chunk["text"]})
                        await on_event({
                            "type": "stats",
                            "tokensPerSec": round(chunk["tokens_per_sec"], 1),
                            "latencyMs": round(chunk["latency_ms"], 1),
                            "tokensGenerated": chunk["tokens_generated"],
                        })
                    elif chunk["type"] == "done":
                        full_text = chunk["full_text"]
                        final_stats = chunk

                task_score = category.score(task, full_text)
                result = TaskResult(
                    category=cat_name,
                    task_index=i,
                    task_name=task.name,
                    prompt=task.prompt,
                    response=full_text,
                    expected=task.expected_output,
                    score=task_score,
                    tokens_per_sec=final_stats.get("tokens_per_sec", 0),
                    latency_ms=final_stats.get("latency_ms", 0),
                    tokens_generated=final_stats.get("tokens_generated", 0),
                )
                task_results.append(result)
                await on_event({
                    "type": "task_complete",
                    "category": cat_name,
                    "taskIndex": i,
                    "score": task_score.score,
                    "response": full_text,
                    "expected": task.expected_output,
                    "details": task_score.details,
                })

            cat_score = sum(r.score.score for r in task_results) / len(task_results) if task_results else 0
            cat_result = CategoryResult(category=cat_name, score=cat_score, task_results=task_results)
            category_results.append(cat_result)
            await on_event({"type": "category_complete", "category": cat_name, "score": cat_score})

        overall = sum(c.score for c in category_results) / len(category_results) if category_results else 0
        eval_result = EvalResult(
            model=model,
            overall_score=overall,
            category_results=category_results,
            sampling_params=params,
        )
        await on_event({"type": "eval_complete", "overallScore": overall, "results": eval_result.model_dump()})
        return eval_result

    def cancel(self):
        self.cancelled = True
```

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: eval engine orchestrator with streaming progress"
```

---

## Task 10: FastAPI Routes & WebSocket

**Files:**
- Modify: `backend/main.py`

**Step 1: Add all routes**

Update `backend/main.py`:
```python
import json
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from backend.config import settings
from backend.llama_client import LlamaClient
from backend.eval_engine import EvalEngine
from backend.models import SamplingParams
from backend.categories import ALL_CATEGORIES

app = FastAPI(title="quik-eval")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = LlamaClient()

@app.on_event("shutdown")
async def shutdown():
    await client.close()

@app.get("/api/health")
async def health():
    return {"status": "ok"}

@app.get("/api/models")
async def list_models():
    models = await client.list_models()
    return {"models": models}

@app.get("/api/categories")
async def list_categories():
    return {
        "categories": [
            {"id": k, "name": v.name, "description": v.description, "task_count": len(v.get_tasks())}
            for k, v in ALL_CATEGORIES.items()
        ]
    }

@app.websocket("/ws/eval")
async def eval_websocket(ws: WebSocket):
    await ws.accept()
    engine = EvalEngine(client)

    try:
        msg = await ws.receive_json()
        if msg.get("type") != "start_eval":
            await ws.send_json({"type": "error", "message": "Expected start_eval message"})
            return

        model = msg["model"]
        categories = msg.get("categories", list(ALL_CATEGORIES.keys()))
        params = SamplingParams(**msg.get("samplingParams", {}))

        async def on_event(event):
            await ws.send_json(event)

        await engine.run_eval(model, categories, params, on_event)

    except WebSocketDisconnect:
        engine.cancel()
    except Exception as e:
        try:
            await ws.send_json({"type": "error", "message": str(e)})
        except:
            pass
```

**Step 2: Commit**
```bash
git add -A && git commit -m "feat: FastAPI routes — models, categories, WebSocket eval endpoint"
```

---

## Task 11: Frontend — Types, WebSocket Hook, Global Styles

**Files:**
- Create: `frontend/src/types.ts`
- Create: `frontend/src/hooks/useWebSocket.ts`
- Create: `frontend/src/styles/global.css`

**Step 1: TypeScript types**

`frontend/src/types.ts`:
```typescript
export interface SamplingParams {
  temperature: number;
  top_p: number;
  top_k: number;
  min_p: number;
  repeat_penalty: number;
  n_predict: number;
  seed: number;
}

export const DEFAULT_PARAMS: SamplingParams = {
  temperature: 0.1,
  top_p: 0.9,
  top_k: 40,
  min_p: 0.05,
  repeat_penalty: 1.1,
  n_predict: 512,
  seed: 42,
};

export interface Model {
  id: string;
  object: string;
}

export interface Category {
  id: string;
  name: string;
  description: string;
  task_count: number;
}

export interface TaskScore {
  score: number;
  details: Record<string, unknown>;
}

export interface TaskResult {
  category: string;
  task_index: number;
  task_name: string;
  prompt: string;
  response: string;
  expected: string;
  score: TaskScore;
  tokens_per_sec: number;
  latency_ms: number;
  tokens_generated: number;
}

export interface CategoryResult {
  category: string;
  score: number;
  task_results: TaskResult[];
}

export interface EvalResult {
  model: string;
  overall_score: number;
  category_results: CategoryResult[];
  sampling_params: SamplingParams;
}

// WebSocket message types
export type WSMessage =
  | { type: "task_start"; category: string; taskIndex: number; taskName: string }
  | { type: "token"; text: string }
  | { type: "stats"; tokensPerSec: number; latencyMs: number; tokensGenerated: number }
  | { type: "task_complete"; category: string; taskIndex: number; score: number; response: string; expected: string; details: Record<string, unknown> }
  | { type: "category_complete"; category: string; score: number }
  | { type: "eval_complete"; overallScore: number; results: EvalResult }
  | { type: "error"; message: string };

export type AppScreen = "setup" | "running" | "results";
```

**Step 2: WebSocket hook**

`frontend/src/hooks/useWebSocket.ts`:
```typescript
import { useRef, useCallback } from "react";
import type { WSMessage, SamplingParams } from "../types";

export function useEvalWebSocket(onMessage: (msg: WSMessage) => void) {
  const wsRef = useRef<WebSocket | null>(null);

  const start = useCallback(
    (model: string, categories: string[], samplingParams: SamplingParams) => {
      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${protocol}//${window.location.host}/ws/eval`);
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(JSON.stringify({ type: "start_eval", model, categories, samplingParams }));
      };
      ws.onmessage = (e) => {
        const msg: WSMessage = JSON.parse(e.data);
        onMessage(msg);
      };
      ws.onerror = () => onMessage({ type: "error", message: "WebSocket connection error" });
      ws.onclose = () => { wsRef.current = null; };
    },
    [onMessage]
  );

  const cancel = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
  }, []);

  return { start, cancel };
}
```

**Step 3: Global styles**

`frontend/src/styles/global.css`:
```css
* { margin: 0; padding: 0; box-sizing: border-box; }

:root {
  --bg: #FAFAF9;
  --text: #1A1A1A;
  --text-secondary: #6B7280;
  --accent: #2563EB;
  --success: #16A34A;
  --warning: #D97706;
  --error: #DC2626;
  --surface: #FFFFFF;
}

body {
  font-family: -apple-system, 'Inter', system-ui, sans-serif;
  font-size: 16px;
  line-height: 1.6;
  color: var(--text);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
}

input, select, button {
  font-family: inherit;
  font-size: inherit;
}

button {
  cursor: pointer;
  border: none;
  background: none;
  color: inherit;
}
```

**Step 4: Commit**
```bash
git add -A && git commit -m "feat: frontend types, WebSocket hook, and global styles"
```

---

## Task 12: Frontend — Setup Screen Components

**Files:**
- Create: `frontend/src/components/ModelSelector.tsx`
- Create: `frontend/src/components/SamplingConfig.tsx`

**Step 1: ModelSelector — fetches models from API, renders dropdown**

Simple `<select>` populated by `GET /api/models`. Props: `value`, `onChange`.

**Step 2: SamplingConfig — collapsible panel with 7 parameter inputs**

Renders labeled `<input type="number">` for each sampling param. Collapsible via a toggle. Props: `params`, `onChange`.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: ModelSelector and SamplingConfig components"
```

---

## Task 13: Frontend — EvalRunner & LiveStats Components

**Files:**
- Create: `frontend/src/components/EvalRunner.tsx`
- Create: `frontend/src/components/LiveStats.tsx`

**Step 1: EvalRunner — the live execution screen**

Shows:
- Overall progress bar (tasksComplete / totalTasks)
- Current category + task name
- Streaming token output (scrollable pre block)
- Per-category checkmarks
- Cancel button

**Step 2: LiveStats — tokens/sec, latency, elapsed strip**

Fixed position strip showing real-time stats. Updates on each `stats` WebSocket message.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: EvalRunner and LiveStats components"
```

---

## Task 14: Frontend — Results Screen

**Files:**
- Create: `frontend/src/components/ResultsView.tsx`
- Create: `frontend/src/components/TaskDetail.tsx`

**Step 1: ResultsView — radar chart + category grid**

- Install recharts: `npm install recharts`
- Radar chart with 9 axes using `<RadarChart>` from recharts
- Category score cards in CSS grid
- Click card → expand to show task list
- Export JSON button

**Step 2: TaskDetail — individual task drill-down**

Shows prompt (collapsed by default), model response, expected output, score with color indicator, token stats.

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: ResultsView with radar chart and TaskDetail drill-down"
```

---

## Task 15: Frontend — App Shell & Screen Navigation

**Files:**
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/main.tsx`

**Step 1: Wire up App.tsx**

App manages screen state (`setup` | `running` | `results`), WebSocket connection, and eval results. Routes between the three screens.

Key state:
```typescript
const [screen, setScreen] = useState<AppScreen>("setup");
const [model, setModel] = useState("");
const [params, setParams] = useState(DEFAULT_PARAMS);
const [selectedCategories, setSelectedCategories] = useState<string[]>([]);
const [evalResult, setEvalResult] = useState<EvalResult | null>(null);
const [runProgress, setRunProgress] = useState({...});
```

**Step 2: Update main.tsx to import global styles**

```typescript
import './styles/global.css'
```

**Step 3: Commit**
```bash
git add -A && git commit -m "feat: App shell with screen navigation and state management"
```

---

## Task 16: Integration Testing & Polish

**Step 1: Test backend startup**
```bash
cd backend && python -m uvicorn main:app --port 8000
# GET /api/health → 200
# GET /api/models → list from llama.cpp
# GET /api/categories → 9 categories
```

**Step 2: Test frontend build**
```bash
cd frontend && npm run build
# Should produce dist/ with no errors
```

**Step 3: End-to-end test**

Open frontend, select model, run a single category (arithmetic — fastest). Verify:
- Live token streaming appears
- Stats update in real-time
- Results screen shows radar chart
- JSON export works

**Step 4: Final commit**
```bash
git add -A && git commit -m "chore: integration testing and polish"
```

---

## Appendix A: Task Definitions

Each category module (Tasks 5-8) must define exactly 10 tasks with graduated difficulty. The implementing engineer should craft realistic prompts following this template:

```python
EvalTask(
    name="descriptive_task_name",
    system_prompt="You are a helpful assistant that extracts structured data.",
    prompt="<input text>\n\nExtract the following as JSON: <fields>",
    expected_output='{"field": "value", ...}',
    metadata={"difficulty": "easy|medium|hard", ...}
)
```

Tasks should reflect real-world agentic usage patterns for sub-20B parameter models. See design doc for specific examples per category.
