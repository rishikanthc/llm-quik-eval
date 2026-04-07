from pydantic import BaseModel, Field


DEFAULT_CATEGORY_OUTPUT_BUDGETS = {
    "structured_output": 192,
    "information_extraction": 192,
    "instruction_following": 256,
    "arithmetic": 96,
    "code_generation": 1536,
    "table_query": 160,
    "retrieval": 256,
    "tool_selection": 224,
    "formatting": 256,
}


class SamplingParams(BaseModel):
    temperature: float = 0.1
    top_p: float = 0.9
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    seed: int = 42
    category_output_budgets: dict[str, int] = Field(default_factory=lambda: DEFAULT_CATEGORY_OUTPUT_BUDGETS.copy())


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
    skipped: bool = False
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
