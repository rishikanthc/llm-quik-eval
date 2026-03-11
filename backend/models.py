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
