import time
from typing import Callable
from categories import ALL_CATEGORIES
from llama_client import LlamaClient
from models import SamplingParams, TaskResult, CategoryResult, EvalResult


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
