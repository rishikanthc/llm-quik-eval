import httpx
import json
import time
from typing import AsyncGenerator, Optional
from config import settings
from models import SamplingParams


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
        grammar: Optional[str],
        params: SamplingParams,
        n_predict: int,
    ) -> AsyncGenerator[dict, None]:
        """Stream completion, yielding dicts with type: token|done."""
        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repeat_penalty,
            "n_predict": n_predict,
            "seed": params.seed,
        }
        if grammar is not None:
            body["grammar"] = grammar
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
