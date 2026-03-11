from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from llama_client import LlamaClient
from eval_engine import EvalEngine
from models import SamplingParams
from categories import ALL_CATEGORIES

client = LlamaClient()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await client.close()


app = FastAPI(title="quik-eval", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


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
        except Exception:
            pass
