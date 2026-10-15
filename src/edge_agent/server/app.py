# server/app.py
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from edge_agent.config import settings
from edge_agent.model.llm import LLM
from edge_agent.tools.builtin import build_registry
from edge_agent.agent.loop import Agent
from edge_agent.schemas import ChatRequest, ChatResponse
import asyncio, json

app = FastAPI(title="EDGE-AGENT")

_llm = None
_agent = None

@app.on_event("startup")
def _load():
    global _llm, _agent
    _llm = LLM(settings.model_path, n_threads=settings.n_threads)
    _agent = Agent(_llm, build_registry(), use_grammar=settings.use_grammar)

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    out = _agent.step(req.message)
    return ChatResponse(reply=out["reply"],
                        tool_calls=[t["tool_call"] for t in out["trace"]])

@app.websocket("/ws")
async def ws(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            user = msg.get("message", "")
            # Run the blocking loop in a thread so the event loop stays responsive
            loop = asyncio.get_running_loop()
            gen = _agent.stream_step(user)
            def _next(g):
                try: return next(g)
                except StopIteration: return None
            while True:
                chunk = await loop.run_in_executor(None, _next, gen)
                if chunk is None: break
                await ws.send_json(chunk)
    except WebSocketDisconnect:
        return
