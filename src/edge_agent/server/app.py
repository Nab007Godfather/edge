"""FastAPI server: POST /chat, WebSocket /ws (token streaming), GET /health.

The llama.cpp context is not thread-safe, so every turn holds `app.state.lock`.
Turns run in a worker thread; WebSocket events are handed back to the event
loop through an asyncio.Queue so tokens are sent as soon as they are generated.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Callable

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool

from edge_agent.agent.loop import Agent
from edge_agent.config import settings
from edge_agent.schemas import ChatRequest, ChatResponse, ToolCall

log = logging.getLogger("edge_agent.server")


class SessionStore:
    """LRU map of session_id -> list of turns (each turn is a list of messages)."""

    def __init__(self, max_sessions: int = 256, max_turns: int = 6):
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self._data: OrderedDict[str, list[list[dict]]] = OrderedDict()
        self._lock = threading.Lock()

    def new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def history(self, sid: str) -> list[dict]:
        with self._lock:
            turns = self._data.get(sid, [])
            if sid in self._data:
                self._data.move_to_end(sid)
            return [m for t in turns for m in t]

    def append_turn(self, sid: str, prior_len: int, full_history: list[dict]) -> None:
        turn = full_history[prior_len:]
        with self._lock:
            turns = self._data.setdefault(sid, [])
            turns.append(turn)
            del turns[: -self.max_turns]
            self._data.move_to_end(sid)
            while len(self._data) > self.max_sessions:
                self._data.popitem(last=False)


def default_agent_factory() -> Agent:
    from edge_agent.model.llm import LLM
    from edge_agent.tools.builtin import build_registry

    llm = LLM(settings.model_path, n_ctx=settings.n_ctx,
              n_threads=settings.n_threads, seed=settings.seed, lora_path=settings.lora_path)
    return Agent(llm, build_registry(settings.workspace_dir),
                 max_tool_retries=settings.max_tool_retries, max_steps=settings.max_steps,
                 use_grammar=settings.use_grammar,
                 router=settings.router, router_threshold=settings.router_threshold,
                 call_format=settings.call_format, few_shot=settings.few_shot,
                 max_tokens=settings.max_tokens,
                 temperature=settings.temperature)


def create_app(agent_factory: Callable[[], Agent] = default_agent_factory) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.agent = await run_in_threadpool(agent_factory)
        app.state.lock = asyncio.Lock()
        app.state.sessions = SessionStore(settings.max_sessions, settings.session_turns)
        yield

    app = FastAPI(title="EDGE-AGENT", lifespan=lifespan)

    @app.get("/health")
    def health():
        agent: Agent | None = getattr(app.state, "agent", None)
        return {
            "status": "ok" if agent else "loading",
            "model": getattr(agent.llm, "model_path", None) if agent else None,
            "grammar": agent.use_grammar if agent else None,
            "tools": agent.reg.names() if agent else [],
        }

    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest):
        sessions: SessionStore = app.state.sessions
        sid = req.session_id or sessions.new_id()
        prior = sessions.history(sid)
        async with app.state.lock:
            try:
                out = await run_in_threadpool(app.state.agent.step, req.message, prior)
            except ValueError as e:  # e.g. prompt exceeds context window
                raise HTTPException(status_code=400, detail=str(e)) from e
        sessions.append_turn(sid, len(prior), out["history"])
        calls = [ToolCall(**t["tool_call"]) for t in out["trace"] if t.get("tool_call")]
        return ChatResponse(reply=out["reply"], session_id=sid, tool_calls=calls)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        sessions: SessionStore = app.state.sessions
        sid = websocket.query_params.get("session_id") or sessions.new_id()
        await websocket.send_json({"type": "session", "session_id": sid})
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    msg = json.loads(await websocket.receive_text())
                    user = str(msg["message"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    await websocket.send_json(
                        {"type": "error", "error": 'expected JSON {"message": "..."}'})
                    continue

                prior = sessions.history(sid)
                queue: asyncio.Queue = asyncio.Queue()
                stop = threading.Event()

                def produce() -> None:
                    try:
                        for ev in app.state.agent.run(user, prior):
                            loop.call_soon_threadsafe(queue.put_nowait, ev)
                            if stop.is_set():
                                break
                    except Exception as e:  # surface, don't kill the socket
                        log.exception("agent turn failed")
                        loop.call_soon_threadsafe(queue.put_nowait,
                                                  {"type": "error", "error": str(e)})
                    finally:
                        loop.call_soon_threadsafe(queue.put_nowait, None)

                async with app.state.lock:
                    worker = loop.run_in_executor(None, produce)
                    try:
                        while (ev := await queue.get()) is not None:
                            if ev["type"] == "done":
                                sessions.append_turn(sid, len(prior), ev["history"])
                                ev = {"type": "done", "reply": ev["reply"]}
                            await websocket.send_json(ev)
                    finally:
                        stop.set()
                        await worker
        except WebSocketDisconnect:
            return

    return app


app = create_app()
