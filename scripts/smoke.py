"""End-to-end smoke test: hits /chat and /ws against a running server.

Usage:
  uvicorn edge_agent.server.app:app &   # or: make run
  python scripts/smoke.py
"""
from __future__ import annotations

import asyncio
import json

import httpx
import websockets

BASE = "http://localhost:8000"


async def main() -> None:
    # 1) health
    async with httpx.AsyncClient(base_url=BASE, timeout=30) as c:
        r = await c.get("/health")
        r.raise_for_status()
        print("health:", r.json())

    # 2) POST /chat
    async with httpx.AsyncClient(base_url=BASE, timeout=120) as c:
        r = await c.post("/chat", json={"message": "What is 17 times 23?"})
        r.raise_for_status()
        data = r.json()
        print("chat reply  :", data["reply"][:120])
        print("tool calls  :", data["tool_calls"])

    # 3) WebSocket stream
    uri = BASE.replace("http://", "ws://") + "/ws"
    async with websockets.connect(uri) as ws:
        hello = json.loads(await ws.recv())
        print("ws session  :", hello)
        await ws.send(json.dumps({"message": "Set a 10 second timer for tea."}))
        while True:
            frame = json.loads(await ws.recv())
            print("ws frame    :", frame)
            if frame["type"] == "done":
                break


if __name__ == "__main__":
    asyncio.run(main())
