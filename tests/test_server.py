import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from edge_agent.agent.loop import Agent  # noqa: E402
from edge_agent.server.app import SessionStore, create_app  # noqa: E402
from tests.fake_model import RoutingFakeLLM  # noqa: E402

ROUTES = {
    "2+2?": ['{"tool":"calculator","arguments":{"expression":"2+2"}}', "It is 4."],
    "weather?": ['{"tool":"get_weather","arguments":{"city":"Paris"}}', "Overcast in Paris."],
}


@pytest.fixture
def client(registry):
    llm = RoutingFakeLLM({k: list(v) for k, v in ROUTES.items()}, default="Hello!")
    app = create_app(lambda: Agent(llm, registry, use_grammar=False))
    with TestClient(app) as c:
        c.llm = llm
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and len(body["tools"]) == 6


def test_chat_with_tool(client):
    r = client.post("/chat", json={"message": "2+2?"})
    assert r.status_code == 200
    body = r.json()
    assert body["reply"] == "It is 4."
    assert body["tool_calls"] == [{"tool": "calculator", "arguments": {"expression": "2+2"}}]
    assert body["session_id"]


def test_chat_session_memory(client):
    sid = client.post("/chat", json={"message": "hi"}).json()["session_id"]
    client.post("/chat", json={"message": "again", "session_id": sid})
    roles = [m["role"] for m in client.llm.calls[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_ws_streams_tool_events_and_tokens(client):
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "session"
        ws.send_json({"message": "weather?"})
        frames = []
        while True:
            f = ws.receive_json()
            frames.append(f)
            if f["type"] == "done":
                break
    types = [f["type"] for f in frames]
    assert types[0] == "tool_call" and types[1] == "tool_result"
    assert types.count("token") > 1
    assert frames[-1]["reply"] == "Overcast in Paris."
    assert "history" not in frames[-1]


def test_ws_bad_message(client):
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_text("not json")
        assert ws.receive_json()["type"] == "error"


def test_session_store_trims_turns():
    s = SessionStore(max_sessions=2, max_turns=2)
    for i in range(3):
        prior = s.history("a")
        s.append_turn("a", len(prior), prior + [{"role": "user", "content": str(i)}])
    assert [m["content"] for m in s.history("a")] == ["1", "2"]
    s.append_turn("b", 0, [{"role": "user", "content": "x"}])
    s.append_turn("c", 0, [{"role": "user", "content": "y"}])
    assert s.history("a") == []  # evicted (LRU)
