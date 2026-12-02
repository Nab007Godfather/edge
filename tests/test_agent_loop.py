from edge_agent.agent.loop import Agent, parse_tool_call
from edge_agent.model.grammar import PROSE_ONLY_GRAMMAR, compile_grammar
from tests.fake_model import FakeLLM


def _agent(registry, *script, **kw):
    kw.setdefault("use_grammar", False)
    return Agent(FakeLLM(list(script)), registry, **kw)


def test_single_tool_call(registry):
    a = _agent(registry, '{"tool":"calculator","arguments":{"expression":"2+2"}}',
               "The answer is 4.")
    out = a.step("What's 2+2?")
    assert out["reply"] == "The answer is 4."
    assert out["trace"][0]["result"]["output"] == 4
    assert out["attempts"] == ["tool", "prose"]


def test_direct_answer_no_tool(registry):
    out = _agent(registry, "Hi there!").step("Hi")
    assert out["reply"] == "Hi there!"
    assert out["trace"] == []


def test_retry_cap_on_bad_tool(registry):
    a = _agent(registry, *['{"tool":"nope","arguments":{}}'] * 3, max_tool_retries=2)
    out = a.step("go")
    assert "couldn't complete" in out["reply"]
    assert len(out["trace"]) == 3


def test_invalid_json_is_retried_then_recovers(registry):
    a = _agent(registry, '{"tool": "calculator", "arguments": {"expression": ',
               '{"tool":"calculator","arguments":{"expression":"3*3"}}', "9.")
    out = a.step("3*3?")
    assert out["attempts"] == ["invalid", "tool", "prose"]
    assert out["reply"] == "9."


def test_plain_prose_is_not_a_tool_call(registry):
    out = _agent(registry, "not json at all").step("hi")
    assert out["reply"] == "not json at all"


def test_tool_error_is_fed_back_to_model(registry):
    llm = FakeLLM(['{"tool":"calculator","arguments":{"expression":"1/0"}}',
                   "You can't divide by zero."])
    out = Agent(llm, registry, use_grammar=False).step("1/0?")
    assert out["trace"][0]["result"]["ok"] is False
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "division by zero" in tool_msg["content"]


def test_repeated_identical_call_forces_prose(registry):
    call = '{"tool":"calculator","arguments":{"expression":"1+1"}}'
    llm = FakeLLM([call, call, "It is 2."])
    out = Agent(llm, registry, use_grammar=True, use_router=False).step("1+1")
    assert out["reply"] == "It is 2."
    assert llm.calls[-1]["grammar"] == PROSE_ONLY_GRAMMAR


def test_max_steps_forces_prose(registry):
    calls = [f'{{"tool":"calculator","arguments":{{"expression":"{i}+1"}}}}' for i in range(3)]
    llm = FakeLLM([*calls, "done"])
    out = Agent(llm, registry, use_grammar=False, max_steps=3).step("count")
    assert out["reply"] == "done"
    assert len(out["trace"]) == 3


def test_streaming_emits_prose_tokens_incrementally(registry):
    a = _agent(registry, '{"tool":"get_weather","arguments":{"city":"Paris"}}',
               "It is overcast in Paris.")
    events = list(a.run("weather in paris?"))
    types = [e["type"] for e in events]
    assert types[:2] == ["tool_call", "tool_result"]
    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert len(tokens) > 1 and "".join(tokens) == "It is overcast in Paris."
    assert types[-1] == "done"


def test_tool_call_json_is_never_streamed(registry):
    a = _agent(registry, '{"tool":"calculator","arguments":{"expression":"1+1"}}', "2")
    tokens = "".join(e["text"] for e in a.run("1+1") if e["type"] == "token")
    assert tokens == "2"


def test_lead_in_then_tool_call_executes_in_grammar_mode(registry):
    lead = "To calculate this, I'll use the calculator tool. Here's the JSON request:\n\n"
    a = _agent(registry, lead + '{"tool":"calculator","arguments":{"expression":"0.17*2340"}}',
               "17% of 2340 is 397.8.", use_grammar=True, use_router=False)
    events = list(a.run("What is 17% of 2340?"))
    done = events[-1]
    assert done["attempts"] == ["tool", "prose"]
    assert done["trace"][0]["result"]["output"] == 397.8
    shown = "".join(e["text"] for e in events if e["type"] == "token")
    assert "{" not in shown and shown.endswith("17% of 2340 is 397.8.")
    # history keeps the clean call, not the lead-in
    assert done["history"][1]["content"].startswith('{"tool": "calculator"')


def test_escaped_single_quotes_in_sql_are_accepted():
    raw = r'''{"tool":"sql_query","arguments":{"query":"SELECT name FROM employees WHERE city = \'Berlin\'"}}'''
    status, call = parse_tool_call(raw)
    assert status == "tool"
    assert call.arguments["query"] == "SELECT name FROM employees WHERE city = 'Berlin'"
    # an escaped backslash followed by a quote keeps both characters
    status, call = parse_tool_call(r'''{"tool":"file_io","arguments":{"action":"write","content":"a\\'b"}}''')
    assert status == "tool" and call.arguments["content"] == "a\\'b"


def test_lead_in_stays_invalid_without_grammar(registry):
    assert parse_tool_call('Sure: {"tool":"x"}', allow_preamble=True)[0] == "tool"
    a = _agent(registry, 'Sure: {"tool":"calculator","arguments":{"expression":"1"}}',
               '{"tool":"calculator","arguments":{"expression":"1"}}', "1.")
    assert a.step("1?")["attempts"] == ["invalid", "tool", "prose"]


def test_grammar_is_passed_to_model(registry):
    llm = FakeLLM(["hello"])
    Agent(llm, registry, use_grammar=True, use_router=False).step("hi")
    assert "tool-call" in llm.calls[0]["grammar"]


def test_history_is_carried_over(registry):
    llm = FakeLLM(["first", "second"])
    a = Agent(llm, registry, use_grammar=False)
    h = a.step("one")["history"]
    a.step("two", h)
    roles = [m["role"] for m in llm.calls[1]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]


def test_parse_tool_call_variants():
    assert parse_tool_call('```json\n{"tool":"calculator","arguments":{}}\n```')[0] == "tool"
    assert parse_tool_call('{"tool":"x"} trailing')[0] == "tool"
    assert parse_tool_call('{"tool": 3}')[0] == "invalid"
    assert parse_tool_call('{"tool":"x","arguments":[1]}')[0] == "invalid"
    assert parse_tool_call('Sure: {"tool":"x"}')[0] == "invalid"
    assert parse_tool_call("Just prose.")[0] == "prose"


# --- router step (grammar mode) ---------------------------------------------

def test_router_picks_tool_then_constrains_call_to_it(registry):
    llm = FakeLLM(["calculator", '{"tool":"calculator","arguments":{"expression":"2+2"}}',
                   "none", "It is 4."])
    a = Agent(llm, registry, use_grammar=True, use_router=True)
    out = a.step("2+2?")
    assert out["routes"] == ["calculator", "none"]
    assert out["attempts"] == ["tool", "prose"]
    assert out["reply"] == "It is 4."
    assert llm.calls[0]["grammar"] == a.router_grammar
    calc = next(s for s in registry.specs() if s.name == "calculator")
    assert llm.calls[1]["grammar"] == compile_grammar([calc], allow_prose=False)
    assert llm.calls[3]["grammar"] == PROSE_ONLY_GRAMMAR


def test_router_none_answers_in_prose(registry):
    llm = FakeLLM(["none", "Paris."])
    out = Agent(llm, registry, use_grammar=True, use_router=True).step("Capital of France?")
    assert out["reply"] == "Paris." and out["trace"] == []
    assert llm.calls[1]["grammar"] == PROSE_ONLY_GRAMMAR
    # the routing note is only shown to the router, not kept in history
    assert all("Before replying" not in m["content"] for m in out["history"])


def test_unrecognised_route_falls_back_to_combined_grammar(registry):
    llm = FakeLLM(["maybe", "Hello!"])
    a = Agent(llm, registry, use_grammar=True, use_router=True)
    assert a.step("hi")["reply"] == "Hello!"
    assert llm.calls[1]["grammar"] == a.grammar


def test_router_is_off_by_default(registry):
    llm = FakeLLM(["Hi!"])
    out = Agent(llm, registry, use_grammar=True).step("hi")
    assert out["routes"] == [] and len(llm.calls) == 1


def test_router_is_off_without_grammar(registry):
    a = Agent(FakeLLM(["Hi!"]), registry, use_grammar=False, use_router=True)
    assert not a.use_router and a.step("hi")["routes"] == []
