"""Eval splits and fine-tuning data: correctness and leakage guards."""
from collections import Counter

import pytest

from edge_agent.agent.loop import FEW_SHOT, parse_tool_call
from eval.loader import load
from train.make_sft_data import ANSWER_TOOLS, _canon, _jaccard, _words, blocked_calls, build

DEV, TEST = "eval/dataset.jsonl", "eval/test.jsonl"


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


@pytest.mark.parametrize("path", [DEV, TEST])
def test_every_expected_call_executes(registry, path):
    for it in load(path):
        if not it.expected_tool:
            continue
        res = registry.call(it.expected_tool, it.expected_args)
        assert res.ok, (it.id, res.error)
        if it.expected_tool == "search_docs":
            assert res.output[0]["id"] == it.expected_doc, it.id


def test_splits_have_the_same_shape_and_share_no_prompt():
    dev, test = load(DEV), load(TEST)
    assert len(dev) == len(test) == 120
    assert Counter(i.category for i in dev) == Counter(i.category for i in test)
    dev_p = {_norm(i.prompt) for i in dev}
    test_p = {_norm(i.prompt) for i in test}
    shot_p = {_norm(u) for u, _ in FEW_SHOT}
    assert not dev_p & test_p
    assert not shot_p & (dev_p | test_p)


def test_few_shot_calls_are_schema_valid(registry):
    for _, reply in FEW_SHOT:
        if not isinstance(reply, str):
            tool, args = reply
            clean, err = registry.validate(tool, args)
            assert err is None, (tool, err)


@pytest.fixture(scope="module")
def sft_rows():
    return build("native", seed=0)


def test_sft_data_does_not_leak_eval_prompts(sft_rows):
    blocked = [_words(i.prompt) for p in (DEV, TEST) for i in load(p)]
    calls = blocked_calls()
    for r in sft_rows:
        w = _words(r["history"][0]["content"])
        assert all(_jaccard(w, b) < 0.6 for b in blocked), r["history"][0]["content"]
        if r["kind"].startswith("call:"):
            status, call = parse_tool_call(r["target"])
            assert status == "tool"
            if call.tool in ANSWER_TOOLS:
                assert _canon(call.tool, call.arguments) not in calls


def test_sft_targets_are_valid_calls_or_brace_free_prose(registry, sft_rows):
    kinds = Counter(r["kind"].split(":")[0] for r in sft_rows)
    assert kinds["call"] > 500 and kinds["distill"] > 100 and kinds["fixed"] > 20
    for r in sft_rows:
        if r["kind"].startswith("call:"):
            _, call = parse_tool_call(r["target"])
            assert registry.validate(call.tool, call.arguments)[1] is None
        elif r["target"] is not None:
            assert "{" not in r["target"]   # the grammar never lets prose contain "{"
