"""Generate supervised fine-tuning data for the agent's tool-calling decisions.

    python -m train.make_sft_data --format legacy --out train/out/sft.jsonl

Each line is {"kind", "history", "target"}:
* history: chat messages after the system prompt (user turns, and for
  follow-up examples an assistant call plus its real tool result). The trainer
  renders the full prompt with the agent's own Agent._messages(), so training
  and inference see the same system prompt, tool list and call format.
* target: the assistant reply to learn - a tool call in the chosen format, a
  fixed reply (clarifying question / can't-do), or null for general questions,
  whose answers the trainer takes from the base model itself (self-distillation),
  so fine-tuning teaches WHEN to call tools without changing how it chats.

Leakage guards (also enforced in tests/test_dataset.py):
* no prompt equal to, or a near-duplicate of (word Jaccard >= 0.6), any dev or
  test prompt or prompt example;
* no search/SQL/calculator/unit example whose call equals a dev/test expected
  call (their arguments carry the answer). Weather and file calls have tiny
  argument spaces (15 cities, a few files), so for them only the prompt filter
  applies.
Tool examples are executed against the real tools; ones that fail are dropped.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
from pathlib import Path

from edge_agent.agent.loop import FEW_SHOT, call_json
from edge_agent.tools.builtin import build_registry
from eval.loader import load

DOC_TOPICS = {
    "d01": ["vacation days", "PTO accrual", "requesting vacation", "time off requests"],
    "d02": ["expense reports", "meal allowance", "receipts for expenses"],
    "d03": ["remote work", "hybrid work", "core collaboration hours"],
    "d04": ["onboarding", "security awareness training", "onboarding check-ins"],
    "d05": ["password rules", "MFA", "phishing"],
    "d06": ["VPN", "WireGuard setup", "VPN configuration"],
    "d07": ["office locations", "visitor registration"],
    "d08": ["parental leave", "caregiver leave"],
    "d09": ["performance reviews", "promotions", "salary adjustments"],
    "d10": ["company holidays", "holiday calendar"],
    "d11": ["production deploys", "canary releases", "rollbacks"],
    "d12": ["incident response", "on-call", "SEV1 incidents"],
    "d13": ["code review", "pull request approvals"],
    "d14": ["laptop replacement", "IT equipment", "monitors and peripherals"],
    "d15": ["business travel", "flight class", "travel booking"],
    "d16": ["health benefits", "dental and vision coverage"],
}
SEARCH_T = ["What's the policy on {t}?", "What does the handbook say about {t}?",
            "Tell me about {t} here.", "What are our rules for {t}?",
            "Quick question about {t}: what's the policy?", "Where can I read about {t}?",
            "Explain our {t} policy.", "I need the company guidance on {t}."]

DEPTS = ["Engineering", "Sales", "Marketing", "Finance", "Support"]
CITIES = ["Berlin", "Toronto", "Singapore"]
CUSTOMERS = ["Acme Corp", "Globex", "Initech", "Umbrella", "Hooli", "Stark Ind", "Wayne Ent"]
PRODUCTS = ["Edge Gateway", "Sensor Kit", "Support Plan"]
STATUSES = ["shipped", "pending", "cancelled"]
SQL_T = [  # (question templates, sql with ? placeholders, slot pool)
    (["How many employees are in {v}?", "Count the people in the {v} department.",
      "What's the headcount of {v}?"],
     "SELECT COUNT(*) FROM employees WHERE department = ?", DEPTS),
    (["What's the average salary in {v}?", "Mean pay for the {v} department?"],
     "SELECT AVG(salary) FROM employees WHERE department = ?", DEPTS),
    (["Who is the best-paid person in {v}?", "Top earner in the {v} department?"],
     "SELECT name FROM employees WHERE department = ? ORDER BY salary DESC LIMIT 1", DEPTS),
    (["Who works in our {v} office?", "List the staff based in {v}.",
      "Which people are located in {v}?"],
     "SELECT name FROM employees WHERE city = ?", CITIES),
    (["How many orders has {v} placed?", "Number of orders from {v}?"],
     "SELECT COUNT(*) FROM orders WHERE customer = ?", CUSTOMERS),
    (["How much revenue came from {v}?", "Total order value for {v}?"],
     "SELECT SUM(quantity * unit_price) FROM orders WHERE customer = ?", CUSTOMERS),
    (["Which customers bought the {v}?", "Who has ordered a {v}?"],
     "SELECT DISTINCT customer FROM orders WHERE product = ?", PRODUCTS),
    (["How many {v} orders are there?", "Count orders with status {v}."],
     "SELECT COUNT(*) FROM orders WHERE status = ?", STATUSES),
    (["How many units of {v} have been ordered in total?"],
     "SELECT SUM(quantity) FROM orders WHERE product = ?", PRODUCTS),
]
SQL_FIXED = [
    ("Which department pays the most on average?",
     "SELECT department FROM employees GROUP BY department ORDER BY AVG(salary) DESC LIMIT 1"),
    ("List every employee with their title.", "SELECT name, title FROM employees"),
    ("What's the newest hire's name?", "SELECT name FROM employees ORDER BY hire_date DESC LIMIT 1"),
    ("How many orders are in the database?", "SELECT COUNT(*) FROM orders"),
    ("Which product sells for the lowest unit price?",
     "SELECT product FROM orders ORDER BY unit_price ASC LIMIT 1"),
]

CITIES_W = ["London", "Paris", "Berlin", "Tokyo", "New York", "Toronto", "Singapore", "Sydney",
            "Dubai", "Lahore", "Karachi", "Mumbai", "Cairo", "San Francisco", "Reykjavik"]
WEATHER_T = ["What's it like outside in {c}?", "Weather report for {c}, please.",
             "How's {c} looking weather-wise?", "Do I need a coat in {c}?",
             "What are conditions like in {c} now?", "Temperature check for {c}?",
             "Should I wear sunscreen in {c} today?", "Any chance of rain over {c} right now?",
             "Pull up the current {c} weather.", "Is it cold or warm in {c} at the moment?"]
WEATHER_IMP_T = ["{c} weather in Fahrenheit?", "What's the temperature in {c}, imperial units?"]

UNIT_PAIRS = [("km", "mi", "kilometers", "miles"), ("mi", "km", "miles", "kilometers"),
              ("kg", "lb", "kg", "pounds"), ("lb", "kg", "pounds", "kg"),
              ("c", "f", "°C", "°F"), ("f", "c", "°F", "°C"), ("m", "ft", "meters", "feet"),
              ("ft", "m", "feet", "meters"), ("l", "gal", "liters", "gallons"),
              ("gal", "l", "gallons", "liters"), ("oz", "g", "ounces", "grams"),
              ("cm", "in", "cm", "inches"), ("mph", "km/h", "mph", "km/h"),
              ("h", "min", "hours", "minutes"), ("mb", "gb", "MB", "GB")]
UNIT_T = ["Convert {v} {a} to {b}.", "How many {b} is {v} {a}?", "{v} {a} in {b}?",
          "What's {v} {a} expressed in {b}?"]

CALC_T = [("What's {a} times {b}?", "{a}*{b}"), ("Add {a} and {b}.", "{a}+{b}"),
          ("What is {a} minus {b}?", "{a}-{b}"), ("Divide {a} by {b}.", "{a}/{b}"),
          ("What's {b} percent of {a}?", "{a}*{b}/100"), ("{a} squared?", "{a}**2"),
          ("Compute ({a} + {b}) * 3.", "({a}+{b})*3")]

FILES = ["plan.txt", "budget.md", "agenda.txt", "reading-list.md", "summary.txt", "notes.txt",
         "todo.md", "contacts.txt", "goals.md", "meeting-prep.md", "packing-list.txt"]
FILE_T = [({"action": "list"}, ["What's in my workspace?", "Show my saved files.",
                                "List everything in the workspace.", "Which documents have I saved?",
                                "Give me a listing of my workspace files."]),
          ({"action": "read", "path": "{f}"}, ["Read {f}.", "What's inside {f}?",
                                               "Show me {f}.", "Load {f} and show it to me."]),
          ({"action": "write", "path": "{f}", "content": "{x}"},
           ["Write '{x}' to {f}.", "Save '{x}' into {f}."]),
          ({"action": "append", "path": "{f}", "content": "{x}"},
           ["Append '{x}' to {f}.", "Add '{x}' at the end of {f}."])]
FILE_TEXT = ["call the vendor", "ship v2 on Monday", "book flights", "review the budget",
             "send the slides"]

GENERAL_T = ["Explain {x} in one sentence.", "What is {x}?", "Give me a simple definition of {x}.",
             "Help me understand {x}.", "Describe {x} to a beginner."]
GENERAL_X = ["photosynthesis", "a black hole", "inflation", "machine learning", "a database index",
             "DNS", "an operating system", "gravity", "a neural network", "blockchain",
             "a compiler", "encryption", "a virus", "the internet", "cloud computing",
             "an algorithm", "climate change", "a recession", "a hash table", "latency",
             "a firewall", "an API key", "open source software", "a spreadsheet", "bandwidth",
             "the stock market", "a vaccine", "renewable energy", "a load balancer", "caching",
             "version control", "a mortgage", "an index fund", "a microservice", "a container",
             "the water cycle", "plate tectonics", "a sonnet", "supply and demand", "a GPU"]
CHAT = ["Hi!", "Hello there.", "How's it going?", "Thanks for the help.", "Bye!", "Have a nice day.",
        "You're great, thanks.", "Good evening!", "Can you help me today?", "Who are you?",
        "Write a limerick about a cat.", "Give me a fun fact about space.",
        "Recommend a good habit for mornings.", "Translate 'see you soon' into German.",
        "What's a synonym for 'happy'?", "Write a one-line motivational quote.",
        "Name three primary colors.", "How many continents are there?",
        "What's the capital of Japan?", "Who wrote Hamlet?"]
CLARIFY = [("Check the weather for me.", "Which city should I check?"),
           ("Convert that to pounds.", "What value should I convert to pounds?"),
           ("Read it to me.", "Which file should I read?"),
           ("Add these up.", "Which numbers should I add?"),
           ("Store that in a file.", "What should I save, and in which file?"),
           ("How warm is it outside?", "Which city are you in?"),
           ("Look it up in the database.", "What would you like me to look up?"),
           ("What's that in Celsius?", "Which temperature should I convert to Celsius?"),
           ("Is it raining there?", "Which city do you mean?"),
           ("Run the numbers.", "Which numbers should I calculate with?"),
           ("Open the document.", "Which file would you like me to open?"),
           ("Query the sales data.", "What would you like to know from the sales data?"),
           ("Change it to metric.", "Which value should I convert to metric?"),
           ("Append my note.", "What should the note say, and which file should I add it to?"),
           ("Check the forecast.", "Which city's weather should I check?"),
           ("What's the policy?", "Which policy are you asking about?"),
           ("Multiply them.", "Which numbers should I multiply?"),
           ("Save my list.", "What should the list contain, and what should I name the file?"),
           ("Find that in the handbook.", "What topic should I look up in the handbook?"),
           ("Convert 30.", "What unit is 30 in, and what should I convert it to?")]
CANT = "I can't do that. I can search company docs, query the database, calculate, manage files in your workspace, check the weather, or convert units."
UNSUPPORTED = ["Email the team the agenda.", "Call my manager.", "Post this on Slack.",
               "Order new headphones for me.", "Schedule a dentist appointment.",
               "Turn up the heating.", "Print this document.", "Pay my electricity bill.",
               "Book me a taxi to the airport.", "Send a calendar invite for Monday.",
               "Open Spotify.", "Lock my screen.", "Transfer $50 to my savings account.",
               "Start a video call with the team.", "Delete my browser history.",
               "Order lunch for the office."]


ANSWER_TOOLS = {"search_docs", "sql_query", "calculator", "convert_units"}


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def _canon(tool: str, args: dict) -> str:
    return tool + json.dumps(args, sort_keys=True).lower()


def blocked_prompts() -> list[str]:
    prompts = [it.prompt for p in ("eval/dataset.jsonl", "eval/test.jsonl") for it in load(p)]
    return prompts + [u for u, _ in FEW_SHOT]


def blocked_calls() -> set[str]:
    return {_canon(it.expected_tool, it.expected_args)
            for p in ("eval/dataset.jsonl", "eval/test.jsonl") for it in load(p)
            if it.expected_tool}


def tool_examples(rng: random.Random) -> list[tuple]:
    """(prompt, tool, args[, expected_doc]) candidates, before filtering."""
    out = []
    for doc, topics in DOC_TOPICS.items():
        for t in topics:
            for tmpl in SEARCH_T:
                out.append((tmpl.format(t=t), "search_docs", {"query": t}, doc))
    for qs, sql, pool in SQL_T:
        for v in pool:
            for q in qs:
                out.append((q.format(v=v), "sql_query", {"query": sql, "params": [v]}))
    out += [(q, "sql_query", {"query": sql}) for q, sql in SQL_FIXED]
    for c in CITIES_W:
        for tmpl in WEATHER_T:
            out.append((tmpl.format(c=c), "get_weather", {"city": c}))
        out.append((rng.choice(WEATHER_IMP_T).format(c=c), "get_weather",
                    {"city": c, "units": "imperial"}))
    for a, b, an, bn in UNIT_PAIRS:
        for tmpl in UNIT_T:
            for v in rng.sample([1, 2, 3, 5, 7, 12, 15, 20, 25, 40, 64, 100, 250], 3):
                out.append((tmpl.format(v=v, a=an, b=bn), "convert_units",
                            {"value": v, "from_unit": a, "to_unit": b}))
    for _ in range(220):
        q, e = rng.choice(CALC_T)
        a, b = rng.randint(11, 999), rng.randint(2, 99)
        out.append((q.format(a=a, b=b), "calculator", {"expression": e.format(a=a, b=b)}))
    for args_t, qs in FILE_T:
        for q in qs:
            for f in FILES:
                x = rng.choice(FILE_TEXT)
                args = {k: v.format(f=f, x=x) for k, v in args_t.items()}
                out.append((q.format(f=f, x=x), "file_io", args))
    return out


def summarize(tool: str, args: dict, output) -> str:
    """A short, factual final answer built from a real tool result."""
    if tool == "calculator":
        return f"The answer is {output}."
    if tool == "convert_units":
        return f"{args['value']} {args['from_unit']} is {output['result']} {output['to_unit']}."
    if tool == "get_weather":
        return (f"It's {output['temperature']}°{output['temperature_unit']} and "
                f"{output['condition']} in {output['city']}.")
    if tool == "search_docs":
        return output[0]["text"].split(". ")[0].rstrip(".") + "."
    if tool == "sql_query":
        vals = [", ".join(str(v) for v in r) for r in output["rows"]]
        return "The result is " + ("; ".join(vals) if vals else "empty") + "."
    if tool == "file_io":
        if args["action"] == "list":
            return "Your workspace contains: " + ", ".join(str(x) for x in output) + "."
        if args["action"] == "read":
            return f"Here is {args['path']}:\n{str(output)[:300]}"
        return f"Done - saved to {args['path']}."
    return "Done."


def build(call_format: str, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    block_p = [_words(p) for p in blocked_prompts()]
    block_c = blocked_calls()

    def ok_prompt(p: str) -> bool:
        w = _words(p)
        return all(_jaccard(w, b) < 0.6 for b in block_p)

    rows, seen = [], set()
    with tempfile.TemporaryDirectory() as tmp:
        reg = build_registry(Path(tmp) / "workspace")
        for prompt, tool, args, *doc in tool_examples(rng):
            exact_blocked = tool in ANSWER_TOOLS and _canon(tool, args) in block_c
            if prompt in seen or not ok_prompt(prompt) or exact_blocked:
                continue
            res = reg.call(tool, args)
            if not res.ok:
                continue
            if doc and not (res.output and res.output[0]["id"] == doc[0]):
                continue   # only teach queries that actually retrieve the right policy
            seen.add(prompt)
            call = call_json(tool, args, call_format)
            user = {"role": "user", "content": prompt}
            rows.append({"kind": f"call:{tool}", "history": [user], "target": call})
            if rng.random() < 0.35:   # follow-up step: answer from the real result
                tool_role = "ipython" if call_format == "native" else "tool"
                rows.append({"kind": "answer", "target": summarize(tool, args, res.output),
                             "history": [user, {"role": "assistant", "content": call},
                                         {"role": tool_role, "content": json.dumps(
                                             res.model_dump(exclude_none=True), default=str)}]})
    prose = [(t.format(x=x), None) for t in GENERAL_T for x in GENERAL_X]
    prose += [(c, None) for c in CHAT] + CLARIFY + [(u, CANT) for u in UNSUPPORTED]
    for prompt, target in prose:
        if prompt in seen or not ok_prompt(prompt):
            continue
        seen.add(prompt)
        kind = "distill" if target is None else "fixed"
        rows.append({"kind": kind, "history": [{"role": "user", "content": prompt}],
                     "target": target})
    rng.shuffle(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--format", dest="call_format", choices=["legacy", "native"], default="native")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="train/out/sft.jsonl")
    a = ap.parse_args(argv)
    rows = build(a.call_format, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for r in rows:
        k = r["kind"].split(":")[0]
        kinds[k] = kinds.get(k, 0) + 1
    print(f"wrote {len(rows)} examples to {out} (format={a.call_format}): {kinds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
