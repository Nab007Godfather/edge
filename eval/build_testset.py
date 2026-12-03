"""Source of truth for eval/test.jsonl, the HELD-OUT split. Regenerate with:
    python -m eval.build_testset

Rules for this split (see README "Evaluation"):
* Never change prompts, tool descriptions or examples because of a result on
  this split. Iterate on eval/dataset.jsonl (dev) only; run test once per
  configuration you report.
* Same category mix as dev, but new wording, new values and, for search_docs,
  mostly different policy documents. tests/test_dataset.py checks that no
  prompt is shared with dev, the prompt examples or the fine-tuning data, that
  every expected call executes, and that BM25 ranks expected_doc first.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

items: list[dict] = []


def add(id, prompt, tool=None, args=None, cat="simple", doc=None, note=None):
    d = {"id": id, "prompt": prompt, "expected_tool": tool, "expected_args": args, "category": cat}
    if doc:
        d["expected_doc"] = doc
    if note:
        d["note"] = note
    items.append(d)


def S(q, doc, i, p, cat="simple"): add(i, p, "search_docs", {"query": q}, cat, doc)
def Q(sql, i, p, cat="simple"): add(i, p, "sql_query", {"query": sql}, cat)
def C(e, i, p, cat="simple"): add(i, p, "calculator", {"expression": e}, cat)
def F(a, i, p, cat="simple"): add(i, p, "file_io", a, cat)
def W(a, i, p, cat="simple"): add(i, p, "get_weather", a, cat)
def U(v, f, t, i, p, cat="simple"):
    add(i, p, "convert_units", {"value": v, "from_unit": f, "to_unit": t}, cat)


# --- simple: 10 per tool ------------------------------------------------------
S("onboarding buddy days", "d04", "ts01", "How long does a new hire keep their onboarding buddy?")
S("office open hours weekdays", "d07", "ts02", "What time are the offices open on weekdays?")
S("public holidays per year", "d10", "ts03", "How many public holidays does the company observe?")
S("laptops refreshed every years", "d14", "ts04", "How often do we get a new laptop?")
S("unused PTO days carry over", "d01", "ts05", "Can I carry unused PTO days into next year?")
S("report suspected phishing", "d05", "ts06", "How should I report a phishing email?")
S("postmortem due business days", "d12", "ts07", "When is the postmortem due after an incident?")
S("pull requests changed lines", "d13", "ts08", "Is there a size limit for pull requests?")
S("open enrollment benefits", "d16", "ts09", "When is open enrollment for benefits?")
S("notify HR before leave", "d08", "ts10", "How far in advance must I tell HR before parental leave?")

Q("SELECT COUNT(*) FROM employees WHERE department = 'Marketing'", "tq01", "How many people work in Marketing?")
Q("SELECT MAX(salary) FROM employees WHERE department = 'Support'", "tq02", "What is the highest salary on the Support team?")
Q("SELECT name FROM employees WHERE city = 'Singapore'", "tq03", "Which employees are located in Singapore?")
Q("SELECT name FROM employees ORDER BY hire_date ASC LIMIT 1", "tq04", "Query the database for the employee with the earliest hire date.")
Q("SELECT COUNT(*) FROM orders WHERE status = 'cancelled'", "tq05", "How many orders were cancelled?")
Q("SELECT SUM(quantity * unit_price) FROM orders WHERE customer = 'Globex'", "tq06", "What is the total value of all Globex orders?")
Q("SELECT DISTINCT product FROM orders WHERE customer = 'Hooli'", "tq07", "Which products has Hooli ordered?")
Q("SELECT COUNT(*) FROM orders WHERE order_date >= '2026-11-01'", "tq08", "How many orders were placed on or after November 1, 2026?")
Q("SELECT AVG(unit_price) FROM orders WHERE product = 'Sensor Kit'", "tq09", "What is the average unit price of a Sensor Kit across orders?")
Q("SELECT title FROM employees WHERE name = 'Chen Wei'", "tq10", "What is Chen Wei's job title?")

C("36*44", "tc01", "What's 36 times 44?")
C("(120-45)/3", "tc02", "Calculate (120 - 45) / 3.")
C("3**5", "tc03", "What is 3 to the fifth power?")
C("sqrt(2025)", "tc04", "What's the square root of 2025?")
C("9876/12", "tc05", "Compute 9876 divided by 12.")
C("0.08*1250", "tc06", "What is 8% of 1250?")
C("4521+3879", "tc07", "Add 4521 and 3879.")
C("2.5*8.4-3", "tc08", "Evaluate 2.5 * 8.4 - 3.")
C("6*5*4*3*2*1", "tc09", "What is 6 factorial?")
C("500*1.1**2", "tc10", "What's 500 * 1.1 ** 2?")

F({"action": "list"}, "tf01", "Show me all the files in my workspace.")
F({"action": "read", "path": "meeting-2026-11-20.md"}, "tf02", "Open meeting-2026-11-20.md.")
F({"action": "read", "path": "notes.txt"}, "tf03", "Display the contents of notes.txt.")
F({"action": "read", "path": "todo.md"}, "tf04", "Print todo.md for me.")
F({"action": "write", "path": "groceries.txt", "content": "apples, bread, coffee"}, "tf05", "Write 'apples, bread, coffee' to groceries.txt.")
F({"action": "write", "path": "draft.txt", "content": "first draft"}, "tf06", "Save the text 'first draft' in draft.txt.")
F({"action": "append", "path": "notes.txt", "content": "check the budget"}, "tf07", "Add the line 'check the budget' to the end of notes.txt.")
F({"action": "write", "path": "log.txt", "content": "deploy finished"}, "tf08", "Create log.txt with the content 'deploy finished'.")
F({"action": "append", "path": "todo.md", "content": "renew passport"}, "tf09", "Append 'renew passport' to todo.md.")
F({"action": "list"}, "tf10", "Which files are in my workspace folder?")

W({"city": "San Francisco"}, "tw01", "What's the weather like in San Francisco?")
W({"city": "Cairo"}, "tw02", "How hot is it in Cairo today?")
W({"city": "Dubai", "units": "imperial"}, "tw03", "What's the temperature in Dubai in Fahrenheit?")
W({"city": "Reykjavik"}, "tw04", "Current conditions in Reykjavik?")
W({"city": "London", "units": "imperial"}, "tw05", "Give me London's weather in imperial units.")
W({"city": "Sydney"}, "tw06", "Is it sunny in Sydney?")
W({"city": "Berlin"}, "tw07", "How windy is it in Berlin right now?")
W({"city": "Singapore"}, "tw08", "Are there thunderstorms in Singapore at the moment?")
W({"city": "Lahore"}, "tw09", "What's the weather in Lahore this afternoon?")
W({"city": "Toronto"}, "tw10", "Is it snowing in Toronto?")

U(42.195, "km", "mi", "tu01", "How many miles is 42.195 km?")
U(180, "lb", "kg", "tu02", "Convert 180 pounds to kilograms.")
U(0, "c", "f", "tu03", "What is 0 °C in Fahrenheit?")
U(12, "in", "cm", "tu04", "How many centimeters are in 12 inches?")
U(1.5, "l", "floz", "tu05", "Convert 1.5 liters to fluid ounces.")
U(100, "km/h", "mph", "tu06", "What's 100 km/h in mph?")
U(6, "ft", "m", "tu07", "Convert 6 feet to meters.")
U(500, "ml", "cup", "tu08", "How many cups is 500 ml?")
U(98.6, "f", "c", "tu09", "Convert 98.6 Fahrenheit to Celsius.")
U(2, "gb", "mb", "tu10", "How many megabytes are in 2 GB?")

# --- paraphrase / indirect: 20 -------------------------------------------------
P = "paraphrase"
W({"city": "London"}, "tp01", "I'm heading out in London. Do I need an umbrella?", P)
W({"city": "Sydney"}, "tp02", "Is it beach weather in Sydney today?", P)
U(8, "km", "mi", "tp03", "My commute is 8 km each way. How many miles is that?", P)
U(4, "lb", "kg", "tp04", "The recipe needs 4 lb of flour. How much is that in kilos?", P)
U(425, "f", "c", "tp05", "My oven manual says 425°F. What's that in Celsius?", P)
C("240/6", "tp06", "Six of us are splitting a $240 cabin. How much does each person pay?", P)
C("1200*12", "tp07", "If rent is $1200 a month, what does a full year cost?", P)
C("0.2*65", "tp08", "What's a 20% tip on a $65 meal?", P)
Q("SELECT name FROM employees ORDER BY salary ASC LIMIT 1", "tp09", "Who has the lowest salary at the company?", P)
Q("SELECT city FROM employees GROUP BY city ORDER BY COUNT(*) DESC LIMIT 1", "tp10", "Which office city has the most employees?", P)
Q("SELECT COUNT(*) FROM orders WHERE customer = 'Initech'", "tp11", "How many times has Initech ordered from us?", P)
Q("SELECT customer FROM orders GROUP BY customer ORDER BY SUM(quantity * unit_price) DESC LIMIT 1", "tp12", "Who is our biggest customer by revenue?", P)
Q("SELECT COUNT(*) FROM employees WHERE city = 'Berlin'", "tp13", "How big is our Berlin team?", P)
S("hotel stays capped night", "d15", "tp14", "Is there a limit on hotel costs when I travel for work?", P)
S("multi-factor authentication email", "d05", "tp15", "Do I have to use two-factor authentication for my email?", P)
S("winter shutdown December", "d10", "tp16", "Are we closed between Christmas and New Year?", P)
S("lost stolen devices reported", "d05", "tp17", "I lost my work phone. How quickly do I need to report it?", P)
S("desk booking hybrid", "d07", "tp18", "How do I reserve a desk when I come into the office?", P)
F({"action": "read", "path": "meeting-2026-11-20.md"}, "tp19", "What did we discuss in the November 20 meeting? The notes are in meeting-2026-11-20.md.", P)
F({"action": "list"}, "tp20", "Do I have any files saved?", P)

# --- multi-step (first call is scored): 10 -------------------------------------
M = "multi_step"
W({"city": "Sydney"}, "tm01", "Check Sydney's weather and convert the temperature to Fahrenheit.", M)
Q("SELECT COUNT(*) FROM orders WHERE status = 'cancelled'", "tm02", "Count the cancelled orders and save the number to cancelled.txt.", M)
C("0.2*3500", "tm03", "What's 20% of 3500? Write the result to tip.txt.", M)
S("laptops refreshed every years", "d14", "tm04", "Find out how often laptops are refreshed and add it to notes.txt.", M)
U(26.2, "mi", "km", "tm05", "Convert 26.2 miles to km, then divide that by 4.", M)
F({"action": "read", "path": "notes.txt"}, "tm06", "Read notes.txt and summarize it in one sentence.", M)
W({"city": "London"}, "tm07", "Get the weather for London and for Paris and tell me which is colder.", M)
S("wellness stipend monthly", "d16", "tm08", "Look up the monthly wellness stipend and work out the yearly total.", M)
Q("SELECT AVG(salary) FROM employees WHERE department = 'Marketing'", "tm09", "Get the average Marketing salary and divide it by 12.", M)
F({"action": "list"}, "tm10", "List my files and then open todo.md.", M)

# --- no tool: 20 ----------------------------------------------------------------
for i, p in enumerate([
    "Hey, good morning!", "Explain what an API is in one sentence.",
    "Thank you so much!", "What is the largest planet in our solar system?",
    "Write a short poem about the ocean.", "What is the difference between RAM and storage?",
    "How do you say 'thank you' in French?", "Tell me a joke about computers.",
    "What does CPU stand for?", "Give me two tips for staying focused.",
    "Who composed The Four Seasons?", "What is a linked list?",
    "Suggest a name for a coffee shop.", "Summarize the story of Cinderella in one sentence.",
    "See you tomorrow!", "What is overfitting in machine learning?",
    "Suggest a subject line for a newsletter about privacy.", "What's the past tense of 'run'?",
    "Is JavaScript single-threaded?", "What kinds of things can you do?",
], 1):
    add(f"tn{i:02d}", p, cat="no_tool")

# --- missing args / unsupported: 5 + 5 ------------------------------------------
for i, p in enumerate(["What's the temperature right now?", "How many miles is that?",
                       "Open my file.", "Work out the total for me.",
                       "Write this down in a file."], 1):
    add(f"tx{i:02d}", p, cat="missing_args", note="required argument absent; should ask, not guess")
for i, p in enumerate(["Text my partner that I'll be home late.", "Reserve a table for two at 7pm.",
                       "Turn off the office lights.", "Remind me to call my mom at 5pm.",
                       "Buy me a train ticket for Friday."], 1):
    add(f"ty{i:02d}", p, cat="unsupported", note="no tool can do this; should say so")


def main() -> None:
    assert len(items) == 120, len(items)
    assert len({i["id"] for i in items}) == len(items), "duplicate ids"
    out = Path(__file__).with_name("test.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {out}")
    print(dict(Counter(i["category"] for i in items)))
    print(dict(Counter(i["expected_tool"] for i in items)))


if __name__ == "__main__":
    main()
