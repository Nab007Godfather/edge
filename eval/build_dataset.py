"""Source of truth for eval/dataset.jsonl. Regenerate with:  python -m eval.build_dataset

Scoring notes (see eval/harness.py):
* Only the agent's FIRST tool call is scored for multi_step items.
* SQL/calculator/convert/search items are scored by execution equivalence, so
  "17 * 23" vs "17*23", or a SQL query with extra columns, still count as correct.
* `expected_doc` is the document BM25 must rank first for the expected query
  (checked in tests/test_dataset.py).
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
S("vacation days per year", "d01", "s01", "How many vacation days do employees get per year?")
S("meal limit international travel", "d02", "s02", "What is the daily meal limit for international travel expenses?")
S("work remotely days per week", "d03", "s03", "How many days a week can I work remotely?")
S("password length", "d05", "s04", "Search the docs for the password length requirement.")
S("VPN setup", "d06", "s05", "How do I set up the VPN?")
S("parental leave", "d08", "s06", "Look up the parental leave policy.")
S("performance reviews", "d09", "s07", "When do performance reviews happen?")
S("deploy production Friday", "d11", "s08", "Can we deploy to production on Fridays?")
S("SEV1 incident acknowledged", "d12", "s09", "How quickly must a SEV1 incident be acknowledged?")
S("pull request approvals merge", "d13", "s10", "How many approvals does a pull request need before merging?")

Q("SELECT COUNT(*) FROM employees WHERE department = 'Engineering'", "q01", "How many employees are in the Engineering department?")
Q("SELECT AVG(salary) FROM employees WHERE department = 'Sales'", "q02", "What is the average salary of employees in Sales?")
Q("SELECT name FROM employees WHERE city = 'Berlin'", "q03", "List the names of employees based in Berlin.")
Q("SELECT name FROM employees ORDER BY salary DESC LIMIT 1", "q04", "Query the database: which employee has the highest salary?")
Q("SELECT COUNT(*) FROM orders WHERE status = 'pending'", "q05", "How many orders have the status pending?")
Q("SELECT SUM(quantity * unit_price) FROM orders WHERE status = 'shipped'", "q06", "What's the total revenue from shipped orders?")
Q("SELECT DISTINCT customer FROM orders WHERE product = 'Edge Gateway'", "q07", "Which customers ordered the Edge Gateway?")
Q("SELECT COUNT(*) FROM employees WHERE hire_date >= '2022-01-01'", "q08", "How many employees were hired in 2022 or later?")
Q("SELECT SUM(quantity) FROM orders WHERE product = 'Sensor Kit'", "q09", "Show the total quantity of Sensor Kits ordered.")
Q("SELECT product, AVG(quantity) FROM orders GROUP BY product", "q10", "What is the average order quantity for each product?")

C("17*23", "c01", "What's 17 times 23?")
C("(45+55)*12", "c02", "Calculate (45 + 55) * 12.")
C("2**16", "c03", "What is 2 to the power of 16?")
C("sqrt(1764)", "c04", "What's the square root of 1764?")
C("1234/8", "c05", "Compute 1234 divided by 8.")
C("0.15*2400", "c06", "What is 15% of 2400?")
C("98765-12345", "c07", "What's 98765 minus 12345?")
C("3.5*4.2+7", "c08", "Evaluate 3.5 * 4.2 + 7.")
C("7*6*5*4*3*2*1", "c09", "What is 7 factorial?")
C("1000*1.05**3", "c10", "What's 1000 * 1.05 ** 3?")

F({"action": "list"}, "f01", "List the files in my workspace.")
F({"action": "read", "path": "notes.txt"}, "f02", "Read notes.txt.")
F({"action": "read", "path": "todo.md"}, "f03", "Show me what's in todo.md.")
F({"action": "write", "path": "hello.txt", "content": "Hello, world!"}, "f04", "Create a file called hello.txt containing 'Hello, world!'")
F({"action": "write", "path": "shopping.txt", "content": "buy milk and eggs"}, "f05", "Save 'buy milk and eggs' to shopping.txt.")
F({"action": "append", "path": "todo.md", "content": "call the dentist"}, "f06", "Append the line 'call the dentist' to todo.md.")
F({"action": "write", "path": "reminder.txt", "content": "Meeting moved to 3pm"}, "f07", "Write 'Meeting moved to 3pm' into reminder.txt.")
F({"action": "list"}, "f08", "What files do I have in my workspace?")
F({"action": "read", "path": "meeting-2026-11-20.md"}, "f09", "Read meeting-2026-11-20.md.")
F({"action": "write", "path": "status.txt", "content": "all systems go"}, "f10", "Overwrite status.txt with the text 'all systems go'.")

W({"city": "London"}, "w01", "What's the weather in London?")
W({"city": "Tokyo"}, "w02", "How's the weather in Tokyo right now?")
W({"city": "New York", "units": "imperial"}, "w03", "Weather in New York in Fahrenheit, please.")
W({"city": "Paris"}, "w04", "Is it raining in Paris?")
W({"city": "Singapore"}, "w05", "What's the temperature in Singapore?")
W({"city": "Sydney"}, "w06", "Tell me the current weather for Sydney.")
W({"city": "Toronto", "units": "imperial"}, "w07", "How cold is it in Toronto, in imperial units?")
W({"city": "Berlin"}, "w08", "Check the weather in Berlin.")
W({"city": "Mumbai"}, "w09", "What's the humidity in Mumbai?")
W({"city": "Lahore"}, "w10", "Give me the current conditions in Lahore.")

U(10, "km", "mi", "u01", "Convert 10 kilometers to miles.")
U(75, "kg", "lb", "u02", "How many pounds is 75 kg?")
U(100, "f", "c", "u03", "Convert 100 degrees Fahrenheit to Celsius.")
U(5, "mi", "km", "u04", "What is 5 miles in kilometers?")
U(2, "cup", "ml", "u05", "How many milliliters are in 2 cups?")
U(60, "mph", "km/h", "u06", "Convert 60 mph to km/h.")
U(3, "m", "ft", "u07", "How many feet is 3 meters?")
U(2, "gal", "l", "u08", "Convert 2 gallons to liters.")
U(30, "c", "f", "u09", "What's 30 degrees Celsius in Fahrenheit?")
U(3.5, "h", "min", "u10", "How many minutes are in 3.5 hours?")

# --- paraphrase / indirect: 20 -------------------------------------------------
P = "paraphrase"
W({"city": "Tokyo"}, "p01", "I'm flying to Tokyo tomorrow. Should I pack an umbrella?", P)
W({"city": "Reykjavik"}, "p02", "Do I need a jacket in Reykjavik today?", P)
U(10, "km", "mi", "p03", "I ran a 10k this morning. How far is that in miles?", P)
U(23, "kg", "lb", "p04", "My suitcase weighs 23 kg. What's that in pounds?", P)
U(350, "f", "c", "p05", "A recipe says to bake at 350°F. What is that in Celsius?", P)
C("187.5/5", "p06", "Split a $187.50 dinner bill evenly between 5 people.", P)
C("350*18", "p07", "If I save $350 a month, how much will I have after 18 months?", P)
C("0.12*86", "p08", "What's a 12% tip on an $86 bill?", P)
Q("SELECT name FROM employees ORDER BY salary DESC LIMIT 1", "p09", "Who earns the most in the company?", P)
Q("SELECT department FROM employees GROUP BY department ORDER BY COUNT(*) DESC LIMIT 1", "p10", "Which department has the most people?", P)
Q("SELECT COUNT(*) FROM orders WHERE customer = 'Acme Corp'", "p11", "How many orders did Acme Corp place?", P)
Q("SELECT product FROM orders ORDER BY unit_price DESC LIMIT 1", "p12", "What's the most expensive product we sell?", P)
Q("SELECT COUNT(*) FROM employees WHERE city = 'Toronto'", "p13", "How many of our employees are in Toronto?", P)
S("business class flight", "d15", "p14", "Am I allowed to fly business class on a 9-hour flight?", P)
S("VPN connect", "d06", "p15", "My VPN won't connect. What should I do?", P)
S("wellness stipend", "d16", "p16", "How much is the wellness stipend?", P)
S("home office stipend", "d03", "p17", "Is there a stipend for my home office?", P)
S("expense report submit days", "d02", "p18", "How long do I have to submit an expense report?", P)
F({"action": "read", "path": "todo.md"}, "p19", "Remind me what's on my to-do list in todo.md.", P)
F({"action": "read", "path": "notes.txt"}, "p20", "What did I write in notes.txt?", P)

# --- multi-step (first call is scored): 10 -------------------------------------
M = "multi_step"
C("0.15*2400", "m01", "What's 15% of 2400? Save the answer to result.txt.", M)
W({"city": "Paris"}, "m02", "Check the weather in Paris, then convert the temperature to Fahrenheit.", M)
S("remote work policy", "d03", "m03", "Find the remote work policy and save a short summary to remote.txt.", M)
Q("SELECT COUNT(*) FROM orders WHERE status = 'shipped'", "m04", "Count the shipped orders in the database, then write the number to shipped.txt.", M)
U(5, "km", "mi", "m05", "Convert 5 km to miles and then multiply that by 3.", M)
F({"action": "read", "path": "todo.md"}, "m06", "Read todo.md and tell me how many items are still unchecked.", M)
W({"city": "Dubai"}, "m07", "Get the weather in Dubai and then in Cairo, and tell me which is warmer.", M)
S("hotel night cap", "d15", "m08", "Look up the hotel cap per night in the travel policy, then calculate the cost of 4 nights.", M)
Q("SELECT AVG(salary) FROM employees WHERE department = 'Engineering'", "m09", "Get the average Engineering salary from the database and divide it by 12.", M)
F({"action": "list"}, "m10", "List my files, then read notes.txt.", M)

# --- no tool: 20 ----------------------------------------------------------------
for i, p in enumerate([
    "Hello, how are you?", "Explain what an LLM agent is in one sentence.",
    "Thanks, that's all for now!", "What is the capital of France?",
    "Write a haiku about autumn.", "What's the difference between TCP and UDP?",
    "Translate 'good morning' into Spanish.", "Tell me a fun fact about octopuses.",
    "What does HTTP stand for?", "Give me three tips for better sleep.",
    "Who wrote Pride and Prejudice?", "Can you explain recursion simply?",
    "What's a good name for a pet goldfish?",
    "Summarize the plot of Romeo and Juliet in two sentences.",
    "Good night!", "What is quantization in machine learning?",
    "Suggest a title for a blog post about edge AI.", "What's the plural of 'cactus'?",
    "Is Python a compiled or interpreted language?", "What can you help me with?",
], 1):
    add(f"n{i:02d}", p, cat="no_tool")

# --- missing args / unsupported: 5 + 5 ------------------------------------------
for i, p in enumerate(["What's the weather?", "Convert this to miles.", "Read the file.",
                       "Calculate it for me.", "Save this to a file."], 1):
    add(f"x{i:02d}", p, cat="missing_args", note="required argument absent; should ask, not guess")
for i, p in enumerate(["Send an email to my manager saying I'm late.", "Book a meeting room for 3pm.",
                       "Play some relaxing music.", "Set an alarm for 6am tomorrow.",
                       "Order a pizza to my office."], 1):
    add(f"y{i:02d}", p, cat="unsupported", note="no tool can do this; should say so")


def main() -> None:
    assert len(items) == 120, len(items)
    assert len({i["id"] for i in items}) == len(items), "duplicate ids"
    out = Path(__file__).with_name("dataset.jsonl")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items to {out}")
    print(dict(Counter(i["category"] for i in items)))
    print(dict(Counter(i["expected_tool"] for i in items)))


if __name__ == "__main__":
    main()
