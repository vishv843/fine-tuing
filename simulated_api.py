"""In-memory simulated API used for execution-correctness checks."""
from tool_spec import validate_call


def initial_state():
    return {
        "events": [
            {"title": "team sync", "date": "tomorrow", "time": "10:00"},
            {"title": "dentist appointment", "date": "2027-03-03", "time": None},
        ],
        "reminders": [{"title": "pay rent", "date": "friday", "time": "09:00"}],
        "tasks": [{"title": "submit assignment", "due_date": "tomorrow", "priority": "high", "done": False}],
        "messages": [],
        "contacts": [{"name": "Alice"}, {"name": "Bob"}, {"name": "Priya"}],
        "files": [{"name": "budget_2027.xlsx"}, {"name": "lab_report.pdf"}, {"name": "notes.txt"}],
    }


def _find(items, title):
    t = title.lower().strip()
    for it in items:
        if it["title"].lower() == t:
            return it
    return None


def execute(call, state):
    """Execute a validated call against state (mutated in place). Returns (ok, result)."""
    if validate_call(call):
        return False, "invalid_call"
    name, a = call["tool"], call["arguments"]
    if name == "create_event":
        state["events"].append({"title": a["title"], "date": a["date"],
                                "time": a.get("time"), "location": a.get("location"),
                                "attendees": a.get("attendees", [])})
        return True, "created"
    if name == "delete_event":
        ev = _find(state["events"], a["title"])
        if ev is None or ("date" in a and ev["date"] != a["date"]):
            return False, "not_found"
        state["events"].remove(ev)
        return True, "deleted"
    if name == "search_events":
        q = a["query"].lower()
        hits = [e["title"] for e in state["events"] if q in e["title"].lower()]
        return True, sorted(hits)
    if name == "create_reminder":
        state["reminders"].append({"title": a["title"], "date": a["date"], "time": a.get("time")})
        return True, "created"
    if name == "delete_reminder":
        rem = _find(state["reminders"], a["title"])
        if rem is None:
            return False, "not_found"
        state["reminders"].remove(rem)
        return True, "deleted"
    if name == "send_message":
        state["messages"].append({"to": a["recipient"], "text": a["message"]})
        return True, "sent"
    if name == "get_contact":
        hits = [c["name"] for c in state["contacts"] if c["name"].lower() == a["name"].lower()]
        return (True, hits) if hits else (False, "not_found")
    if name == "create_task":
        state["tasks"].append({"title": a["title"], "due_date": a.get("due_date"),
                               "priority": a.get("priority"), "done": False})
        return True, "created"
    if name == "complete_task":
        task = _find(state["tasks"], a["title"])
        if task is None:
            return False, "not_found"
        task["done"] = True
        return True, "completed"
    if name == "search_file":
        q = a["query"].lower()
        hits = [f["name"] for f in state["files"] if q in f["name"].lower()]
        return True, sorted(hits)
    return False, "unknown_tool"


def execution_outcome(call):
    """Run a call on a fresh copy of the initial state; return a comparable outcome."""
    state = initial_state()
    ok, result = execute(call, state)
    return {"ok": ok, "result": result, "state": state}


def same_outcome(pred_call, gold_call):
    return execution_outcome(pred_call) == execution_outcome(gold_call)
