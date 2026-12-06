"""Rule-based baseline: keyword/regex tool selection plus heuristic argument extraction.

Used to test whether a neural model is actually necessary for this task. Runs on CPU.
"""
import re

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"], start=1)}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# First matching rule wins; order encodes priority (e.g. "cancel the reminder" before "cancel").
RULES = [
    ("send_message", r"\btext\b|message|saying|\btell\b|shoot|\blet \w+ know"),
    ("get_contact", r"contact|phone number|saved\?|details|\binfo\b"),
    ("delete_reminder", r"(delete|remove|cancel|stop|clear|forget).*reminder"),
    ("create_reminder", r"remind|ping me|nudge|don't let me forget"),
    ("complete_task", r"\bdone\b|finished|check off|\bcomplete\b|tick off"),
    ("create_task", r"\btask\b|to-do"),
    ("search_file", r"\bfile|document"),
    ("delete_event", r"cancel my|(delete|cancel|remove|get rid|wipe|unschedule).*(event|meeting|calendar|schedule)"),
    ("search_events", r"(find|search|look up|show me|anything about|what meetings|any events).*"
                      r"(event|meeting|calendar|schedule|appointment|about|related|mentioning)|mentioning"),
    ("create_event", r"schedule|calendar|meeting|invite|book|set up|block out|happening"),
]
DEFAULT_TOOL = "create_event"

CUE_PREFIXES = re.compile(
    r"^(hey, |please |can you |quick one: |ok so )?"
    r"(remind me to |add |create a task: |new task |put |i need to |mark |i finished |"
    r"complete the |check off |delete my reminder to |remove the reminder about |"
    r"schedule |book a meeting called |set up |delete |cancel |remove |find |look for |"
    r"text |message |send |tell |do |get )?",
    re.IGNORECASE,
)


def select_tool(text):
    low = text.lower()
    for tool, pattern in RULES:
        if re.search(pattern, low):
            return tool
    return DEFAULT_TOOL


def extract_date(text):
    low = text.lower()
    if "tomorrow" in low:
        return "tomorrow"
    if re.search(r"\btoday\b", low):
        return "today"
    m = re.search(r"\d{4}-\d{2}-\d{2}", low)
    if m:
        return m.group(0)
    m = re.search(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})", low)
    if m:
        return f"2027-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"(?:next |this |on )?(%s)" % "|".join(WEEKDAYS), low)
    if m:
        return m.group(1)
    return None


def extract_time(text):
    low = text.lower()
    if "noon" in low:
        return "12:00"
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", low)
    if not m:
        return None
    hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    hour = hour % 12 + (12 if ampm == "pm" else 0)
    return f"{hour:02d}:{minute:02d}"


def strip_dates_times(text):
    t = re.sub(r"\b\d{1,2}(:\d{2})?\s*(am|pm)\b", "", text, flags=re.IGNORECASE)
    t = re.sub(r"\b(next |this |on |at |by |due |around |for |from )?(tomorrow|today|noon)\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(next |this |on )?(%s)\b" % "|".join(WEEKDAYS), "", t, flags=re.IGNORECASE)
    t = re.sub(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}\b", "", t, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", t).strip(" ,.:!?\"'")


def extract_title(text):
    t = strip_dates_times(text)
    t = CUE_PREFIXES.sub("", t).strip(" ,.:!?\"'")
    return t or text


def extract_person(text):
    words = text.split()
    for w in words[1:]:
        clean = w.strip(",.:!?\"'")
        if clean[:1].isupper() and clean.lower() not in ("i", "the", "my"):
            return clean
    return None


def predict(text):
    tool = select_tool(text)
    date, time = extract_date(text), extract_time(text)
    args = {}
    if tool in ("create_event", "delete_event", "create_reminder", "delete_reminder",
                "create_task", "complete_task"):
        args["title"] = extract_title(text)
    if tool in ("create_event", "create_reminder"):
        args["date"] = date or "today"
        if time:
            args["time"] = time
    elif tool in ("delete_event", "create_task") and date:
        args["date" if tool == "delete_event" else "due_date"] = date
    elif tool == "search_events":
        args["query"] = extract_title(text).split()[-1] if extract_title(text) else text
        if date:
            args["date"] = date
    elif tool == "send_message":
        person = extract_person(text) or "unknown"
        q = re.search(r'"([^"]+)"', text) or re.search(r"(?:saying|that|:)\s*(.+)$", text)
        args = {"recipient": person, "message": q.group(1).strip() if q else text}
    elif tool == "get_contact":
        args["name"] = extract_person(text) or "unknown"
    elif tool == "search_file":
        args["query"] = extract_title(text)
    return {"tool": tool, "arguments": args}


if __name__ == "__main__":
    print(predict("Remind me to submit my assignment tomorrow at 9 AM."))
