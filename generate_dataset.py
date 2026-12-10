"""Template-based dataset generator for NL request -> tool-call pairs.

Train/val use the "seen" templates. The test split is half seen-template samples and
half samples from "holdout" templates that never appear in training, to measure
generalization rather than memorization. Optional/missing information is produced by
templates that omit optional slots (the gold call then omits those arguments).

Usage:
    python generate_dataset.py --out-dir data --n-train 8000 --n-val 1000 --n-test 1000
    python generate_dataset.py --out-dir data_round2 --oversample search_file,delete_event
"""
import argparse
import json
import os
import random

from tool_spec import validate_call, gold_output

DATES = [
    ("tomorrow", "tomorrow"), ("today", "today"), ("next Monday", "next monday"),
    ("this Friday", "friday"), ("on Wednesday", "wednesday"), ("March 3", "2027-03-03"),
    ("the 15th of June", "2027-06-15"), ("2027-09-10", "2027-09-10"), ("next Sunday", "next sunday"),
]
TIMES = [
    ("2 PM", "14:00"), ("9 AM", "09:00"), ("9:30 am", "09:30"), ("noon", "12:00"),
    ("7 pm", "19:00"), ("11:15 PM", "23:15"), ("6:45 am", "06:45"), ("half past 3 in the afternoon", "15:30"),
]
TITLES = [
    "team sync", "dentist appointment", "project review", "lunch with Priya", "budget meeting",
    "yoga class", "interview with Acme", "design critique", "submit my assignment", "pay rent",
    "call mom", "renew passport", "water the plants", "quarterly report", "gym session",
]
PEOPLE = ["Alice", "Bob", "Priya", "Marcus", "Chen", "Sofia", "Dev", "Hannah"]
MSGS = [
    "I'm running late", "see you at 6", "can you send the slides", "happy birthday!",
    "call me when you land", "the meeting moved to 3",
]
QUERIES = ["dentist", "budget", "standup", "interview", "lunch"]
FILES = ["budget", "lab report", "notes", "syllabus", "resume"]
FTYPES = ["pdf", "docx", "xlsx", "txt", "image"]
PRIOS = ["low", "medium", "high"]
LOCS = ["room 4B", "the main office", "Zoom", "the cafe on 5th", "Conference Room A"]
PREFIXES = ["", "", "", "hey, ", "please ", "can you ", "quick one: ", "ok so "]
SUFFIXES = ["", "", "", ".", " thanks", "!"]

# (argument, placeholder used in template, required, kind)
ARG_MAP = {
    "create_event": [("title", "title", True, None), ("date", "date", True, None),
                     ("time", "time", False, None), ("location", "loc", False, None),
                     ("attendees", "person", False, "list")],
    "delete_event": [("title", "title", True, None), ("date", "date", False, None)],
    "search_events": [("query", "query", True, None), ("date", "date", False, None)],
    "create_reminder": [("title", "title", True, None), ("date", "date", True, None),
                        ("time", "time", False, None)],
    "delete_reminder": [("title", "title", True, None)],
    "send_message": [("recipient", "person", True, None), ("message", "msg", True, None)],
    "get_contact": [("name", "person", True, None)],
    "create_task": [("title", "title", True, None), ("due_date", "date", False, None),
                    ("priority", "prio", False, None)],
    "complete_task": [("title", "title", True, None)],
    "search_file": [("query", "file", True, None), ("file_type", "ftype", False, None)],
}

# Seen templates: used for training and validation (and half of test).
SEEN = {
    "create_event": [
        "schedule {title} on {date} at {time}",
        "add {title} to my calendar for {date}",
        "put {title} on my calendar {date} at {time} at {loc}",
        "invite {person} to {title} on {date}",
        "book a meeting called {title} for {date} around {time}",
        "can you set up {title} for {date}",
    ],
    "delete_event": [
        "delete the {title} event",
        "cancel my {title} event",
        "remove {title} from my calendar on {date}",
        "get rid of the {title} meeting",
        "please delete {title} from the calendar",
    ],
    "search_events": [
        "find my events about {query}",
        "what meetings do I have related to {query}",
        "search my calendar for {query} on {date}",
        "look up {query} in my schedule",
        "any events mentioning {query}?",
    ],
    "create_reminder": [
        "remind me to {title} {date} at {time}",
        "remind me to {title} on {date}",
        "set a reminder for {date} at {time} to {title}",
        "ping me {date} about {title}",
        "don't let me forget to {title} {date}",
    ],
    "delete_reminder": [
        "delete my reminder to {title}",
        "remove the reminder about {title}",
        "cancel the reminder to {title}",
        "stop reminding me to {title}",
    ],
    "send_message": [
        'text {person} "{msg}"',
        "send {person} a message saying {msg}",
        "message {person}: {msg}",
        "tell {person} that {msg}",
    ],
    "get_contact": [
        "look up {person} in my contacts",
        "what's {person}'s phone number",
        "find the contact for {person}",
        "get {person}'s contact info",
    ],
    "create_task": [
        "add {title} to my to-do list",
        "create a task: {title}, due {date}",
        "add a {prio} priority task to {title}",
        "I need to {title} by {date}",
        "new task {title} due {date}, {prio} priority",
    ],
    "complete_task": [
        "mark {title} as done",
        "I finished {title}",
        "check off {title} from my tasks",
        "complete the {title} task",
    ],
    "search_file": [
        "find the file {file}",
        "search my documents for {file}",
        "find my {file} ({ftype})",
        "look for {ftype} files about {file}",
    ],
}

# Holdout templates: only used in the test split (unseen phrasings).
HOLDOUT = {
    "create_event": [
        "block out {date} {time} for {title}",
        "{title} is happening {date}, {time}, at {loc}, please add it",
    ],
    "delete_event": ["wipe {title} off my schedule for {date}", "unschedule {title}"],
    "search_events": ["is there anything about {query} on my calendar {date}", "show me {query} appointments"],
    "create_reminder": ["nudge me {date} at {time} to {title}", "reminder: {title}, {date}, {time}"],
    "delete_reminder": ["clear the {title} reminder", "forget the reminder about {title}"],
    "send_message": ["shoot {person} a quick note: {msg}", "let {person} know: {msg}"],
    "get_contact": ["pull up {person}'s details", "do I have {person} saved?"],
    "create_task": ["put {title} on my task list, due {date}", "task: {title} ({prio} priority)"],
    "complete_task": ["tick off {title}", "{title} is done, update my tasks"],
    "search_file": ["dig up anything on {file}", "any {ftype} files about {file}?"],
}


def _sample_values(rng):
    d_text, d_gold = rng.choice(DATES)
    t_text, t_gold = rng.choice(TIMES)
    text = {
        "title": rng.choice(TITLES), "person": rng.choice(PEOPLE),
        "date": d_text, "time": t_text, "query": rng.choice(QUERIES),
        "file": rng.choice(FILES), "msg": rng.choice(MSGS), "prio": rng.choice(PRIOS),
        "loc": rng.choice(LOCS), "ftype": rng.choice(FTYPES),
    }
    gold = dict(text, date=d_gold, time=t_gold)
    return text, gold


def render(tool, template, rng):
    """Render a template into (request_text, tool, gold_arguments)."""
    text_vals, gold_vals = _sample_values(rng)
    body = template.format(**text_vals)
    request = rng.choice(PREFIXES) + body + rng.choice(SUFFIXES)
    args = {}
    for arg, ph, required, kind in ARG_MAP[tool]:
        used = ("{" + ph + "}") in template
        if not used:
            if required:
                raise ValueError(f"{tool}: template lacks required slot {ph}: {template}")
            continue
        value = gold_vals[ph]
        args[arg] = [value] if kind == "list" else value
    return request, args


def self_check():
    """Every gold call produced by every template must pass the schema validator."""
    rng = random.Random(0)
    for tool in SEEN:
        for tpl in SEEN[tool] + HOLDOUT[tool]:
            for _ in range(3):
                _, args = render(tool, tpl, rng)
                errs = validate_call({"tool": tool, "arguments": args})
                if errs:
                    raise AssertionError(f"bad gold for {tool} / {tpl}: {errs}")


def make_split(rng, name, n, tool_weights, use_holdout, seen_texts):
    rows = []
    names = list(SEEN.keys())
    weights = [tool_weights.get(t, 1.0) for t in names]
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 50:
            raise RuntimeError(f"could not generate {n} unique {name} examples")
        if name == "test":
            tool = names[len(rows) % len(names)]  # uniform coverage of tools
        else:
            tool = rng.choices(names, weights=weights)[0]
        unseen = use_holdout and rng.random() < 0.5
        pool = HOLDOUT[tool] if unseen else SEEN[tool]
        tpl = rng.choice(pool)
        request, args = render(tool, tpl, rng)
        if request in seen_texts:
            continue
        seen_texts.add(request)
        rows.append({
            "id": f"{name}-{len(rows):05d}",
            "split": name,
            "text": request,
            "tool": tool,
            "arguments": args,
            "output": gold_output(tool, args),
            "unseen_template": unseen,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--n-train", type=int, default=8000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--oversample", default="", help="comma-separated tools sampled 2x in train")
    args = ap.parse_args()

    self_check()
    weights = {t: 2.0 for t in args.oversample.split(",") if t.strip()}
    seen_texts = set()
    os.makedirs(args.out_dir, exist_ok=True)
    # Val and test are generated first with their own RNGs, so they are identical across
    # rounds even when --oversample changes the training distribution.
    splits = {
        "val": make_split(random.Random(args.seed + 1), "val", args.n_val, {}, False, seen_texts),
        "test": make_split(random.Random(args.seed + 2), "test", args.n_test, {}, True, seen_texts),
        "train": make_split(random.Random(args.seed), "train", args.n_train, weights, False, seen_texts),
    }
    for name, rows in splits.items():
        with open(os.path.join(args.out_dir, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        unseen = sum(r["unseen_template"] for r in rows)
        print(f"{name}: {len(rows)} examples ({unseen} unseen-template)")


if __name__ == "__main__":
    main()
