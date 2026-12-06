"""Tool schemas, output validator, and prompt construction for the tool-selection task."""
import json
import re

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

# Fixed simulated API: 10 tools with JSON-schema style argument definitions.
TOOLS = [
    {
        "name": "create_event",
        "description": "Create a calendar event.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "date": {"type": "string", "format": "date"},
                "time": {"type": "string", "format": "time"},
                "location": {"type": "string"},
                "attendees": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["title", "date"],
        },
    },
    {
        "name": "delete_event",
        "description": "Delete a calendar event by title, optionally restricted to a date.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "date": {"type": "string", "format": "date"},
            },
            "required": ["title"],
        },
    },
    {
        "name": "search_events",
        "description": "Search calendar events by keyword.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "date": {"type": "string", "format": "date"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "create_reminder",
        "description": "Create a reminder at a date and optional time.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "date": {"type": "string", "format": "date"},
                "time": {"type": "string", "format": "time"},
            },
            "required": ["title", "date"],
        },
    },
    {
        "name": "delete_reminder",
        "description": "Delete a reminder by title.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    },
    {
        "name": "send_message",
        "description": "Send a text message to a contact.",
        "parameters": {
            "type": "object",
            "properties": {
                "recipient": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["recipient", "message"],
        },
    },
    {
        "name": "get_contact",
        "description": "Look up a contact by name.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
    },
    {
        "name": "create_task",
        "description": "Create a to-do task.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "due_date": {"type": "string", "format": "date"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"]},
            },
            "required": ["title"],
        },
    },
    {
        "name": "complete_task",
        "description": "Mark a to-do task as completed by title.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    },
    {
        "name": "search_file",
        "description": "Search local files by name or content.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "file_type": {"type": "string", "enum": ["pdf", "docx", "xlsx", "txt", "image"]},
            },
            "required": ["query"],
        },
    },
]

TOOLS_BY_NAME = {t["name"]: t for t in TOOLS}

_DATE_RE = re.compile(
    r"^(today|tomorrow|(next |this )?(%s))$|^\d{4}-\d{2}-\d{2}$" % "|".join(WEEKDAYS)
)
_TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def validate_call(obj):
    """Return a list of error strings; an empty list means the call is schema-valid."""
    if not isinstance(obj, dict):
        return ["not a JSON object"]
    errors = []
    name = obj.get("tool")
    if name not in TOOLS_BY_NAME:
        return [f"unknown tool: {name!r}"]
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    schema = TOOLS_BY_NAME[name]["parameters"]
    props = schema["properties"]
    for req in schema.get("required", []):
        if req not in args:
            errors.append(f"missing required argument: {req}")
    for key, value in args.items():
        if key not in props:
            errors.append(f"unknown argument: {key}")
            continue
        spec = props[key]
        if spec["type"] == "string":
            if not isinstance(value, str):
                errors.append(f"{key} must be a string")
                continue
            if "enum" in spec and value not in spec["enum"]:
                errors.append(f"{key} not in enum")
            if spec.get("format") == "date" and not _DATE_RE.match(value):
                errors.append(f"{key} is not a valid date: {value}")
            if spec.get("format") == "time" and not _TIME_RE.match(value):
                errors.append(f"{key} is not HH:MM 24h: {value}")
        elif spec["type"] == "array":
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                errors.append(f"{key} must be a list of strings")
    return errors


def compact_tools_text():
    """Compact tool listing used inside the prompt."""
    return "\n".join(json.dumps(t, separators=(",", ":")) for t in TOOLS)


SYSTEM_PROMPT = (
    "You are an API tool selector. Available tools (JSON schemas):\n"
    + compact_tools_text()
    + "\nRespond with only a JSON object of the form "
    '{"tool": <tool name>, "arguments": {...}}. '
    "Include only arguments the request specifies; omit optional arguments it does not mention."
)


def build_messages(request_text):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request_text},
    ]


def gold_output(tool, arguments):
    return json.dumps({"tool": tool, "arguments": arguments}, ensure_ascii=False)


def parse_output(text):
    """Extract the first JSON object from model output. Returns (obj or None)."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
        return obj
    except json.JSONDecodeError:
        return None
