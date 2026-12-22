import json

SYSTEM = """You are a temporal memory evidence selector.

Select all relevant memories that are valid at the requested time.

Use only the supplied candidate memories.

Do not select a memory solely because it is the most recent.

Return an empty list if no valid evidence exists.

Return only a valid JSON object in the following format:

{"selected_memory_ids": ["M1", "M2"]}"""


def messages(v):
    """Serialize the inference view only."""
    return [
        dict(role="system", content=SYSTEM),
        dict(role="user", content=json.dumps(v, ensure_ascii=False)),
    ]
