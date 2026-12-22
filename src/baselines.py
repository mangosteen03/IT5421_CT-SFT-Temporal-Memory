import math
from .preprocessing import MONTH, month
from pathlib import Path
import random, json
import re
from collections import Counter
import yaml

config = yaml.safe_load(Path("configs/pilot.yaml").read_text())


def tokens(t):
    return re.findall(r"[\u3400-\u9fff]|[a-z0-9]+", t.lower())


def bm25_scores(v):
    """Positive-IDF BM25 over a single candidate set."""
    ms = v["memories"]
    docs = [Counter(tokens(m["text"])) for m in ms]
    n = len(ms)
    if not n:
        return []
    avg = sum(map(lambda d: sum(d.values()), docs)) / n or 1
    scores = [0.0] * n
    for term in tokens(v["query"]):
        df = sum(term in d for d in docs)
        idf = math.log1p((n - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            scores[i] += (
                idf
                * d[term]
                * 2.5
                / (d[term] + 1.5 * (0.25 + 0.75 * sum(d.values()) / avg))
            )
    return scores


def rank(v):
    scores = bm25_scores(v)
    ms = v["memories"]
    n = len(ms)
    return [
        ms[i]
        for i in sorted(range(n), key=lambda i: -scores[i])
        if scores[i] > config["tau"]
    ][: config["k"]]


def dates(t):
    return [month(a) for a in re.findall(MONTH, t)]


def start(m):
    if m.get("created_day") is not None:
        return m["created_day"]
    return (dates(m["text"]) or [-1])[0]


def newest(ms):
    return [max(ms, key=start)["id"]] if ms else []


def temporal(v, ms):
    """Keep matching intervals and apply only explicit exclusive updates."""
    q = v["query"]
    times = dates(q)
    days = re.findall(r"\bday (\d+)", q, re.I)
    if days:
        times = list(map(int, days))
    elif (
        not times
        and "current_day" in v
        and not re.search(r"\b(before|after|ago|yesterday|last)\b", q, re.I)
    ):
        times = [v["current_day"]]
    if not times or len(times) > 2 or times[0] > times[-1]:
        return newest(ms), "unsupported_query"
    lo, hi = times[0], times[-1]
    keep = []
    unknown = []
    updates = {}
    attrs = {}
    for m in ms:
        text = m["text"]
        span = dates(text)
        if "created_day" in m:
            a, b = m["created_day"], m["expires_day"]
        elif len(span) == 2:
            a, b = span
        elif len(span) == 1 and re.search("since|present|ongoing", text, re.I):
            a, b = span[0], None
        else:
            unknown.append(m)
            continue
        if a is None or (b is not None and b < a):
            unknown.append(m)
            continue
        if a > hi or (b is not None and b < lo):
            continue
        match = re.match(
            r"(.+?)'s (primary address|primary email|legal name) (is now|changed to|is) ",
            text.lower(),
        )
        if match:
            key = match.groups()[:2]
            attrs[m["id"]] = key
            if match[3] != "is" and a <= lo:
                updates[key] = max(a, updates.get(key, -1))
        elif re.search(r"\b(changed to|replaced|updated to)\b", text, re.I):
            unknown.append(m)
            continue
        keep.append(m)
    return [
        m["id"] for m in keep if start(m) >= updates.get(attrs.get(m["id"]), -1)
    ] + newest(unknown), ("unknown_fact" if unknown else "")


def predict(method, v):
    """All selectors consume only the public view."""
    ms = v["memories"]
    if not ms:
        return [], ""
    if method == "random":
        return [random.Random("42" + json.dumps(v)).choice(ms)["id"]], ""
    if method == "recency":
        return newest(ms), ""
    if method == "temporal_only":
        return temporal(v, ms)
    subset = rank(v)
    if method == "bm25":
        return [m["id"] for m in subset], ""
    if method == "bm25_recency":
        return newest([m for m in ms if m in subset]), ""
    if method == "rule_based":
        return temporal(v, subset)
    raise ValueError(method)
