"""Deterministic hypothetical timelines backed by L2 source facts."""

import json, random, hashlib
from datetime import date
from pathlib import Path
from collections import defaultdict
from copy import deepcopy
import yaml
from .validation import D, R, rows, visible
from .preprocessing import mapping, month, MONTH_NAMES

CFG = yaml.safe_load(Path("configs/phase2.yaml").read_text())
A = Path("data/augmented")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rng(key):
    return random.Random(f'{CFG["seed"]}/{key}')


def inputs(split):
    """Only official L2 train or validation can enter construction."""
    require(split in ("train", "validation"), "Forbidden source")
    p = D / f"tempreason_{split}.jsonl"
    require(sha(p) == CFG["source_sha256"][split], "Source hash")
    data = list(rows(p))
    require(
        all(x["split"] == split and x["source"] == "tempreason_l2" for x in data),
        "Source provenance",
    )
    return data


def pool(data, exclude):
    """Recover distinct answer slots and source identities without copying QA labels."""
    out = {}
    for x in data:
        if x["group_id"] in exclude:
            continue
        state, _, facts, _, _ = mapping(
            dict(
                question=x["query"],
                fact_context="\n".join(m["text"] for m in x["memories"]),
                text_answers={"text": x["gold_answer"]},
            )
        )
        require(state == "success", "Unmapped parent")
        unique = {}
        for f, m in zip(facts, x["memories"], strict=True):
            unique.setdefault(
                f["value"].casefold(),
                dict(
                    body=m["text"].rsplit(" from ", 1)[0],
                    line=x["reverse"][m["id"]],
                    entity=f["entity"],
                    relation=x["relation"],
                    parent=x["sample_id"],
                    group=x["group_id"],
                    original_start=month(f["start"]),
                    original_end=month(f["end"]),
                ),
            )
        if len(unique) >= 3:
            out[x["sample_id"]] = dict(
                facts=list(unique.values()), stem=x["query"].rsplit(" in ", 1)[0]
            )
    return out


def validate_timeline(facts):
    for f in facts:
        require(
            f["kind"] in ("open", "closed", "expiration", "supersedure"),
            "Unknown interval",
        )
        require(isinstance(f["start"], int) and f["start"] >= 0, "Missing start")
        if f["kind"] in ("open", "supersedure"):
            require(f["end"] is None, "Unexpected end")
        else:
            require(isinstance(f["end"], int) and f["end"] >= f["start"], "Invalid end")
        if f["kind"] == "supersedure":
            require(f["relation"] in CFG["exclusive"], "Non-exclusive update")
    for key in {
        (f["entity"], f["relation"]) for f in facts if f["kind"] == "supersedure"
    }:
        chain = [f for f in facts if (f["entity"], f["relation"]) == key]
        require(
            all(f["kind"] == "supersedure" for f in chain)
            and len(set(f["start"] for f in chain)) == len(chain),
            "Conflicting updates",
        )


def solve(facts, key, q):
    """Intersect relevance and inclusive validity. Only explicit exclusive updates replace."""
    validate_timeline(facts)
    candidates = [
        i
        for i, f in enumerate(facts)
        if (f["entity"], f["relation"]) == tuple(key)
        and f["start"] <= q
        and (f["end"] is None or q <= f["end"])
    ]
    if candidates and facts[candidates[0]]["kind"] == "supersedure":
        return [max(candidates, key=lambda i: facts[i]["start"])]
    return candidates


def stamp(t, fmt, anchor):
    if fmt == "calendar":
        return f"{MONTH_NAMES[t%12]}, {t//12:04d}"

    def first(m):
        return date(m // 12, m % 12 + 1, 1)

    return "Day " + str((first(t) - first(anchor)).days)


def text(f, fmt, anchor):
    a = stamp(f["start"], fmt, anchor)
    body = f["body"]
    if f["kind"] == "supersedure":
        return f"Effective {a}, {body}. This is the sole appointment and replaces all previous appointments to this post."
    if f["kind"] == "open":
        return f"{body} from {a} onward."
    b = stamp(f["end"], fmt, anchor)
    if f["kind"] == "expiration":
        return f"{body} starting {a}. This record expires at the end of {b}."
    return f"{body} from {a} through {b}."


def materialize(meta, kind):
    """Generate a public input and derive all targets from the current timeline."""
    facts = meta["facts"]
    q = meta["q"]
    fmt = meta["format"]
    clock = stamp(q, fmt, meta["anchor"])
    when = ("in " if fmt == "calendar" else "on ") + clock
    stem = meta["stem"]
    query = f"In this scenario, {stem[0].lower()+stem[1:]} {when}?"
    if kind == "paraphrase":
        query = (
            f"{when[0].upper()+when[1:]}, {stem[0].lower()+stem[1:]} in this scenario?"
        )
    if meta["split"] == "validation":
        query = f"Using this timeline, {stem[0].lower()+stem[1:]} {when}?"
    ids = solve(facts, meta["key"], q)
    memories = [
        dict(id=f"M{i+1}", text=text(f, fmt, meta["anchor"]), time_metadata={})
        for i, f in enumerate(facts)
    ]
    return dict(
        sample_id=meta["pair"] + "_" + kind,
        source="tempreason_l2",
        split=meta["split"],
        group_id=meta["group"],
        scenario_type=meta["scenario"] if ids else "empty",
        time_format=fmt,
        query=query,
        reference_time=None,
        memories=memories,
        gold_evidence_ids=[memories[i]["id"] for i in ids],
        gold_answer=None,
        augmentation_type=kind,
        pair_id=meta["pair"],
        parent_sample_id=meta["parent"],
        audit=meta,
    )


def counterfactual(base, method):
    """TQP moves only the clock. CCP permutes slots or moves a window across the query."""
    m = deepcopy(base["audit"])
    facts = m["facts"]
    if method == "TQP":
        m["q"] = m["other"]
    elif method == "CCP":
        i, j = m["slots"]
        if m["toggle"]:
            f = facts[i]
            shift = m["q"] - m["other"]
            f["start"] += shift
            f["end"] += shift
        else:
            for k in ("start", "end", "kind"):
                facts[i][k], facts[j][k] = facts[j][k], facts[i][k]
    else:
        raise ValueError(method)
    result = materialize(m, method)
    require(
        result["gold_evidence_ids"] != base["gold_evidence_ids"],
        "Unchanged counterfactual",
    )
    return result


def schedule(quota):
    """Pair empty transitions in both directions, balancing treatment and clock."""
    plans = []
    offset = 0
    for category, n in quota.items():
        for i in range(n):
            k = offset + i
            scenario = category
            toggle = (
                category == "empty"
                or (category == "closed" and i < quota["empty"] // 2)
                or (
                    category == "expiration"
                    and i < quota["empty"] - quota["empty"] // 2
                )
            )
            if category == "empty":
                scenario = "closed" if i < quota["empty"] // 2 else "expiration"
            plans.append(
                (
                    category,
                    scenario,
                    toggle,
                    CFG["formats"][k % 2],
                    CFG["methods"][(k // 2) % 2],
                )
            )
        offset += n
    return sorted(plans, key=lambda p: p[0] != "supersedure")


def make_meta(source, donor, split, pair, plan):
    """Create month-resolution scenarios. Day offsets use a hypothetical first-of-month clock."""
    category, scenario, toggle, fmt, method = plan
    r = rng(pair)
    fs = deepcopy(source["facts"])
    r.shuffle(fs)
    multi = not toggle and scenario != "supersedure" and r.random() < 0.36
    minimum = 3 if multi else 2
    fs = fs[: r.randint(minimum, min(7, len(fs)))]
    a = fs[0]["original_start"]
    duration = r.randint(34, 95)
    # Place two separated decision windows on the same clock.
    gap = r.choice(
        [0, 0, 1, r.randint(2, 12), r.randint(13, duration // 2), duration // 2]
    )
    delta = duration + r.randint(3, 28)
    b = a + delta
    first = a + gap
    second = b + gap
    for i, f in enumerate(fs):
        start = a + i * delta
        if i >= 2 and r.random() < 0.5:
            start = a - (i - 1) * delta - 30
        f.update(start=start, end=start + duration, kind="closed")
        if i >= 2:
            f["end"] = start + r.randint(2, duration)
        if scenario == "supersedure":
            f.update(kind=scenario, end=None)
        if scenario == "expiration":
            f.update(kind=scenario)
    if scenario == "open":
        fs[1].update(kind="open", end=None)
    if multi:
        fs[2].update(start=a - r.randint(1, 8), end=b + duration + r.randint(1, 8))
    if toggle:
        # Empty queries sit just outside the first interval or deeper in a gap.
        second = a + duration + r.randint(1, delta - duration - 1)
        if r.random() < 0.5:
            second = a - r.randint(1, 24)
        if category == "empty":
            first, second = second, first
    elif r.random() < 0.5:
        first, second = second, first
    key = [fs[0]["entity"], fs[0]["relation"]]
    # One same-relation fact for another entity is valid at both decision times.
    foreign = deepcopy(r.choice(donor["facts"]))
    foreign.update(
        kind="closed",
        start=min(first, second) - r.randint(1, 32),
        end=max(first, second) + r.randint(1, 32),
    )
    if scenario == "expiration":
        foreign["kind"] = "expiration"
    if scenario in ("supersedure", "open"):
        foreign.update(kind=scenario, end=None)
    indexed = list(enumerate(fs + [foreign]))
    rng(pair + "/order").shuffle(indexed)
    slots = [
        next(i for i, (j, f) in enumerate(indexed) if j == target) for target in (0, 1)
    ]
    return dict(
        split=split,
        pair=pair,
        scenario=scenario,
        format=fmt,
        parent=fs[0]["parent"],
        group=fs[0]["group"],
        stem=source["stem"],
        key=key,
        facts=[f for _, f in indexed],
        slots=slots,
        toggle=toggle,
        q=first,
        other=second,
        anchor=a - 7 * delta - 100,
        method=method,
    )


def build(data, quota, split, exclude=()):
    """Draw distinct parents without replacement. Use a donor from the same split."""
    sources = pool(data, exclude)
    keys = sorted(sources)
    rng(split).shuffle(keys)
    by_relation = defaultdict(list)
    for k in keys:
        by_relation[sources[k]["facts"][0]["relation"]].append(k)
    exclusive = [
        k for k in keys if sources[k]["facts"][0]["relation"] in CFG["exclusive"]
    ]
    used = set()
    seen = set()
    result = []
    for plan in schedule(quota):
        pair = f"{split}_{len(result):05d}"
        choices = exclusive if plan[1] == "supersedure" else keys
        while choices:
            k = choices.pop()
            if k in used:
                continue
            src = sources[k]
            fact = src["facts"][0]
            options = by_relation[fact["relation"]]
            r = rng(pair + "/donor")
            for _ in range(100):
                donor = sources[r.choice(options)]
                if donor["facts"][0]["entity"].casefold() != fact["entity"].casefold():
                    break
            else:
                raise ValueError("No distinct donor")
            m = make_meta(src, donor, split, pair, plan)
            base = materialize(m, "common")
            child = counterfactual(base, plan[-1])
            require(base["scenario_type"] == plan[0], "Base quota mismatch")
            if any(x["query"] in seen for x in [base, child]):
                continue
            seen.update([base["query"], child["query"]])
            used.add(k)
            block = dict(common=base, ct=child)
            if split == "train":
                # Resample an alternate fact from the same donor while retaining all relevant facts.
                ctrl = deepcopy(m)
                order = list(range(len(m["facts"])))
                r.shuffle(order)
                if order == sorted(order):
                    order = order[1:] + order[:1]
                ctrl["facts"] = [deepcopy(m["facts"][i]) for i in order]
                ctrl["slots"] = [order.index(i) for i in m["slots"]]
                foreign = next(f for f in ctrl["facts"] if f["entity"] != m["key"][0])
                alternate = r.choice(
                    [f for f in donor["facts"] if f["line"] != foreign["line"]]
                )
                foreign.update(alternate)
                block.update(
                    standard=materialize(ctrl, "standard"),
                    paraphrase=materialize(m, "paraphrase"),
                )
            result.append(block)
            break
        else:
            raise ValueError("Parent supply exhausted")
    rng(split + "/blocks").shuffle(result)
    return result
