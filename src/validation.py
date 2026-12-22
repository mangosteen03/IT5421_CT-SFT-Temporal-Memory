import json, hashlib, random
from pathlib import Path

R = Path("outputs/results")
D = Path("data/processed")


def save(name, obj):
    (R / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def rows(p):
    with open(p) as stream:
        for line in stream:
            yield json.loads(line)


def write(p, data):
    with open(p, "w") as out:
        for x in data:
            print(json.dumps(x, ensure_ascii=False), file=out)


def visible(x):
    """Build a fresh object at the inference boundary."""
    v = dict(
        query=x["query"],
        memories=[
            dict(
                id=m["id"],
                text=m["text"],
                **{
                    k: m["time_metadata"][k]
                    for k in ("created_day", "expires_day")
                    if k in m["time_metadata"]
                },
            )
            for m in x["memories"]
        ],
    )
    if x["reference_time"] is not None:
        v["current_day"] = x["reference_time"]
    return v


def normalize(sid, split, q, pool, gold, group, answer=None, day=None):
    """Shuffle stable identities before assigning neutral IDs."""
    vm = day is not None
    if (
        vm != (split == "external_test")
        or not set(gold) <= pool.keys()
        or (not vm and not gold)
    ):
        raise ValueError(sid)
    keys = sorted(pool)
    random.Random("42:" + sid).shuffle(keys)
    forward = {k: f"M{i+1}" for i, k in enumerate(keys)}
    reverse = {v: k for k, v in forward.items()}
    x = dict(
        sample_id=sid,
        source="validmem" if vm else "tempreason_l2",
        split=split,
        group_id=group,
        scenario_type="external" if vm else "closed_interval",
        time_format="day" if vm else "calendar",
        query=q,
        reference_time=day,
        memories=[
            dict(id=forward[k], text=pool[k][0], time_metadata=pool[k][1]) for k in keys
        ],
        gold_evidence_ids=[forward[k] for k in keys if k in gold],
        gold_answer=answer,
        augmentation_type="original",
        pair_id=None,
        forward=forward,
        reverse=reverse,
    )
    if len(reverse) != len(pool) or {reverse[i] for i in x["gold_evidence_ids"]} != set(
        gold
    ):
        raise ValueError(sid)
    if vm:
        body = json.dumps(visible(x))
        if any(k in body for k in keys + [sid]):
            raise ValueError(sid)
    return x


def union(c):
    return set().union(
        *(
            c[k]
            for k in (
                "ground_truth",
                "expired_decoys",
                "superseded_decoys",
                "irrelevant_decoys",
            )
        )
    )


def external(c, index):
    """Resolve only the case-level union."""
    pool = {
        k: (
            index[k]["description"],
            {f: index[k][f] for f in ("created_day", "expires_day")},
        )
        for k in union(c)
    }
    return normalize(
        c["id"],
        "external_test",
        c["query"],
        pool,
        c["ground_truth"],
        c["id"],
        day=c["current_day"],
    )
