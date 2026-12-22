"""Offline Phase 2 checks using only the rendered question and candidate strings."""

import json, re
from collections import Counter
from datetime import datetime
from .validation import visible, rows, R, D
from .augmentation import A, sha, require
from .preprocessing import templates
from .phase2 import TOKEN, METHODS


def number(s):
    if s.startswith("Day "):
        return int(s[4:])
    parts = s.split(", ")
    return 12 * int(
        parts[1]
    ) + "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split().index(parts[0])


def read_view(v):
    """Parse the three question surfaces, then apply public relation and time tests."""
    m = re.fullmatch(
        rf"(?:In this scenario|Using this timeline), (.+) (?:in|on) ({TOKEN})\?",
        v["query"],
    )
    if m:
        stem, clock = m.groups()
    else:
        m = re.fullmatch(rf"(?:In|On) ({TOKEN}), (.+) in this scenario\?", v["query"])
        require(m, "Unknown question")
        clock, stem = m.groups()
    q = number(clock)
    for form, pattern in templates:
        hit = re.fullmatch(form[0].lower() + form[1:].replace("@", "(.+)"), stem)
        if hit:
            break
    else:
        raise ValueError("Unknown relation")
    left, right = pattern.split("#")
    matches = lambda body: body.startswith(left.replace("@", hit[1])) and body.endswith(
        right.replace("@", hit[1])
    )
    keep = []
    updates = []
    foreign = []
    for item in v["memories"]:
        text = item["text"]
        update = re.fullmatch(
            rf"Effective ({TOKEN}), (.+)\. This is the sole appointment and replaces all previous appointments to this post\.",
            text,
        )
        if update:
            start, body = update.groups()
            end = None
        else:
            regular = re.fullmatch(rf"(.+) from ({TOKEN}) through ({TOKEN})\.", text)
            expiry = re.fullmatch(
                rf"(.+) starting ({TOKEN})\. This record expires at the end of ({TOKEN})\.",
                text,
            )
            ongoing = re.fullmatch(rf"(.+) from ({TOKEN}) onward\.", text)
            require(regular or expiry or ongoing, "Unrecognized fact")
            if ongoing:
                body, start = ongoing.groups()
                end = None
            else:
                body, start, end = (regular or expiry).groups()
        require(end is None or number(end) >= number(start), "Invalid interval")
        if number(start) > q or (end and number(end) < q):
            continue
        if not matches(body):
            foreign.append(item["id"])
        elif update:
            updates.append((number(start), item["id"]))
        else:
            keep.append(item["id"])
    if updates:
        keep.append(max(updates)[1])
    return set(keep), foreign


def verify_files():
    provenance = json.loads((R / "phase2_provenance.json").read_text())
    for info in provenance["files"].values():
        require(sha(info["path"]) == info["sha256"], "File drift")
    require(sha("configs/phase2.yaml") == provenance["config_hash"], "Config drift")
    for module, h in provenance["code"].items():
        require(sha(f"src/{module}.py") == h, "Builder drift")
    groups = {}
    parents = {}
    counts = {}
    ratios = {}
    for name in [*METHODS, "challenge_validation"]:
        groups[name] = set()
        parents[name] = set()
        counts[name] = Counter()
        neg = hard = 0
        for x in rows(A / f"{name}.jsonl"):
            gold, foreign = read_view(visible(x))
            require(
                gold == set(x["gold_evidence_ids"]) and len(foreign) == 1,
                x["sample_id"],
            )
            counts[name]["rows"] += 1
            counts[name]["semantic_distractors"] += len(foreign)
            n = len(x["memories"]) - len(gold)
            neg += n
            hard += n - len(foreign)
            for f in x["audit"]["facts"]:
                groups[name].add(f["group"])
                parents[name].add(f["parent"])
        ratios[name] = dict(hard=hard, negatives=neg, ratio=hard / neg)
    for key in METHODS:
        require(
            not groups[key] & groups["challenge_validation"]
            and not parents[key] & parents["challenge_validation"],
            "Overlap",
        )
        require(parents[key] == parents["standard"], "Source drift")
    pilot = {x["group_id"] for x in rows(D / "pilot_validation.jsonl")}
    require(not pilot & groups["challenge_validation"], "Pilot overlap")
    results = dict(
        public_replay=counts,
        hard_negative_ratios=ratios,
        distinct_source_parents={k: len(v) for k, v in parents.items()},
        source_group_overlap=len(groups["standard"] & groups["challenge_validation"]),
        pilot_overlap=len(pilot & groups["challenge_validation"]),
    )
    (R / "phase2_public_replay.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    print(verify_files())
