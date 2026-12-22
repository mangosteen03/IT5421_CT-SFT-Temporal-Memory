from .inspection import raw, splits, tables, plot
from .validation import R, D, save, write, external, normalize
from tqdm.auto import tqdm
from collections import Counter
import re, json, random, pandas as pd

MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

# Question stem with a single entity slot, corresponding fact with an answer slot.
templates = [
    ("Who was the owner of @", "@ is owned by #"),
    ("Who was the chair of @", "# is the chair of @"),
    ("Which team did @ play for", "@ plays for #"),
    ("Which employer did @ work for", "@ works for #"),
    ("Which position did @ hold", "@ holds the position of #"),
    ("Who was the head of the team @", "# is the head of @"),
    ("Who was the head coach of the team @", "# is the head coach of @"),
    ("Who was the head of state of @", "# is the head of the state of @"),
    ("Who was the head of @", "# is the head of the government of @"),
    ("Where was @ educated", "@ attended #"),
    ("Which political party did @ belong to", "@ is a member of the #"),
]
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec), \d{4}"


def month(t):
    m, y = t.split(", ")
    return int(y) * 12 + MONTH_NAMES.index(m) + 1


def mapping(r):
    """Require exact agreement of all active slots with the QA answer set."""
    facts = []
    ids = []
    boundary = False

    def result(s, msg):
        return s, msg, facts, ids, boundary

    match = re.fullmatch(f"(.+) in ({MONTH})[?]", r["question"])
    if not match:
        return result("unsupported", "query time")
    q, t = match.groups()
    time = month(t)
    for stem, pattern in templates:
        entity = re.fullmatch(stem.replace("@", "(.+)"), q)
        if entity:
            break
    else:
        return result("unsupported", "relation")
    expr = pattern.replace("#", "(.+)").replace("@", re.escape(entity[1]))
    for i, line in enumerate(r["fact_context"].splitlines()):
        m = re.fullmatch(expr + rf" from ({MONTH}) to ({MONTH})\.", line.strip())
        if not m:
            return result("parse_error", f"fact {i} template mismatch")
        value, a, b = m.groups()
        start, end = month(a), month(b)
        if start > end:
            return result("parse_error", "reversed interval")
        facts.append(dict(entity=entity[1], relation=stem, value=value, start=a, end=b))
        if start <= time <= end:
            ids.append(str(i))
        boundary |= time in (start, end)
    active = [facts[int(i)]["value"] for i in ids]
    gold = set(r["text_answers"]["text"])
    if not gold:
        return result("unsupported", "no QA label")
    if not gold <= set(active):
        return result("no_matching_evidence", "missing active answer")
    if len(active) != len(gold):
        return result("ambiguous", "extra or repeated active values")
    return result("success", "exact active set")


def prepare():
    """Normalize all official splits and freeze the validation pilot."""
    stats = {}
    audit = []
    seen = set()
    counts = {}
    for s in splits:
        data = []
        status = Counter()
        types = {}
        for r in tqdm(raw(s)):
            sid = r["id"]
            rel = sid.split("_")[2]
            if sid in seen:
                raise ValueError(sid)
            seen.add(sid)
            state, msg, facts, ids, boundary = mapping(r)
            status[state] += 1
            types.setdefault(rel, Counter())[state] += 1
            answers = r["text_answers"]["text"]
            group = sid.rsplit("_", 1)[0]
            labels = None
            if state == "success":
                pool = {
                    str(i): (line.strip(), {})
                    for i, line in enumerate(r["fact_context"].splitlines())
                }
                x = normalize(sid, s, r["question"], pool, ids, group, answers)
                labels = x["gold_evidence_ids"]
                x.update(boundary=boundary, relation=rel)
                data.append(x)
            if s != "test":
                audit.append(
                    dict(
                        sample_id=sid,
                        split=s,
                        original_question=r["question"],
                        raw_context=r["fact_context"],
                        original_answer=answers,
                        parsed_facts=facts,
                        predicted_evidence_mapping=ids,
                        neutral_gold=labels,
                        mapping_status=state,
                        mapping_explanation=msg,
                        boundary=boundary,
                        multi=len(answers) > 1,
                        review_status="pending_human_review",
                        reviewer_decision="",
                        reviewer_notes="",
                    )
                )
        n = sum(status.values())
        stats[s] = dict(
            total=n,
            excluded=n - len(data),
            coverage=len(data) / n,
            status=status,
            types={
                k: dict(counts=v, coverage=v["success"] / sum(v.values()))
                for k, v in types.items()
            },
        )
        counts[s] = len(data)
        write(D / f"tempreason_{s}.jsonl", data)
        if s == "validation":
            pilot = random.Random(42).sample(data, min(500, len(data)))
            manifest = dict(
                seed=42, coverage=len(pilot) / n, ids=[x["sample_id"] for x in pilot]
            )
            p = R / "pilot_sample_manifest.json"
            if p.exists() and json.loads(p.read_text()) != manifest:
                raise ValueError("manifest drift")
            save(p.name, manifest)
            write(D / "pilot_validation.jsonl", pilot)
            plot(
                pd.Series([len(x["gold_evidence_ids"]) for x in data]).value_counts(),
                "Validation evidence count",
            )
    save("mapping_statistics.json", stats)
    df = pd.DataFrame(audit).sample(frac=1, random_state=42)
    df["rank"] = df.groupby(["split", "mapping_status", "multi", "boundary"]).cumcount()
    target = R / "evidence_mapping_audit.csv"
    if not target.exists():
        df.sort_values("rank").head(100).to_csv(target, index=False)
    cases, mem = tables()
    index = {m["mem_id"]: m for m in mem}
    if len(index) != len(mem) or len(set(c["id"] for c in cases)) != len(cases):
        raise ValueError("duplicate external IDs")
    external_data = [external(c, index) for c in cases]
    write(D / "validmem_external_test.jsonl", external_data)
    counts["external_test"] = len(external_data)
    save(
        "leakage_audit.json",
        dict(
            unique_source_ids=len(seen),
            validated_bijections=sum(counts.values()),
            external_only=True,
            official_overlap=json.loads((R / "dataset_statistics.json").read_text())[
                "overlap"
            ],
        ),
    )
    save("preprocessing_summary.json", counts)
    print(counts, stats["validation"])
