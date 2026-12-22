"""Build, verify and freeze matched Phase 2 datasets. No training."""

import csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from tqdm.auto import tqdm
from .augmentation import A, CFG, build, inputs, require, rng, sha, materialize, stamp
from .validation import D, R, visible, rows
from .prompts import messages
from .preprocessing import MONTH, month

TOKEN = rf"(?:{MONTH}|Day [0-9]+)"
METHODS = ("standard", "paraphrase", "ct")


def parsed_time(s):
    return int(s[4:]) if s.startswith("Day ") else month(s)


def check(x):
    """Check displayed timing independently, then resolve the latest exclusive event."""
    m = x["audit"]
    v = visible(x)
    mem = v["memories"]
    require(x == materialize(m, x["augmentation_type"]), "Schema or label drift")
    require(
        3 <= len(mem) <= 8 and len(set(z["text"] for z in mem)) == len(mem),
        "Candidate count or duplicates",
    )
    require(
        set(v) == {"query", "memories"} and all(set(z) == {"id", "text"} for z in mem),
        "Allowlist",
    )
    require(
        [z["id"] for z in mem] == [f"M{i+1}" for i in range(len(mem))], "Neutral IDs"
    )
    require(
        x["split"] in ("train", "validation") and x["source"] == "tempreason_l2",
        "Split",
    )
    body = json.dumps(messages(v))
    for k in [
        x["sample_id"],
        x["pair_id"],
        x["group_id"],
        "gold_evidence_ids",
        "parent_sample_id",
    ]:
        require(k not in body, "Prompt leakage")
    times = re.findall(TOKEN, v["query"])
    require(
        len(times) == 1 and times[0] == stamp(m["q"], m["format"], m["anchor"]),
        "Query time",
    )
    q = parsed_time(times[0])
    eligible = []
    irrelevant = 0
    hard = 0
    for z, f in zip(mem, m["facts"], strict=True):
        require(
            f["body"] in z["text"]
            and f["entity"] in f["body"]
            and f["parent"] not in body,
            "Fact lineage",
        )
        t = z["text"].replace(f["body"], "", 1)
        times = re.findall(TOKEN, t)
        update = t.startswith("Effective ") and "sole appointment" in t
        opened = " onward." in t
        require(len(times) == (1 if update or opened else 2), "Missing endpoint")
        lo, hi = parsed_time(times[0]), (
            parsed_time(times[-1]) if len(times) == 2 else None
        )
        require(hi is None or hi >= lo, "Reversed interval")
        live = lo <= q and (hi is None or q <= hi)
        if f["entity"] == m["key"][0] and f["relation"] == m["key"][1]:
            if live:
                eligible.append((lo, z["id"], update))
            else:
                hard += 1
        elif live:
            irrelevant += 1
    if any(e[2] for e in eligible):
        hard += len(eligible) - 1
        eligible = [max(eligible)]
    require(
        {e[1] for e in eligible} == set(x["gold_evidence_ids"]),
        "Public timeline disagrees",
    )
    require(irrelevant == 1, "Inactive semantic distractor")
    return hard


def identity(x):
    return [(f["parent"], f["line"]) for f in x["audit"]["facts"]]


def check_block(b):
    a = b["common"]
    c = b["ct"]
    for x in b.values():
        check(x)
        require(
            x["pair_id"] == a["pair_id"]
            and x["parent_sample_id"] == a["parent_sample_id"],
            "Parent mismatch",
        )
    require(
        identity(a) == identity(c) and a["gold_evidence_ids"] != c["gold_evidence_ids"],
        "Pair identity or label",
    )
    if c["augmentation_type"] == "TQP":
        require(
            a["memories"] == c["memories"] and a["query"] != c["query"], "TQP mutation"
        )
    else:
        require(
            c["augmentation_type"] == "CCP"
            and a["query"] == c["query"]
            and a["memories"] != c["memories"],
            "CCP mutation",
        )
    if "standard" in b:
        p = b["paraphrase"]
        s = b["standard"]
        require(
            p["memories"] == a["memories"]
            and p["gold_evidence_ids"] == a["gold_evidence_ids"]
            and p["query"] != a["query"],
            "Paraphrase drift",
        )

        def gold(x):
            return {identity(x)[int(i[1:]) - 1] for i in x["gold_evidence_ids"]}

        require(gold(s) == gold(a) and s["query"] == a["query"], "Standard drift")


def verify_blocks(blocks, quota):
    for b in blocks:
        check_block(b)
    n = sum(quota.values())
    for k in blocks[0]:
        items = [b[k] for b in blocks]
        require(Counter(x["scenario_type"] for x in items) == quota, "Scenario quotas")
        require(
            Counter(x["time_format"] for x in items)
            == {"calendar": n // 2, "day": n // 2},
            "Clock quotas",
        )
        require(len({x["parent_sample_id"] for x in items}) == n, "Duplicate parent")
    require(
        Counter(b["ct"]["augmentation_type"] for b in blocks)
        == {"TQP": n // 2, "CCP": n // 2},
        "Pair quotas",
    )
    for k in blocks[0].keys() - {"common"}:
        keys = set()
        for b in blocks:
            for x in (b["common"], b[k]):
                key = (x["query"], tuple(sorted(z["text"] for z in x["memories"])))
                require(key not in keys, "Duplicate input ignoring permutation")
                keys.add(key)


def make(smoke=False):
    train = inputs("train")
    validation = inputs("validation")
    manifest = R / "pilot_sample_manifest.json"
    require(sha(manifest) == CFG["pilot_manifest"], "Pilot drift")
    pilot = set(json.loads(manifest.read_text())["ids"])
    excluded = {x["group_id"] for x in validation if x["sample_id"] in pilot}
    tq = CFG["smoke" if smoke else "train"]
    vq = CFG["smoke" if smoke else "validation"]
    train_blocks = build(train, tq, "train")
    validation_blocks = build(validation, vq, "validation", excluded)
    verify_blocks(train_blocks, tq)
    verify_blocks(validation_blocks, vq)
    groups = lambda items: {x["group_id"] for x in items}
    require(groups(train).isdisjoint(groups(validation)), "Source group leakage")
    for seq, src, blocked in [
        (train_blocks, train, set()),
        (validation_blocks, validation, excluded),
    ]:
        mapping = {x["sample_id"]: x for x in src}
        for b in seq:
            for x in b.values():
                for f in x["audit"]["facts"]:
                    parent = mapping[f["parent"]]
                    require(
                        parent["group_id"] == f["group"] and f["group"] not in blocked,
                        "Donor leakage",
                    )
                    i = int(parent["forward"][f["line"]][1:]) - 1
                    require(
                        parent["memories"][i]["text"].rsplit(" from ", 1)[0]
                        == f["body"],
                        "Source fact mismatch",
                    )
    return train_blocks, validation_blocks, validation, excluded


def assemble(blocks, challenge):
    shared = [b["common"] for b in blocks]
    sets = {"common": shared}
    for k in METHODS:
        sets[k] = shared + [b[k] for b in blocks]
    sets["challenge_validation"] = [b[k] for b in challenge for k in ("common", "ct")]
    return sets


def audit_review():
    path = R / "evidence_mapping_random_audit.csv"
    with path.open() as stream:
        d = list(csv.DictReader(stream))
    return dict(
        unique_samples=len(set(x["sample_id"] for x in d)),
        facts=sum(len(json.loads(x["parsed_facts"])) for x in d),
        worksheet=Counter(x["review_status"] for x in d),
        team_report="100/100 matched, 0 errors, 889 facts. Aggregate confirmation in docs/PHASE1_2_HANDOFF.md. No per-row decisions inferred.",
    )


def tokens(items):
    cfg = yaml_safe()
    for k, h in cfg["tokenizer_hashes"].items():
        require(sha(Path("models/qwen") / k) == h, "Tokenizer drift")
    tok = AutoTokenizer.from_pretrained("models/qwen", local_files_only=True)
    cache = {}
    for x in tqdm(items, desc="Chat lengths"):
        msg = messages(visible(x))
        completion = json.dumps(dict(selected_memory_ids=x["gold_evidence_ids"]))
        prompt = tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full = tok.apply_chat_template(
            msg + [dict(role="assistant", content=completion)],
            tokenize=False,
            enable_thinking=False,
        )
        require(full.startswith(prompt), "Assistant prefix mismatch")
        size = lambda text: len(tok.encode(text, add_special_tokens=False))
        n = size(prompt)
        cache[x["sample_id"]] = (
            n,
            size(full),
            size(json.dumps(visible(x)["memories"], ensure_ascii=False)),
        )
    return cache


def yaml_safe():
    import yaml

    return yaml.safe_load(Path("configs/pilot.yaml").read_text())


def features(x, cache):
    m = x["audit"]
    gold = x["gold_evidence_ids"]
    n = len(x["memories"])
    targets = [m["facts"][int(i[1:]) - 1] for i in gold] or [
        f for f in m["facts"] if f["entity"] == m["key"][0]
    ]
    edge = min(
        abs(m["q"] - v)
        for f in targets
        for v in [f["start"], f["end"]]
        if v is not None
    )
    prompt, total, context = cache[x["sample_id"]]
    return dict(
        sample_id=x["sample_id"],
        scenario=x["scenario_type"],
        format=x["time_format"],
        relation=m["key"][1],
        method=x["augmentation_type"],
        parent=x["parent_sample_id"],
        candidates=n,
        gold=len(gold),
        abstain=int(not gold),
        hard=n - 1 - len(gold),
        hard_fraction=(n - 1 - len(gold)) / (n - len(gold)),
        edge_months=edge,
        boundary=int(edge == 0),
        deep=int(edge > 12),
        position=(
            sum((int(i[1:]) - 0.5) / n for i in gold) / len(gold) if gold else None
        ),
        prompt=prompt,
        context=context,
        total=total,
        completion=total - prompt,
    )


def summarize(sets, cache):
    frames = []
    summary = []
    for name, items in sets.items():
        d = pd.DataFrame([features(x, cache) for x in items])
        d["dataset"] = name
        frames.append(d)
        summary.append(
            dict(
                dataset=name,
                samples=len(d),
                parents=d.parent.nunique(),
                calendar=int((d.format == "calendar").sum()),
                empty=int(d.abstain.sum()),
                multi=int((d.gold > 1).sum()),
                boundary=int(d.boundary.sum()),
                deep=int(d.deep.sum()),
                avg_candidates=d.candidates.mean(),
                avg_gold=d.gold.mean(),
                avg_hard=d.hard.mean(),
                hard_ratio=d.hard_fraction.mean(),
                mean_position=d.position.mean(),
                mean_edge_months=d.edge_months.mean(),
                context_mean=d.context.mean(),
                prompt_mean=d.prompt.mean(),
                target_tokens=int(d.completion.sum()),
                tokens=int(d.total.sum()),
                maximum=int(d.total.max()),
                over_2048=int((d.total > 2048).sum()),
            )
        )
    return pd.DataFrame(summary).set_index("dataset"), pd.concat(
        frames, ignore_index=True
    )


if __name__ == "__main__":
    a, b, vs, exclude = make(True)
    sets = assemble(a, b)
    cache = tokens([x for block in a + b for x in block.values()])
    print(summarize(sets, cache)[0].to_string())


def packed(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def freeze(p, content):
    """Refuse to replace a previously locked manifest or dataset."""
    b = content.encode()
    if p.exists():
        require(p.read_bytes() == b, f"Locked artifact drift: {p}")
    else:
        with p.open("xb") as stream:
            stream.write(b)


def human_audit(blocks, challenge):
    review = []
    for seq, n in [(blocks, 10), (challenge, 5)]:
        for scenario in CFG["train"]:
            for method in CFG["methods"]:
                options = [
                    b
                    for b in seq
                    if b["common"]["scenario_type"] == scenario
                    and b["ct"]["augmentation_type"] == method
                ]
                selected = rng("audit/" + scenario + method).sample(options, n)
                for b in selected:
                    a, c = b["common"], b["ct"]
                    review.append(
                        dict(
                            pair_id=a["pair_id"],
                            split=a["split"],
                            parent=a["parent_sample_id"],
                            scenario=scenario,
                            method=method,
                            clock=a["time_format"],
                            original=packed(visible(a)),
                            counterfactual=packed(visible(c)),
                            standard=(
                                packed(visible(b["standard"]))
                                if "standard" in b
                                else ""
                            ),
                            paraphrase=(
                                packed(visible(b["paraphrase"]))
                                if "paraphrase" in b
                                else ""
                            ),
                            original_gold=packed(a["gold_evidence_ids"]),
                            changed_gold=packed(c["gold_evidence_ids"]),
                            standard_gold=(
                                packed(b["standard"]["gold_evidence_ids"])
                                if "standard" in b
                                else ""
                            ),
                            review_status="pending_human_review",
                            reviewer_decision="",
                            reviewer_notes="",
                        )
                    )
    p = R / "phase2_human_review.csv"
    if p.exists():
        old = pd.read_csv(p, keep_default_na=False)
        require(
            old.pair_id.tolist() == [r["pair_id"] for r in review],
            "Audit version drift",
        )
    else:
        pd.DataFrame(review).to_csv(p, index=False)
    return len(review)


def full():
    """Materialize all matched variants and validation manifests after smoke QA."""
    t, v, vs, blocked = make()
    sets = assemble(t, v)
    cache = tokens([x for block in t + v for x in block.values()])
    summary, frame = summarize(sets, cache)
    for key in [
        "samples",
        "parents",
        "calendar",
        "empty",
        "multi",
        "avg_candidates",
        "avg_gold",
        "avg_hard",
    ]:
        require(summary.loc[list(METHODS), key].nunique() == 1, key)
    for key in METHODS:
        require(
            [packed(x) for x in sets[key][: len(t)]]
            == [packed(x) for x in sets["common"]],
            "Common drift",
        )
    for col in ["candidates", "gold", "scenario", "format", "parent", "relation"]:
        require(
            all(
                Counter(frame.loc[frame.dataset == name, col])
                == Counter(frame.loc[frame.dataset == "standard", col])
                for name in METHODS
            ),
            "Distribution " + col,
        )
    A.mkdir(exist_ok=True)
    files = {}
    for name, items in sets.items():
        p = A / (name + ".jsonl")
        freeze(p, "".join(packed(x) + "\n" for x in items))
        files[name] = dict(path=str(p), rows=len(items), sha256=sha(p))
    for name, items, p in [
        ("original", vs, D / "tempreason_validation.jsonl"),
        ("challenge", sets["challenge_validation"], A / "challenge_validation.jsonl"),
    ]:
        lock = dict(
            version=CFG["version"],
            split="validation",
            file=str(p),
            sha256=sha(p),
            checkpoint=CFG["checkpoint"],
            ids=[x["sample_id"] for x in items],
            pairs=[x["pair_id"] for x in items] if name == "challenge" else [],
        )
        target = R / f"phase2_{name}_validation_manifest.json"
        freeze(target, packed(lock))
        files[target.stem] = dict(path=str(target), rows=len(items), sha256=sha(target))
    review = human_audit(t, v)
    summary.to_csv(R / "phase2_comparison.csv")
    frame.to_csv(R / "phase2_features.csv", index=False)
    dist = {}
    for key in [
        "scenario",
        "format",
        "method",
        "candidates",
        "gold",
        "hard",
        "edge_months",
        "relation",
    ]:
        table = pd.crosstab(frame[key], frame.dataset)
        dist[key] = json.loads(table.to_json())
    pd.crosstab(frame.scenario, frame.dataset).to_csv(R / "phase2_scenarios.csv")
    stats = dict(
        distributions=dist,
        review_pairs=review,
        base_review=audit_review(),
        token_definition="Official non-thinking chat including assistant JSON and template suffix, no padding",
        counterfactual_transitions={},
    )
    for name, seq in [("train", t), ("validation", v)]:
        stats["counterfactual_transitions"][name] = Counter(
            f'{b["ct"]["augmentation_type"]} {len(b["common"]["gold_evidence_ids"])} to {len(b["ct"]["gold_evidence_ids"])}'
            for b in seq
        )
    (R / "phase2_statistics.json").write_text(json.dumps(stats, indent=2))
    counts = {
        name: len(
            {f["group"] for b in seq for x in b.values() for f in x["audit"]["facts"]}
        )
        for name, seq in [("train", t), ("challenge", v)]
    }
    leakage = dict(
        groups=counts,
        excluded_pilot_groups=len(blocked),
        train_validation_parent_intersection=0,
        train_validation_group_intersection=0,
        challenge_pilot_group_intersection=0,
        failed_checks=0,
        checked_records=sum(len(b) for b in t + v),
        changed_pairs=len(t) + len(v),
        scope="Reconstructed public times, structured semantic keys, source ID/line, group disjointness including donors, visible keys, neutral IDs, exact duplicate input ignoring order within variant. No semantic paraphrase or unseen-test audit.",
    )
    (R / "phase2_leakage.json").write_text(json.dumps(leakage, indent=2))
    import transformers

    freeze(
        R / "phase2_provenance.json",
        json.dumps(
            dict(
                config=CFG,
                config_hash=sha("configs/phase2.yaml"),
                inputs=CFG["source_sha256"],
                files=files,
                python=sys.version,
                transformers=transformers.__version__,
                code={
                    f: sha(f"src/{f}.py")
                    for f in [
                        "augmentation",
                        "phase2",
                        "validation",
                        "preprocessing",
                        "prompts",
                    ]
                },
            ),
            indent=2,
        ),
    )
    print(summary.to_string(), flush=True)
