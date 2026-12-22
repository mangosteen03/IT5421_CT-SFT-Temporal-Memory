"""Phase 1.1 verification on frozen records."""

import json, hashlib, random, time
from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
from .validation import D, R, visible, rows, external, union, save, write
from .preprocessing import mapping, month
from .inspection import raw, tables
from .baselines import predict, bm25_scores, config, tokens, dates
from .metrics import KEY, aggregate, score
from .pilot import record, P
from .prompts import messages

pilot_path = D / "pilot_validation.jsonl"
manifest = R / "pilot_sample_manifest.json"
original = ("random", "recency", "bm25", "bm25_recency", "rule_based")


def digest(p):
    with Path(p).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_pilot():
    data = list(rows(pilot_path))
    ids = [x["sample_id"] for x in data]
    if (
        len(set(ids)) != 500
        or ids != json.loads(manifest.read_text())["ids"]
        or any(
            x["split"] != "validation" or x["source"] != "tempreason_l2" for x in data
        )
    ):
        raise ValueError("Pilot identity drift")
    for p in [pilot_path, manifest]:
        if digest(p) != config["hashes"][p.name]:
            raise ValueError(f"Frozen input changed: {p}")
    return data


def provenance():
    result = []
    for name, d in json.loads(Path("data/dataset_info.json").read_text()).items():
        for f in d["files"].values():
            if digest(f["path"]) != f["sha256"]:
                raise ValueError(f["path"])
            result.append(
                dict(
                    dataset=name,
                    **{
                        k: d[k]
                        for k in ["revision", "version", "license", "official_splits"]
                    },
                    **f,
                )
            )
    return pd.DataFrame(result)


def check(x, keys, gold):
    v = visible(x)
    vm = x["source"] == "validmem"
    order = sorted(keys)
    random.Random("42:" + x["sample_id"]).shuffle(order)
    expected = {k: f"M{i+1}" for i, k in enumerate(order)}
    assert (
        expected == x["forward"] and {b: a for a, b in expected.items()} == x["reverse"]
    )
    assert [m["id"] for m in v["memories"]] == list(expected.values())
    assert {expected[i] for i in gold} == set(x["gold_evidence_ids"])
    assert set(v) == (
        {"query", "memories", "current_day"} if vm else {"query", "memories"}
    )
    assert all(
        set(m)
        == ({"id", "text", "created_day", "expires_day"} if vm else {"id", "text"})
        for m in v["memories"]
    )
    body = json.dumps(messages(v))
    assert not any(i in body for i in ([x["sample_id"]] + (order if vm else [])))
    assert (
        visible(
            dict(
                x,
                gold_answer="canary",
                gold_evidence_ids=[],
                relation="canary",
                boundary=None,
            )
        )
        == v
    )


def verify():
    """Replay conversion, including exclusions, without modifying labels."""
    group_sets = []
    counts = {}
    population = []
    difficulty = {}
    failures = Counter()
    for split in ["train", "validation", "test"]:
        stream = iter(rows(D / f"tempreason_{split}.jsonl"))
        groups = set()
        states = Counter()
        candidates = Counter()
        golds = Counter()
        stats = Counter()
        for r in raw(split):
            state, reason, facts, ids, boundary = mapping(r)
            states[state] += 1
            if state != "success":
                if split != "test":
                    failures[reason] += 1
                continue
            x = next(stream)
            groups.add(x["group_id"])
            assert (
                x["sample_id"] == r["id"]
                and x["split"] == split
                and x["query"] == r["question"]
                and x["gold_answer"] == r["text_answers"]["text"]
            )
            lines = [l.strip() for l in r["fact_context"].splitlines()]
            check(x, map(str, range(len(lines))), ids)
            assert all(
                m["text"] == lines[int(x["reverse"][m["id"]])] for m in x["memories"]
            )
            if split == "test":
                continue
            population.append(x["sample_id"])
            n = len(lines)
            g = len(ids)
            candidates[n] += 1
            golds[g] += 1
            spans = sorted((month(f["start"]), month(f["end"])) for f in facts)
            pred, why = predict("temporal_only", visible(x))
            stats.update(
                dict(
                    samples=1,
                    candidates=n,
                    same_entity=n,
                    same_relation=n,
                    other_entity=0,
                    other_relation=0,
                    active_irrelevant=0,
                    hard_negatives=n - g,
                    single=int(g == 1),
                    multi=int(g > 1),
                    boundary=int(boundary),
                    overlapping=int(
                        any(a[1] >= b[0] for a, b in zip(spans, spans[1:]))
                    ),
                    solved=int(set(pred) == set(x["gold_evidence_ids"])),
                    fallback=int(bool(why)),
                )
            )
        assert next(stream, None) is None and all(not groups & s for s in group_sets)
        group_sets.append(groups)
        counts[split] = states
        assert (
            states
            == json.loads((R / "mapping_statistics.json").read_text())[split]["status"]
        )
        if split != "test":
            difficulty[split] = dict(
                stats,
                candidate_counts=candidates,
                gold_counts=golds,
                granularity="month",
                temporal_em=stats["solved"] / stats["samples"],
            )
    cases, mem = tables()
    index = {m["mem_id"]: m for m in mem}
    assert len(index) == len(mem)
    for c, x in zip(cases, rows(D / "validmem_external_test.jsonl"), strict=True):
        check(x, union(c), c["ground_truth"])
        assert external(c, index) == x
    sample = random.Random(42).sample(population, 100)
    review = []
    for s in ["train", "validation"]:
        selected = {
            x["sample_id"]: x
            for x in rows(D / f"tempreason_{s}.jsonl")
            if x["sample_id"] in sample
        }
        for r in raw(s):
            if r["id"] not in selected:
                continue
            x = selected[r["id"]]
            state, reason, facts, ids, _ = mapping(r)
            review.append(
                dict(
                    sample_id=r["id"],
                    split=s,
                    original_question=r["question"],
                    original_answers=json.dumps(x["gold_answer"]),
                    original_facts=r["fact_context"],
                    candidates=json.dumps(x["memories"]),
                    parsed_facts=json.dumps(facts),
                    query_month=r["question"].rsplit(" in ", 1)[1].rstrip("?"),
                    mapped_gold=json.dumps(x["gold_evidence_ids"]),
                    mapping_explanation=reason,
                    review_status="pending_human_review",
                    reviewer_decision="",
                    reviewer_notes="",
                )
            )
    target = R / "evidence_mapping_random_audit.csv"
    if not target.exists():
        pd.DataFrame(review).to_csv(target, index=False)
    assert pd.read_csv(target).sample_id.tolist() == [r["sample_id"] for r in review]
    save("candidate_difficulty_analysis.json", difficulty)
    result = dict(
        status=counts,
        groups_disjoint=True,
        validated_external=len(cases),
        verified=[
            "full pool",
            "forward/reverse",
            "visible keys",
            "source IDs",
            "gold mutation",
            "gold subset",
        ],
        failures_train_validation=failures,
        random_audit=dict(
            population=len(population),
            seed=42,
            splits=Counter(r["split"] for r in review),
        ),
        processed={p.name: digest(p) for p in D.glob("*.jsonl")},
    )
    save("leakage_audit_v11.json", result)
    return result


def position(ids, index):
    """Position diagnostics receive neutral IDs alone."""
    return [ids[index]] if -len(ids) <= index < len(ids) else []


def evaluate(data, method):
    """Replay original selectors or execute an extension from the same views."""
    out = []
    for x in data:
        v = visible(x)
        ids = [m["id"] for m in v["memories"]]
        t = time.perf_counter()
        if method in ("first", "last", "third"):
            pred = position(ids, {"first": 0, "last": -1, "third": 2}[method])
            why = ""
        else:
            pred, why = predict(method, v)
        elapsed = (time.perf_counter() - t) * 1000
        out.append(record(x, v, method, json.dumps({KEY: pred}), elapsed, why))
    path = P / f"pilot_{method}.jsonl"
    if method in original and path.exists():
        for a, b in zip(rows(path), out, strict=True):
            assert all(a[k] == b[k] for k in b if k != "latency_ms"), a["sample_id"]
    elif method in original or method == "temporal_only":
        write(path, out)
    return out


def compare(results):
    table = []
    for name, recs in results.items():
        a = aggregate(recs, len(load_pilot()))
        table.append(
            dict(
                method=name,
                stage=(
                    "original replay"
                    if name in original
                    else (
                        "extended" if name == "temporal_only" else "position diagnostic"
                    )
                ),
                parser_coverage=(
                    1 - a["fallback"]
                    if name in ("temporal_only", "rule_based")
                    else None
                ),
                **a,
            )
        )
    df = pd.DataFrame(table).set_index("method")
    df.to_csv(R / "extended_pilot_metrics.csv")
    return df


def failures(data, results):
    logs = []
    for x, b, r, t in zip(
        data,
        results["bm25"],
        results["rule_based"],
        results["temporal_only"],
        strict=True,
    ):
        v = visible(x)
        scores = bm25_scores(v)
        ms = v["memories"]
        order = sorted(range(len(ms)), key=lambda i: -scores[i])
        gold = set(x["gold_evidence_ids"])
        miss = gold - set(b["predicted_ids"])
        for rank, i in enumerate(order, 1):
            m = ms[i]
            mid = m["id"]
            words = tokens(m["text"])
            shared = set(words) & set(tokens(v["query"]))
            reason = (
                "threshold"
                if scores[i] <= config["tau"]
                else "top_k" if rank > config["k"] else "retained"
            )
            assert (reason == "retained") == (mid in b["predicted_ids"])
            logs.append(
                dict(
                    sample_id=x["sample_id"],
                    relation=x["relation"],
                    candidate=mid,
                    score=scores[i],
                    rank=rank,
                    words=len(words),
                    shared_terms=len(shared),
                    query_words=len(tokens(v["query"])),
                    gold=mid in gold,
                    missed=mid in miss,
                    reason=reason,
                    gold_over_k=len(gold) > config["k"],
                    rule_error=not r["EM"],
                    parser=r["reason"],
                    temporal_error=not t["EM"],
                )
            )
    df = pd.DataFrame(logs)
    df.to_csv(R / "bm25_failure_analysis.csv", index=False)
    return df


def chart(values, stem, title, x, y, hist=False):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    if hist:
        ax.hist(values, bins=30, color="#126f79")
    else:
        values.plot.bar(
            ax=ax,
            rot=30,
            color=(
                ["#126f79", "#d78033", "#44599b"]
                if isinstance(values, pd.DataFrame)
                else "#126f79"
            ),
        )
    ax.set(title=title, xlabel=x, ylabel=y)
    if y == "Fraction":
        ax.set_ylim(0, 1.05)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(Path("outputs/figures") / (stem + ".png"), dpi=220)
    plt.show()
    plt.close(fig)


def context(data):
    """Compute lengths with the actual chat template and fixed batch order."""
    from transformers import AutoTokenizer

    for name, expected in config["tokenizer_hashes"].items():
        if digest(Path("models/qwen") / name) != expected:
            raise ValueError("Unexpected tokenizer snapshot")
    tok = AutoTokenizer.from_pretrained("models/qwen", padding_side="left")
    records = []
    for x in data:
        v = visible(x)
        msg = messages(v)
        prompt = tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        def length(s):
            return len(tok.encode(s, add_special_tokens=False))

        n = length(prompt)
        records.append(
            dict(
                sample_id=x["sample_id"],
                raw=length("\n".join(m["text"] for m in v["memories"])),
                prompt=n,
                template_overhead=n - sum(length(m["content"]) for m in msg),
                reserved=n + config["max_new_tokens"],
            )
        )
    df = pd.DataFrame(records)
    df["padding"] = (
        df.groupby(df.index // config["batch_size"]).prompt.transform("max") - df.prompt
    )
    df.to_csv(R / "context_lengths.csv", index=False)
    result = dict(
        stats=df.describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_dict(),
        coverage={
            str(k): dict(
                input=int((df.prompt <= k).sum()),
                with_generation=int((df.reserved <= k).sum()),
                fraction=float((df.reserved <= k).mean()),
            )
            for k in [2048, 3072, 4096]
        },
        window=json.loads(Path("models/qwen/config.json").read_text())[
            "max_position_embeddings"
        ],
        max_new_tokens=config["max_new_tokens"],
        tokenizer_revision=config["revision"],
        batch=config["batch_size"],
        padding=int(df.padding.sum()),
        completion=None,
    )
    save("context_length_analysis.json", result)
    return df, result
