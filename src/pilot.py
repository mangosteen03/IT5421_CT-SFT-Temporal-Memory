from .baselines import newest, rank, predict, config, temporal
from .validation import R, D, rows, write, save, visible
from pathlib import Path
import json
from .inspection import plot, tqdm
from .metrics import score, aggregate, KEY
from .prompts import messages
import platform, time, os, pandas as pd

P = Path("outputs/predictions")


def record(x, v, method, raw, latency, reason="", length=None):
    s = score(raw, x["gold_evidence_ids"], [m["id"] for m in v["memories"]])
    tags = []
    g = set(s["gold_ids"])
    if s["error"]:
        tags.append(s["error"])
    elif not s["EM"]:
        p = set(s["predicted_ids"])
        if not p:
            tags.append("false_abstention")
        if p - g:
            tags.append("temporal_mismatch")
        if len(p) > len(g):
            tags.append("over_selection")
        if len(p) < len(g):
            tags.append("under_selection")
        if set(newest(v["memories"])) & (p - g):
            tags.append("wrong_newest")
        if x["boundary"]:
            tags.append("boundary_case")
        if method == "rule_based" and g - {m["id"] for m in rank(v)}:
            tags.append("relevance_filter_miss")
    return dict(
        sample_id=x["sample_id"],
        method=method,
        latency_ms=latency,
        reason=reason,
        fallback=bool(reason),
        errors=tags,
        relation=x["relation"],
        facts=len(v["memories"]),
        tokens=length,
        **s,
    )


def run():
    """Evaluate each method on the immutable manifest."""
    data = list(rows(D / "pilot_validation.jsonl"))
    assert [x["sample_id"] for x in data] == json.loads(
        (R / "pilot_sample_manifest.json").read_text()
    )["ids"]
    meta = dict(
        platform=platform.platform(),
        config=config,
        cpu="Python float, batch 1, no warmup",
        timing="selector only; generation includes tokenization and decoding, batch time per item",
        zero_shot="not run",
    )
    results = {}
    for method in ["random", "recency", "bm25", "bm25_recency", "rule_based"]:
        out = []
        for x in data:
            v = visible(x)
            t = time.perf_counter()
            ids, reason = predict(method, v)
            elapsed = (time.perf_counter() - t) * 1000
            out.append(record(x, v, method, json.dumps({KEY: ids}), elapsed, reason))
        write(P / f"pilot_{method}.jsonl", out)
        results[method] = out
    report(results, meta, len(data))
    if os.getenv("QWEN") == "1":
        from .gpu import execute

        execute()


def report(results, meta, n):
    scores = pd.DataFrame({k: aggregate(v, n) for k, v in results.items()}).T
    scores.to_csv(R / "pilot_metrics.csv", index_label="method")
    df = pd.DataFrame(sum(results.values(), []))
    errors = df.explode("errors").dropna(subset=["errors"])
    errors[["method", "sample_id", "errors", "facts", "relation", "reason"]].to_csv(
        R / "pilot_error_analysis.csv", index=False
    )
    save("pilot_run_metadata.json", meta)
    (R / "pilot_summary.md").write_text(
        "# Validation pilot\n\n```\n"
        + scores.to_string()
        + "\n"
        + errors.groupby(["method", "errors"]).size().to_string()
        + "\n```\n\nTags overlap. Wrong newest is a descriptive association. Mapping failures excluded before sampling. Review pending."
    )
    for k in ["EM", "F1"]:
        plot(scores[k], "Pilot " + k, k)
    plot(errors.errors.value_counts(), "Pilot errors", "Occurrences")
    for k in ["relation", "facts"]:
        frame = df.groupby([k, "method"]).EM.mean().unstack()
        frame.to_csv(R / f"pilot_by_{k}.csv")
        plot(frame, "Pilot by " + k, "EM")


def diagnostic():
    """Post-hoc validation analysis only. Do not use for model selection."""
    from transformers import AutoTokenizer

    path = "models/qwen"
    if not Path(path + "/tokenizer_config.json").exists():
        path = config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(path, revision=config["revision"])
    result = []
    for x in rows(D / "pilot_validation.jsonl"):
        v = visible(x)
        ids, reason = temporal(v, v["memories"])
        prompt = tokenizer.apply_chat_template(
            messages(v),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert x["sample_id"] not in prompt and "gold_evidence_ids" not in prompt
        result.append(
            dict(
                sample_id=x["sample_id"],
                correct=set(ids) == set(x["gold_evidence_ids"]),
                fallback=bool(reason),
                prompt_tokens=len(tokenizer.encode(prompt, add_special_tokens=False)),
                golds=len(x["gold_evidence_ids"]),
                boundary=x["boundary"],
                first_gold=min(int(i[1:]) for i in x["gold_evidence_ids"]),
            )
        )
    frame = pd.DataFrame(result)
    frame.to_csv(R / "interval_diagnostic.csv", index=False)
    print(frame.describe(include="all").T)
    print("Full-set interval EM", frame.correct.mean())
    print("Rule errors by first gold position (descriptive only)")
    frame["rule_em"] = [r["EM"] for r in rows(P / "pilot_rule_based.jsonl")]
    print(frame.groupby("first_gold").rule_em.agg(["mean", "size"]))
