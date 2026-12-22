"""Read-only verification of the archived T4 validation pilot."""

import json, zipfile
from pathlib import Path
import pandas as pd
from transformers import AutoTokenizer
from .verification import digest, load_pilot, manifest, pilot_path, config, original
from .validation import visible, rows, R, save
from .prompts import SYSTEM
from .gpu import encode
from .inspection import raw
from .preprocessing import mapping
from .baselines import dates, predict
from .pilot import P, record
from .metrics import aggregate

run = P / "pilot_v11"
archive = Path("outputs/logs/colab_v11")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def classify(valid, p, g):
    """Mutually exclusive outcomes. Invalid responses never count as abstentions."""
    if not valid:
        return "Invalid output"
    if p == g:
        return "Exact"
    if not p:
        return "False abstention"
    if p < g:
        return "Missing only"
    if p > g:
        return "Extra only"
    if p & g:
        return "Partial swap"
    return "Disjoint"


def independent_check(x, r):
    """Cross-check this nonempty pilot with a separate set-score calculation."""
    g = set(x["gold_evidence_ids"])
    require(bool(g), "Unexpected empty target")
    try:
        obj = json.loads(r["raw"])
    except json.JSONDecodeError:
        require(
            r["invalid_json"] == 1
            and not r["valid"]
            and r["EM"] == r["F1"] == r["false_abstention"] == 0,
            "Malformed output penalty",
        )
        return
    require(
        isinstance(obj, dict) and list(obj) == ["selected_memory_ids"],
        "Unexpected schema",
    )
    ids = obj["selected_memory_ids"]
    p = set(ids)
    require(
        isinstance(ids, list)
        and len(p) == len(ids)
        and p <= {m["id"] for m in x["memories"]},
        "Invalid ID set",
    )
    precision = len(g & p) / max(1, len(p))
    recall = len(g & p) / len(g)
    harmonic = (
        2 * precision * recall / (precision + recall) if precision + recall else 0
    )
    require(
        r["valid"]
        and r["EM"] == int(g == p)
        and abs(r["F1"] - harmonic) < 1e-12
        and precision == r["precision"]
        and recall == r["recall"]
        and r["false_abstention"] == int(not p)
        and r["abstention_accuracy"] is None,
        x["sample_id"],
    )


def describe(x, r, query_type):
    v = visible(x)
    (q,) = dates(v["query"])
    spans = {m["id"]: dates(m["text"]) for m in v["memories"]}
    active = {k for k, (a, b) in spans.items() if a <= q <= b}
    g = set(x["gold_evidence_ids"])
    require(active == g, x["sample_id"])
    p = set(r["predicted_ids"]) if r["valid"] else set()
    extra = p - g
    missing = g - p if r["valid"] else set()
    starts = {k: a for k, (a, b) in spans.items()}
    latest = max(starts.values())
    newest = {k for k, a in starts.items() if a == latest}
    rank = 1 + sum(a > max(starts[k] for k in g) for a in starts.values())
    pos = min(int(k[1:]) for k in g)
    n = len(spans)
    gap = min(min(q - spans[k][0], spans[k][1] - q) for k in g)
    interval = (
        "point"
        if any(spans[k][0] == spans[k][1] for k in g)
        else "endpoint" if not gap else "interior"
    )
    return dict(
        sample_id=x["sample_id"],
        outcome=classify(r["valid"], p, g),
        EM=r["EM"],
        F1=r["F1"],
        false_abstention=r["false_abstention"],
        valid=r["valid"],
        error=r["error"],
        candidates=n,
        golds=len(g),
        cardinality="single" if len(g) == 1 else "multi",
        query_type=query_type,
        relation=x["relation"],
        interval=interval,
        boundary=x["boundary"],
        tokens=r["tokens"],
        completion=r["completion_tokens"],
        total=r["total_tokens"],
        first_gold=pos,
        position=(pos - 0.5) / n,
        recency_rank=rank,
        edge_months=gap,
        latest_start_minus_query=latest - q,
        missing=" ".join(sorted(missing)),
        extra=" ".join(sorted(extra)),
        multi_missing=bool(missing and len(g) > 1),
        wrong_latest=bool(extra & newest),
        latest_trap=not bool(newest & g),
        past_extra=any(spans[k][1] < q for k in extra),
        future_extra=any(spans[k][0] > q for k in extra),
        at_cap=r["completion_tokens"] == 96,
        group=x["group_id"],
        gold_ids=" ".join(sorted(g)),
        raw=r["raw"],
        query=x["query"],
    )


def groups(frame):
    """One record per stratum. Quantities are sample macro averages."""
    df = frame.copy()
    for name, field, bins in [
        ("pool", "candidates", [0, 3, 5, 8, 12, 1000]),
        ("length", "tokens", [0, 300, 500, 800, 1200, 2048, 3072]),
        ("relative_position", "position", [0, 0.25, 0.5, 0.75, 1]),
        ("rank", "recency_rank", [0, 1, 3, 5, 1000]),
        ("distance_months", "edge_months", [-1, 0, 3, 12, 60, 100000]),
        ("newest_offset", "latest_start_minus_query", [-100000, 0, 12, 60, 100000]),
    ]:
        df[name] = pd.cut(df[field], bins)
    output = []
    for column in [
        "pool",
        "golds",
        "cardinality",
        "query_type",
        "interval",
        "boundary",
        "length",
        "relative_position",
        "rank",
        "distance_months",
        "newest_offset",
        "first_gold",
        "candidates",
        "recency_rank",
    ]:
        for key, d in df.groupby(column, observed=True):
            output.append(
                dict(
                    dimension=column,
                    stratum=str(key),
                    n=len(d),
                    correct=int(d.EM.sum()),
                    EM=d.EM.mean(),
                    F1=d.F1.mean(),
                    false_abstention=d.false_abstention.mean(),
                )
            )
    return pd.DataFrame(output)


def verify_run():
    data = load_pilot()
    ids = [x["sample_id"] for x in data]
    cfg = json.loads((run / "configuration.json").read_text())
    identity = digest(run / "configuration.json")
    zpath = next(archive.glob("*.zip"))
    with zipfile.ZipFile(zpath) as z:
        require(z.testzip() is None, "ZIP CRC")
        for member in z.infolist():
            if not member.is_dir():
                require(
                    member.filename
                    in [
                        str(p)
                        for p in [
                            manifest,
                            *run.glob("*"),
                            P / "pilot_v11_smoke/configuration.json",
                        ]
                    ],
                    "Archive member",
                )
                require(
                    z.read(member) == Path(member.filename).read_bytes(),
                    member.filename,
                )
    smoke = json.loads((P / "pilot_v11_smoke/configuration.json").read_text())
    require(smoke == dict(cfg, experiment="pilot_v11_smoke"), "Smoke differs")
    for k, h in cfg["source"].items():
        require(digest(f"src/{k}.py") == h, k)
    require(
        digest(archive / "gpu_colab_verified.py") == cfg["source"]["gpu"],
        "Colab source",
    )
    for k, h in config["tokenizer_hashes"].items():
        require(digest(Path("models/qwen") / k) == h, k)
    tok = AutoTokenizer.from_pretrained("models/qwen", padding_side="left")
    expected = dict(
        model=config["model_name"],
        revision=config["revision"],
        tokenizer_revision=config["revision"],
        system=SYSTEM,
        template=tok.chat_template,
        thinking=False,
        manifest=digest(manifest),
        dataset=digest(pilot_path),
        context=config["context"],
        batch=4,
        precision="torch.float16",
        gpu="Tesla T4",
        seed=42,
        generation=dict(
            do_sample=False,
            num_beams=1,
            max_new_tokens=96,
            pad_token_id=tok.pad_token_id,
        ),
    )
    for k, val in expected.items():
        require(cfg[k] == val, k)
    pred = list(rows(run / "pilot_zero_shot.jsonl"))
    require(
        [r["sample_id"] for r in pred] == ids and len(set(ids)) == 500,
        "Manifest order or duplicates",
    )
    wanted = set(ids)
    source = {r["id"]: r for r in raw("validation") if r["id"] in wanted}
    lengths = []
    for i in range(0, len(data), 4):
        vs = list(map(visible, data[i : i + 4]))
        enc = encode(tok, vs)
        require(
            (enc.attention_mask[:, -1] == 1).all()
            and (enc.attention_mask.diff(dim=1) >= 0).all(),
            "padding",
        )
        lengths.extend(enc.attention_mask.sum(1).tolist())
    details = []
    replayed = []
    for x, r, n in zip(data, pred, lengths, strict=True):
        sid = x["sample_id"]
        a = source[sid]
        state, _, facts, inds, boundary = mapping(a)
        require(
            state == "success"
            and set(x["gold_evidence_ids"]) == {x["forward"][k] for k in inds}
            and x["query"] == a["question"]
            and x["boundary"] == boundary,
            sid,
        )
        lines = a["fact_context"].splitlines()
        require(
            len(x["memories"]) == len(lines)
            and all(
                m["text"] == lines[int(x["reverse"][m["id"]])].strip()
                for m in x["memories"]
            ),
            sid,
        )
        v = visible(x)
        independent_check(x, r)
        check = record(x, v, "zero_shot", r["raw"], r["latency_ms"], length=n)
        require(
            all(r[k] == v0 for k, v0 in check.items()) and identity == r["run_hash"],
            sid,
        )
        require(
            n + 96 <= 3072
            and 0 < r["completion_tokens"] <= 96
            and n + r["completion_tokens"] == r["total_tokens"],
            sid,
        )
        replayed.append(check)
        details.append(
            describe(
                x,
                check
                | dict(
                    completion_tokens=r["completion_tokens"],
                    total_tokens=r["total_tokens"],
                ),
                facts[0]["relation"],
            )
        )
    tags = (
        pd.DataFrame(replayed)
        .explode("errors")
        .dropna(subset=["errors"])[["sample_id", "errors", "relation", "facts"]]
    )
    pd.testing.assert_frame_equal(
        tags.reset_index(drop=True), pd.read_csv(run / "errors.csv")
    )
    summary = dict(
        aggregate(replayed, len(ids)),
        peak_bytes=max(r["peak_bytes"] for r in pred),
        inference_seconds=sum(r["latency_ms"] for r in pred) / 1000,
        run_hash=identity,
    )
    ref = pd.read_csv(run / "metrics.csv")
    pd.testing.assert_frame_equal(
        pd.DataFrame([summary]), ref, check_dtype=False, rtol=1e-12, atol=1e-12
    )
    cpu = {}
    for name in (*original, "temporal_only"):
        cached = list(rows(P / f"pilot_{name}.jsonl"))
        scores = []
        for x, r in zip(data, cached, strict=True):
            v = visible(x)
            selection, reason = predict(name, v)
            require(
                r["sample_id"] == x["sample_id"]
                and r["gold_ids"] == x["gold_evidence_ids"]
                and selection == r["predicted_ids"],
                name,
            )
            s = record(x, v, name, r["raw"], r["latency_ms"], reason)
            require(
                s["predicted_ids"] == selection and all(s[k] == r[k] for k in s), name
            )
            scores.append(s)
        cpu[name] = aggregate(scores, len(ids))
    comparison = pd.DataFrame(cpu | {"zero_shot": aggregate(replayed, len(ids))}).T
    frame = pd.DataFrame(details)
    return frame, comparison, summary


def export():
    frame, comparison, summary = verify_run()
    errors = frame[frame.EM == 0]
    strata = groups(frame)
    frame.to_csv(R / "zero_shot_audit.csv", index=False)
    errors.to_csv(R / "zero_shot_errors.csv", index=False)
    strata.to_csv(R / "zero_shot_strata.csv", index=False)
    comparison.to_csv(R / "pilot_comparison_v12.csv", index_label="method")
    pd.DataFrame([summary]).to_csv(R / "zero_shot_recomputed.csv", index=False)
    save(
        "phase12_verification.json",
        dict(
            inputs={p.name: digest(p) for p in archive.iterdir() if p.is_file()},
            run_hash=summary["run_hash"],
            verified=len(frame),
            errors=len(errors),
            outcomes=frame.outcome.value_counts().to_dict(),
            tags=frame[
                [
                    "multi_missing",
                    "wrong_latest",
                    "past_extra",
                    "future_extra",
                    "at_cap",
                ]
            ]
            .sum()
            .to_dict(),
        ),
    )
    return frame, comparison, strata


if __name__ == "__main__":
    frame, comparison, strata = export()
    print(comparison.round(4))
    print(frame.outcome.value_counts())
