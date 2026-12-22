"""Read-only analysis of archived model runs. Execute from repository root."""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, re, math, random
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest
from .metrics import score
from .validation import visible, rows

OUT = Path("outputs/final_analysis_v1.1")
P3 = Path("outputs/phase3/ct-sft-phase3")
P4 = Path("outputs/phase4/ct-sft-phase4")
LLM = ["Zero-shot", "Standard SFT", "CT-SFT"]
VAR = ["zero_shot", "standard", "ct"]
SETS = {"L2": ("tempreason", 1000), "ValidMem": ("validmem", 466)}
CPU = {
    "random": "Random",
    "recency": "Recency",
    "bm25": "BM25",
    "bm25_recency": "BM25 + Recency",
    "rule_based": "BM25 + quy tắc",
    "temporal_only": "Temporal-only",
    "latest_nonfuture": "Latest non-future",
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify():
    files = read(OUT / "artifact_manifest.json")["sha256"]
    for p, h in files.items():
        check(sha(p) == h, "Sai checksum " + p)
    return len(files)


def normalize(raw):
    """Only unwrap one complete block. Leave malformed payloads for the strict scorer."""
    s = raw.strip()
    m = re.fullmatch(
        r"```[ \t]*(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```", s, re.S | re.I
    )
    return m[1] if m and "```" not in m[1] else s


def align(data, recs):
    ids = [x["sample_id"] for x in data]
    by = {r["sample_id"]: r for r in recs}
    check(len(ids) == len(set(ids)) and len(by) == len(recs), "duplicate IDs")
    check(set(ids) == set(by), "missing or additional IDs")
    ordered = [by[i] for i in ids]
    for x, r in zip(data, ordered):
        check(
            x["gold_evidence_ids"] == r["gold_ids"], "gold mismatch " + x["sample_id"]
        )
    return ordered


def classify(r):
    if not r["valid"]:
        return r["error"]
    p, g = set(r["predicted_ids"]), set(r["gold_ids"])
    if p == g:
        return "exact"
    if not p:
        return "false_abstention"
    if not g:
        return "failure_to_abstain"
    if p < g:
        return "missing_only"
    if p > g:
        return "extra_only"
    return "partial_overlap" if p & g else "disjoint"


def measure(x, text):
    ids = [m["id"] for m in x["memories"]]
    gold = x["gold_evidence_ids"]
    check(
        len(ids) == len(set(ids))
        and len(set(gold)) == len(gold)
        and set(gold) <= set(ids),
        "candidate schema",
    )
    r = score(text, gold, ids)
    valid = r["valid"]
    g = set(gold)
    p = set(r["predicted_ids"]) if valid else set()
    return dict(
        r,
        id=x["sample_id"],
        k=len(g),
        category=classify(r),
        missing=bool(valid and g - p),
        extra=bool(valid and p - g),
        missing_ids=sorted(g - p) if valid else None,
        extra_ids=sorted(p - g) if valid else None,
    )


def metrics(a):
    n = len(a)
    valid = sum(x["valid"] for x in a)
    out = {
        k: sum(r[k] for r in a) / n if n else None
        for k in [
            "EM",
            "precision",
            "recall",
            "F1",
            "invalid_json",
            "invalid_id",
            "invalid_output",
        ]
    }
    for k in ["missing", "extra"]:
        out[k + "_n"] = sum(r[k] for r in a)
        out[k + "_rate"] = out[k + "_n"] / valid if valid else None
    return dict(n=n, valid=valid, compliance=valid / n if n else None, **out)


def abstain(a):
    empty = sum(r["k"] == 0 for r in a)
    z = Counter(r["category"] for r in a)
    correct = sum(r["k"] == 0 and r["EM"] for r in a)
    fail = z["failure_to_abstain"]
    false = z["false_abstention"]
    return dict(
        empty=empty,
        nonempty=len(a) - empty,
        correct=correct,
        correct_rate=correct / empty if empty else None,
        fail=fail,
        fail_rate=fail / empty if empty else None,
        invalid_empty=empty - correct - fail,
        false=false,
        false_rate=false / (len(a) - empty) if len(a) > empty else None,
    )


def paired(a, b, seed=42, reps=50000):
    check(
        len(a) == len(b) > 0
        and len(set(x["id"] for x in a)) == len(a)
        and all(
            (x["id"], x["gold_ids"]) == (y["id"], y["gold_ids"]) for x, y in zip(a, b)
        ),
        "paired IDs/gold",
    )
    d = np.array([[y[k] - x[k] for x, y in zip(a, b)] for k in ["EM", "F1"]])
    w = int((d[0] > 0).sum())
    l = int((d[0] < 0).sum())
    both = sum(x["EM"] for x in a) - l
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0, reps, 500):
        idx = rng.integers(0, len(a), size=(min(500, reps - i), len(a)))
        samples.append(d[:, idx].mean(axis=2))
    low, high = (
        np.percentile(np.concatenate(samples, axis=1), [2.5, 97.5], axis=1) * 100
    )
    return dict(
        both=both,
        ct_only=w,
        standard_only=l,
        neither=len(a) - both - w - l,
        EM_pp=d[0].mean() * 100,
        lo=low[0],
        hi=high[0],
        F1_pp=d[1].mean() * 100,
        F1_lo=low[1],
        F1_hi=high[1],
        p=binomtest(w, w + l).pvalue if w + l else 1.0,
        seed=seed,
        reps=reps,
    )


def inputs(name, n):
    config = yaml.safe_load(Path("configs/final_evaluation.yaml").read_text())
    check(
        sha("configs/final_evaluation.yaml")
        == read(P4 / "execution_lock.json")["spec"]["config"],
        "config",
    )
    item = config["datasets"][name]
    check(sha(item["path"]) == item["sha256"], "manifest")
    m = read(item["path"])
    check(sha(m["file"]) == m["sha256"], "dataset")
    data = list(rows(m["file"]))
    ids = [x["sample_id"] for x in data]
    if name == "tempreason":
        random.Random(config["seed"]).shuffle(ids)
    check(ids == m["ids"] and len(ids) == len(set(ids)) and n in m["limits"], "scope")
    index = {x["sample_id"]: x for x in data}
    return [index[i] for i in ids]


def strict(data, path):
    recs = list(rows(path / "predictions.jsonl"))
    aligned = align(data, recs)
    check(recs == aligned, "order")
    a = [measure(x, r["raw"]) for x, r in zip(data, aligned)]
    for x, r in zip(a, aligned):
        check(all(x[k] == r[k] for k in score("", [], [])), r["sample_id"])
    summary = read(path / "metrics.json")
    check(
        summary["n"] == len(data) and summary["correct"] == sum(r["EM"] for r in a),
        "count drift",
    )
    for k, v in [
        ("abstention_accuracy", "correct_rate"),
        ("false_abstention", "false_rate"),
    ]:
        value = abstain(a)[v]
        check(
            summary[k] == value
            or (value is not None and math.isclose(summary[k], value, abs_tol=1e-12)),
            k,
        )
    for k, v in metrics(a).items():
        if k in summary:
            check(math.isclose(summary[k], v, abs_tol=1e-12), k)
    return a


def analyze():
    tables = defaultdict(list)
    examples = []
    details = []
    for ds, (name, n) in SETS.items():
        full = inputs(name, n)
        data = full[:n]
        runs = {
            label: strict(data, P4 / name / v / str(n)) for v, label in zip(VAR, LLM)
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                [(x["sample_id"], visible(x), x["gold_evidence_ids"]) for x in data],
                sort_keys=True,
            ).encode()
        ).hexdigest()
        for key, label in CPU.items():
            if key == "latest_nonfuture" and ds == "ValidMem":
                continue
            path = Path("outputs/phase4_local/cpu") / name / key
            a = strict(full, path)[:n]
            if key != "latest_nonfuture":
                from .baselines import predict

                check(
                    all(
                        predict(key, visible(x))[0] == r["predicted_ids"]
                        for x, r in zip(data, a)
                    ),
                    f"public replay {key}",
                )
            tables["overall"].append(
                dict(dataset=ds, model=label, protocol="CPU", **metrics(a))
            )
        for label, a in runs.items():
            norm = [measure(x, normalize(z["raw"])) for x, z in zip(data, a)]
            for mode, b in [("Strict", a), ("Normalized", norm)]:
                meta = dict(dataset=ds, model=label, protocol=mode)
                tables["overall"].append(dict(meta, **metrics(b)))
                tables["abstention"].append(dict(meta, **abstain(b)))
                counts = Counter(z["category"] for z in b)
                tables["errors"].append(
                    dict(
                        meta,
                        **{
                            k: counts[k]
                            for k in "exact missing_only extra_only partial_overlap disjoint false_abstention failure_to_abstain invalid_json invalid_id duplicate_id schema".split()
                        },
                    )
                )
                for k in list(range(max(4, max(z["k"] for z in b)) + 1)) + ["2+"]:
                    group = [
                        z for z in b if (z["k"] >= 2 if k == "2+" else z["k"] == k)
                    ]
                    tables["cardinality"].append(
                        dict(meta, gold=str(k), **metrics(group))
                    )
                if mode == "Normalized":
                    for z in b:
                        details.append(
                            dict(
                                meta,
                                **{
                                    k: z[k]
                                    for k in [
                                        "id",
                                        "k",
                                        "category",
                                        "missing_ids",
                                        "extra_ids",
                                    ]
                                },
                            )
                        )
            tables["format"].append(
                dict(
                    dataset=ds,
                    model=label,
                    n=n,
                    changed=sum(x["raw"] != y["raw"] for x, y in zip(a, norm)),
                    recovered=sum(
                        not x["valid"] and y["valid"] for x, y in zip(a, norm)
                    ),
                )
            )
        s, c = runs["Standard SFT"], runs["CT-SFT"]
        tables["paired"].append(dict(dataset=ds, n=n, **paired(s, c)))
        tables["alignment"].append(
            dict(
                dataset=ds,
                n=n,
                methods=sum(
                    t["dataset"] == ds and t["protocol"] != "Normalized"
                    for t in tables["overall"]
                ),
                ordered_public_gold_sha256=fingerprint,
            )
        )
        for delta in ([1, -1, 0, "multi"] if ds == "L2" else [1, -1, 0]):
            options = [
                (x, r, t)
                for x, r, t in zip(data, s, c)
                if (
                    (r["k"] > 1 and r["EM"] and not t["EM"])
                    if delta == "multi"
                    else (t["EM"] - r["EM"] == delta and (delta or not r["EM"]))
                )
            ]
            x, r, t = min(options, key=lambda u: len(str(visible(u[0]))))
            examples.append(
                dict(
                    dataset=ds,
                    id=x["sample_id"],
                    public=visible(x),
                    gold=r["gold_ids"],
                    standard=r["predicted_ids"],
                    ct=t["predicted_ids"],
                    standard_error=r["category"],
                    ct_error=t["category"],
                    standard_missing=r["missing_ids"],
                    standard_extra=r["extra_ids"],
                    ct_missing=t["missing_ids"],
                    ct_extra=t["extra_ids"],
                )
            )
    write(OUT / "diagnostics/cases.json", examples)
    write(OUT / "diagnostics/differences.json", details)
    return dict(tables)


def export(tables):
    for folder in ("figures", "tables", "metrics", "diagnostics"):
        (OUT / folder).mkdir(exist_ok=True, parents=True)
    for key, values in tables.items():
        df = pd.DataFrame(values)
        if key == "errors":
            df = df.fillna(0)
        df.to_csv(OUT / "tables" / f"{key}.csv", index=False)

        df = df.rename(
            columns={
                "dataset": "Tập",
                "protocol": "Chấm",
                "model": "Phương pháp",
                "compliance": "Tuân thủ",
                "empty": "Gold rỗng",
                "nonempty": "Có gold",
                "valid": "Hợp lệ",
                "gold": "Số ID gold",
                "correct": "Từ chối đúng",
                "fail": "Không từ chối",
                "false": "Từ chối sai",
                "missing_rate": "Tỷ lệ thiếu",
                "extra_rate": "Tỷ lệ thừa",
                "both": "Cùng đúng",
                "neither": "Cùng sai",
                "standard_only": "Chỉ Standard",
                "ct_only": "Chỉ CT",
            }
        )

        def fmt(x):
            if pd.isna(x):
                return "N/A"
            if isinstance(x, float):
                return f"{x:.6f}".rstrip("0").rstrip(".")
            return str(x).replace("|", "/")

        lines = [
            list(df.columns),
            ["---"] * len(df.columns),
            *df.itertuples(index=False, name=None),
        ]
        (OUT / "tables" / f"{key}.md").write_text(
            "".join("| " + " | ".join(map(fmt, row)) + " |\n" for row in lines)
        )
    write(OUT / "metrics/summary.json", tables)


def profile(t):
    from .preprocessing import mapping
    from .phase2_audit import read_view

    from .baselines import predict

    src = read("data/dataset_info.json")
    for spec in src.values():
        for f in spec["files"].values():
            check(sha(f["path"]) == f["sha256"], f["path"])
    mapped = {}
    status = Counter()
    for x in rows("data/raw/tempreason/test_l2.json"):
        key, _, _, ids, _ = mapping(x)
        status[key] += 1
        if key == "success":
            mapped[x["id"]] = set(ids)
    t["mapping"] = [dict(status=k, n=v) for k, v in status.items()]
    names = ["Standard", "CT", "Original", "Challenge", "L2", "ValidMem"]
    sets = [
        list(rows(p))
        for p in [
            "data/augmented/standard.jsonl",
            "data/augmented/ct.jsonl",
            "data/processed/tempreason_validation.jsonl",
            "data/augmented/challenge_validation.jsonl",
        ]
    ]
    full = inputs("tempreason", 1000)
    check(set(mapped) == {x["sample_id"] for x in full}, "mapped IDs")
    for x in full:
        check(
            mapped[x["sample_id"]] == {x["reverse"][i] for i in x["gold_evidence_ids"]},
            "mapping drift",
        )
    sets.extend([full[:1000], inputs("validmem", 466)])
    t["distribution"] = []
    t["histogram"] = []
    t["conditions"] = []
    for name, xs in zip(names, sets):
        n = len(xs)
        counts = [len(x["memories"]) for x in xs]
        g = [len(x["gold_evidence_ids"]) for x in xs]
        for field, values in [
            ("candidate", counts),
            ("gold", g),
            ("scenario", [x["scenario_type"] for x in xs]),
        ]:
            t["histogram"].extend(
                dict(dataset=name, variable=field, value=k, n=v, rate=v / n)
                for k, v in sorted(Counter(values).items())
            )
        schemas = {
            (tuple(sorted(visible(x))), tuple(sorted(m)))
            for x in xs
            for m in visible(x)["memories"]
        }
        check(len(schemas) == 1, "mixed schemas")
        a, b = next(iter(schemas))
        t["distribution"].append(
            dict(
                dataset=name,
                n=n,
                min_candidates=min(counts),
                median_candidates=float(np.median(counts)),
                p95=float(np.percentile(counts, 95)),
                max_candidates=max(counts),
                mean_candidates=float(np.mean(counts)),
                over8=sum(k > 8 for k in counts),
                empty=g.count(0),
                empty_rate=g.count(0) / n,
                single=g.count(1),
                multi=sum(k >= 2 for k in g),
                max_gold=max(g),
                unique_queries=len({x["query"] for x in xs}),
                input_keys=", ".join(a),
                memory_keys=", ".join(b),
            )
        )

    def shape(x):
        t = x["audit"]
        q = t["q"]
        return (
            t["format"],
            tuple(
                sorted(
                    (
                        f["kind"],
                        f["group"] == t["group"],
                        int(np.sign(f["start"] - q)),
                        2 if f["end"] == None else int(np.sign(f["end"] - q)),
                    )
                    for f in t["facts"]
                )
            ),
        )

    s = read(P3 / "locked.json")
    c = s["config"]
    train = c["training"]
    check(
        all(read_view(visible(x))[0] == set(x["gold_evidence_ids"]) for x in sets[3]),
        "challenge replay",
    )
    for v, xs in zip(["standard", "ct"], sets):
        p = P3 / v
        meta = read(p / "run.json")
        sel = read(p / "selected.json")
        check(
            meta["spec"] == s and meta["source"] == sha(f"data/augmented/{v}.jsonl"),
            "training identity",
        )
        logs = read(p / "training_log.json")
        cfg = read("outputs/results/phase3_preflight.json")["training"][v]
        check(
            cfg["sha256"] == meta["source"]
            and sum(x["supervised_tokens"] for x in logs)
            == cfg["loss_tokens"] * train["num_train_epochs"],
            "tokens",
        )
        best = min(sel["scores"], key=lambda k: (-sum(sel["scores"][k]), int(k)))
        check(int(best) == sel["step"], "selection")
        for step, pair in sel["scores"].items():
            scores = read(p / f"validation-{step}/summary.json")["scores"]
            check(
                pair == [scores[k]["EM"] for k in ["original", "challenge"]],
                "checkpoint metrics",
            )
        shapes = set(map(shape, xs))
        t["conditions"].append(
            dict(
                model=v,
                base=c["model_name"],
                seed=c["seed"],
                n=len(xs),
                steps=len(logs),
                epochs=train["num_train_epochs"],
                effective_batch=train["per_device_train_batch_size"]
                * train["gradient_accumulation_steps"],
                lr=train["learning_rate"],
                rank=c["lora"]["r"],
                alpha=c["lora"]["alpha"],
                dropout=c["lora"]["dropout"],
                selected=sel["step"],
                tokens=cfg["sequence_tokens"],
                loss_tokens=cfg["loss_tokens"],
                patterns=len(shapes),
                challenge_match=sum(shape(x) in shapes for x in sets[3]),
                challenge_n=len(sets[3]),
            )
        )
    check(
        {x["sample_id"] for x in sets[0]} & {x["sample_id"] for x in sets[1]}
        == {x["sample_id"] for x in rows("data/augmented/common.jsonl")},
        "shared IDs",
    )


def plot(t):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "font.size": 11,
            "text.color": "#142D43",
            "axes.labelcolor": "#142D43",
            "xtick.color": "#324B63",
            "ytick.color": "#324B63",
            "svg.hashsalt": "CT-SFT",
        }
    )
    colors = ["#926594", "#2359A1", "#00816D"]
    orange = "#C3631C"

    def canvas(title, sub, w=11, h=5.8):
        f, ax = plt.subplots(figsize=(w, h))
        f.subplots_adjust(left=0.22, right=0.96, top=0.76, bottom=0.16)
        f.text(0.04, 0.91, title, fontsize=18, weight="bold")
        f.text(0.04, 0.84, sub, fontsize=11, color="#496176")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DBE3EC")
        return f, ax

    def save(f, key):
        for ext in ["png", "svg"]:
            f.savefig(
                OUT / "figures" / f"{key}.{ext}",
                dpi=300,
                metadata={"Date": None} if ext == "svg" else {},
            )
        plt.close(f)

    def bars(key, title, sub, labels, values, series, palette, unit="%", height=5.8):
        f, ax = canvas(title, sub, h=height)
        y = np.arange(len(labels))
        width = 0.76 / len(series)
        top = 100 if unit == "%" else max(max(v) for v in values)
        for i, (name, vs, col) in enumerate(zip(series, values, palette)):
            rects = ax.barh(
                y + (i - (len(series) - 1) / 2) * width,
                vs,
                width * 0.91,
                color=col,
                label=name,
            )
            ax.bar_label(
                rects,
                labels=[
                    f"{x:.2f}".replace(".", ",") if unit == "%" else str(x) for x in vs
                ],
                padding=4,
                fontsize=9,
            )
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlim(0, top * 1.12)
        ax.set_xlabel(unit)
        f.legend(
            loc="lower center",
            bbox_to_anchor=(0.54, 0),
            ncol=len(series),
            frameon=False,
        )
        save(f, key)

    r = t["overall"]
    for ds, (_, n) in SETS.items():
        vals = [a for a in r if a["dataset"] == ds and a["protocol"] != "Strict"]
        bars(
            "overall_" + ds,
            "Lựa chọn bằng chứng · " + ds,
            f"n = {n}   /   Cùng ID, cùng ứng viên   /   LLM sau chuẩn hóa định dạng",
            [v["model"] for v in vals],
            [[100 * x[k] for x in vals] for k in ["EM", "F1"]],
            ["Exact Match", "F1"],
            ["#264F79", "#089384"],
            height=8,
        )
    z = [a for a in r if a["model"] == LLM[0]]
    scope = "L2 · n = 1.000     /     ValidMem · n = 466"
    bars(
        "format",
        "Zero-shot · Định dạng và kết quả",
        scope,
        [v["dataset"] + " · " + v["protocol"] for v in z],
        [[x[k] * 100 for x in z] for k in ["EM", "invalid_output"]],
        ["EM", "Output không hợp lệ"],
        [colors[0], orange],
    )
    sub = [
        a
        for a in t["cardinality"]
        if a["dataset"] == "L2"
        and a["protocol"] == "Normalized"
        and a["n"]
        and a["gold"] != "2+"
    ]
    bars(
        "cardinality",
        "EM theo số bằng chứng đúng",
        "L2 · 1.000 câu   /   Sau chuẩn hóa   /   Nhóm 3–4 ID có rất ít mẫu",
        [f"{x['gold']} ID · n = {x['n']}" for x in sub if x["model"] == LLM[0]],
        [[100 * x["EM"] for x in sub if x["model"] == label] for label in LLM],
        LLM,
        colors,
        height=6.4,
    )
    bars(
        "errors",
        "Chọn thiếu và chọn thừa",
        scope + "    /    Hai loại lỗi có thể cùng xuất hiện",
        [ds + " · " + lab for ds in SETS for lab in ["Thiếu", "Thừa"]],
        [
            [
                100 * x[k]
                for x in r
                if x["model"] == label and x["protocol"] == "Strict"
                for k in ["missing_rate", "extra_rate"]
            ]
            for label in LLM[1:]
        ],
        LLM[1:],
        colors[1:],
    )
    sub = [
        a
        for a in t["abstention"]
        if a["dataset"] == "ValidMem" and a["protocol"] == "Normalized"
    ]
    bars(
        "abstention",
        "Từ chối trên ValidMem",
        "Sau chuẩn hóa   /   Mẫu số theo loại gold",
        ["Đúng · n = 69", "Không từ chối · n = 69", "Từ chối sai · n = 397"],
        [
            [100 * x[k] for k in ["correct_rate", "fail_rate", "false_rate"]]
            for x in sub
        ],
        LLM,
        colors,
        height=6.2,
    )
    bars(
        "distribution",
        "Phân bố bằng chứng và ứng viên",
        "L2 chỉ gồm tập con đã chấm   /   Tỷ lệ trên từng tập",
        [x["dataset"] + " · " + str(x["n"]) for x in t["distribution"]],
        [
            [x[k] / x["n"] * 100 for x in t["distribution"]]
            for k in ["empty", "multi", "over8"]
        ],
        ["Gold rỗng", "Đa bằng chứng", "Trên 8 ứng viên"],
        [orange, "#426C93", colors[2]],
        height=7,
    )
    bars(
        "paired",
        "Các câu hai adapter bất đồng về EM",
        scope,
        list(SETS),
        [[x[k] for x in t["paired"]] for k in ["standard_only", "ct_only"]],
        ["Chỉ Standard đúng", "Chỉ CT đúng"],
        colors[1:],
        "Số câu",
        5,
    )
    f, ax = canvas(
        "Chênh lệch CT-SFT trừ Standard SFT",
        scope + "    /    CI 95% ghép cặp · 50.000 lần",
    )
    ax.axvline(0, color="#62758A", lw=1.3, ls="--")
    labels = []
    for j, x in enumerate(t["paired"]):
        for k, prefix in enumerate(["", "F1_"]):
            y = 3 - 2 * j - k
            labels.append(x["dataset"] + " · " + ["EM", "F1"][k])
            val = x[["EM_pp", "F1_pp"][k]]
            lo = x[prefix + "lo"]
            hi = x[prefix + "hi"]
            ax.errorbar(
                val,
                y,
                xerr=[[val - lo], [hi - val]],
                fmt="o",
                capsize=6,
                lw=2.6,
                color=colors[2 - k],
            )
            ax.text(
                val,
                y + 0.19,
                f"{val:+.2f} [{lo:.2f}, {hi:.2f}]".replace(".", ","),
                ha="center",
            )
    ax.set_yticks([3, 2, 1, 0], labels)
    ax.set_ylim(-0.45, 3.65)
    ax.set_xlim(-10, 7)
    ax.set_xlabel("Điểm phần trăm")
    save(f, "intervals")


def run():
    for folder in ("figures", "tables", "metrics", "diagnostics"):
        (OUT / folder).mkdir(exist_ok=True, parents=True)
    try:
        t = analyze()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Thiếu artifact gốc {exc.filename}. Khôi phục bản local theo README, không tự tạo nhãn."
        ) from exc
    try:
        profile(t)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Thiếu dữ liệu phân bố hoặc hồ sơ huấn luyện {exc.filename}"
        ) from exc
    export(t)
    plot(t)
    return t


if __name__ == "__main__":
    run()
