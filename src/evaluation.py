"""Frozen Phase 4 inference. Run from the project root."""

from pathlib import Path
import argparse, json, random, time, math, sys, os, gc
import yaml, torch
from tqdm import tqdm
from .training import (
    tokenizer,
    latest,
    identity,
    require,
    sha,
    read,
    dump,
    summarize,
    environment,
)
from .validation import rows, visible
from .gpu import encode, suffix
from .metrics import KEY, score
from .baselines import predict
from .prompts import messages

PIN = "51cbd0957762737188b900e1d4d1613f76ded34e14278bee37f8fdf26f0ef955"
CFG = Path("configs/final_evaluation.yaml")
BENCH = Path("configs/phase4/benchmark.json")
MODELS = ("ct", "standard", "zero_shot")
DRIVE = Path("/content/drive/MyDrive")


def checked(p, digest):
    require(sha(p) == digest, f"Checksum mismatch {p}")
    return Path(p)


C = yaml.safe_load(checked(CFG, PIN).read_text())
checked("configs/pilot.yaml", C["pilot"])


def public(x, name):
    v = visible(x)
    ext = name == "validmem"
    require(
        name in C["datasets"]
        and set(v)
        == ({"query", "memories", "current_day"} if ext else {"query", "memories"})
        and v["query"]
        and v["memories"],
        "query schema",
    )
    if ext:
        require(type(v["current_day"]) is int, "clock")
    for i, m in enumerate(v["memories"], 1):
        require(
            set(m)
            == ({"id", "text", "created_day", "expires_day"} if ext else {"id", "text"})
            and m["id"] == f"M{i}"
            and isinstance(m["text"], str),
            "candidate schema",
        )
        if ext:
            require(
                type(m["created_day"]) is int
                and (m["expires_day"] is None or type(m["expires_day"]) is int),
                "day schema",
            )
    return v


def dataset(name):
    info = C["datasets"][name]
    m = read(checked(info["path"], info["sha256"]))
    a = list(rows(checked(m["file"], m["sha256"])))
    ids = [x["sample_id"] for x in a]
    if name == "tempreason":
        random.Random(42).shuffle(ids)
    require(ids == m["ids"] and len(set(ids)) == len(a) == m["limits"][-1], "manifest")
    index = {x["sample_id"]: x for x in a}
    for x in a:
        v = public(x, name)
        g = x["gold_evidence_ids"]
        require(
            isinstance(g, list)
            and len(g) == len(set(g))
            and set(g) <= {u["id"] for u in v["memories"]},
            "gold",
        )
    return m, [index[i] for i in ids]


def adapters(root):
    s = read(checked(root / "locked.json", C["phase3"]))
    require(
        s["config"]["revision"] == C["revision"]
        and s["config"]["model_name"] == C["model"],
        "base",
    )
    for v, f in C["adapters"].items():
        p = root / v
        sel = read(checked(p / "selected.json", f["selected"]))
        run = read(checked(p / "run.json", f["run"]))
        require(
            run["spec"] == s
            and sel["spec"] == identity(s)
            and sel["step"] == f["step"]
            and sel["run"] == identity(run),
            "selection",
        )
        for k, h in f["files"].items():
            checked(p / "best_adapter" / k, h)
    return {v: f["step"] for v, f in C["adapters"].items()}


def verify(root):
    tok = tokenizer()
    result = dict(adapters=adapters(root), revision=C["revision"], config=PIN)
    for name in C["datasets"]:
        m, a = dataset(name)
        lengths = [
            len(
                tok.apply_chat_template(
                    messages(public(x, name)),
                    tokenize=True,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
            )
            for x in a
        ]
        require(max(lengths) + 96 <= 3072, "overflow")
        result[name] = dict(
            count=len(a),
            maximum=max(lengths),
            sha256=m["sha256"],
            manifest=C["datasets"][name]["sha256"],
        )
    result["benchmark"] = len(read(checked(BENCH, C["benchmark"])))
    return result


def record(x, raw, ms, reason=""):
    return dict(
        sample_id=x["sample_id"],
        latency_ms=ms,
        fallback=bool(reason),
        reason=reason,
        **score(raw, x["gold_evidence_ids"], [m["id"] for m in x["memories"]]),
    )


def save_lines(p, a):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".partial")
    with tmp.open("w") as stream:
        for r in a:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=stream)
    tmp.replace(p)


def report(p, m, a):
    n = len(a)
    total = len(m["ids"])
    require(
        [r["sample_id"] for r in a] == m["ids"][:n] and n in m["limits"], "coverage"
    )
    result = dict(
        scope="full" if n == total else "subset",
        n=n,
        total=total,
        full_coverage=n / total,
        correct=sum(x["EM"] for x in a),
        **summarize(a),
    )
    if "english" in m:
        en = set(m["english"])
        subset = [x for x in a if x["sample_id"] in en]
        require(len(subset) == 439, "English subset")
        result["english"] = dict(n=len(subset), **summarize(subset))
    save_lines(p / "predictions.jsonl", a)
    dump(p / "metrics.json", result)
    return result


def cpu(out):
    result = {}
    for name in C["datasets"]:
        m, data = dataset(name)
        result[name] = {}
        methods = "random recency bm25 bm25_recency rule_based temporal_only".split()
        if name == "tempreason":
            methods.append("latest_nonfuture")
        for method in methods:
            a = []
            for x in data:
                v = public(x, name)
                start = time.perf_counter()
                ids, reason = (
                    latest(v) if method == "latest_nonfuture" else predict(method, v)
                )
                ms = (time.perf_counter() - start) * 1000
                a.append(record(x, json.dumps({KEY: ids}), ms, reason))
            result[name][method] = report(out / "cpu" / name / method, m, a)
            print(name, method, result[name][method]["EM"], flush=True)
    dump(out / "cpu_summary.json", result)


def load(v, root):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    require(v in MODELS and torch.cuda.is_available(), "CUDA required")
    q = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        C["model"],
        revision=C["revision"],
        device_map={"": 0},
        dtype=torch.float16,
        quantization_config=q,
    )
    require(
        model.is_loaded_in_4bit and model.config._commit_hash == C["revision"],
        "revision / 4bit",
    )
    if v != "zero_shot":
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(root / v / "best_adapter"), is_trainable=False
        )
    require(
        sum(hasattr(m, "lora_A") for m in model.modules())
        == (0 if v == "zero_shot" else 196),
        "adapter coverage",
    )
    model.eval()
    return model


@torch.inference_mode()
def generate(model, tok, views):
    enc = encode(tok, views)
    require(enc.input_ids.shape[1] + C["max_new_tokens"] <= C["context"], "overflow")
    enc = enc.to("cuda")
    result = model.generate(
        **enc,
        do_sample=False,
        num_beams=1,
        max_new_tokens=96,
        pad_token_id=tok.pad_token_id,
        use_cache=True,
    )
    return tok.batch_decode(
        suffix(result, enc.input_ids).cpu(), skip_special_tokens=True
    )


def release():
    gc.collect()
    torch.cuda.empty_cache()


def benchmark(v, root, tok, sizes):
    xs = read(checked(BENCH, C["benchmark"]))
    model = load(v, root)
    generate(model, tok, xs[-1:])
    stats = {}
    for bs in sizes:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            raw = []
            for i in range(0, len(xs), bs):
                raw.extend(generate(model, tok, xs[i : i + bs]))
            torch.cuda.synchronize()
            stats[str(bs)] = dict(
                samples_s=len(xs) / (time.perf_counter() - start),
                peak=torch.cuda.max_memory_allocated(),
                digest=identity(raw),
                raw=raw,
            )
        except torch.cuda.OutOfMemoryError:
            if bs == 4:
                raise
            stats["8"] = dict(oom=True)
    return stats


def choose(stats, total):
    for a in stats.values():
        x, y = a["4"], a["8"]
        if (
            y.get("oom")
            or x["raw"] != y["raw"]
            or y["peak"] > total * 0.85
            or y["samples_s"] <= x["samples_s"]
        ):
            return 4
    return 8


def spec():
    env = environment()
    require(env["versions"]["bitsandbytes"] == "0.51.0", "Use verified bitsandbytes")
    return dict(
        config=PIN,
        environment=env,
        code={
            p: sha("src/" + p + ".py")
            for p in [
                "evaluation",
                "gpu",
                "training",
                "validation",
                "metrics",
                "prompts",
            ]
        },
    )


def event(out, **fields):
    entry = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **fields)
    with (out / "execution.jsonl").open("a") as f:
        print(json.dumps(entry), file=f)
    print(entry, flush=True)


def lock(out, s):
    p = out / "execution_lock.json"
    value = read(p)
    require(
        value["spec"] == s
        and value["batch"] in [4, 8]
        and value["benchmark"] == sha(out / "benchmark.json"),
        "Runtime or lock mismatch",
    )
    require(
        value["batch"]
        == choose(
            read(out / "benchmark.json"), s["environment"]["device"]["total_bytes"]
        ),
        "Batch lock",
    )
    return value


def segments(limits, bs, target):
    require(target in limits and bs in (4, 8), "invalid scope")
    start = 0
    for stop in limits:
        for i in range(start, stop, bs):
            yield i, min(stop, i + bs)
        if stop == target:
            break
        start = stop


def process(folder, m, data, name, target, bs, run, fn=None):
    """Boundaries are fixed even when the requested target grows."""
    folder.mkdir(parents=True, exist_ok=True)
    key = identity(run)
    p = folder / "run.json"
    if p.exists():
        require(read(p) == run, "Run mismatch")
    else:
        require(fn is not None, "missing run")
        dump(p, run)
    a = []
    for i, end in tqdm(list(segments(m["limits"], bs, target)), desc=folder.name):
        chunk = data[i:end]
        ids = [x["sample_id"] for x in chunk]
        require(ids == m["ids"][i:end] and len(ids) == end - i, "order")
        path = folder / "batches" / f"{i:05}.json"
        if not path.exists():
            require(fn is not None, f"Missing {path}")
            raw, ms, peak = fn([public(x, name) for x in chunk])
            part = dict(run=key, ids=ids, raw=raw, ms=ms, peak=peak)
            check_part(part, ids, key)
            dump(path, dict(part, digest=identity(part)))
        q = read(path)
        digest = q.pop("digest")
        require(identity(q) == digest, "corrupt batch")
        check_part(q, ids, key)
        a.extend(record(x, s, q["ms"]) for x, s in zip(chunk, q["raw"], strict=True))
        if end in m["limits"]:
            dest = folder / str(end)
            result = report(dest, m, a)
            print(
                folder.name, result["scope"], end, "of", len(data), "saved", flush=True
            )
    return result


def check_part(q, ids, key):
    require(
        q["ids"] == ids
        and q["run"] == key
        and isinstance(q["raw"], list)
        and len(q["raw"]) == len(ids)
        and all(isinstance(x, str) for x in q["raw"])
        and math.isfinite(q["ms"])
        and q["ms"] >= 0
        and q["peak"] >= 0,
        "cache identity or shape",
    )


def experiment(out, root, name, v, target, frozen, verify_only=False):
    m, data = dataset(name)
    run = dict(
        lock=identity(frozen),
        variant=v,
        dataset=name,
        manifest=C["datasets"][name]["sha256"],
        weights=C["adapters"].get(v, C["revision"]),
    )
    folder = out / name / v
    model = tok = None

    def infer(views):
        nonlocal model, tok
        if model is None:
            tok = tokenizer()
            model = load(v, root)
            generate(model, tok, read(BENCH)[-1:])
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        raw = generate(model, tok, views)
        torch.cuda.synchronize()
        return (
            raw,
            1000 * (time.perf_counter() - start) / len(views),
            torch.cuda.max_memory_allocated(),
        )

    event(
        out,
        action="verify" if verify_only else "start",
        dataset=name,
        variant=v,
        n=target,
    )
    result = process(
        folder,
        m,
        data,
        name,
        target,
        frozen["batch"],
        run,
        None if verify_only else infer,
    )
    event(
        out,
        action="complete",
        dataset=name,
        variant=v,
        n=target,
        scope=result["scope"],
        peak_bytes=torch.cuda.max_memory_allocated() if model is not None else None,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["verify", "cpu", "technical", "benchmark", "run", "audit"]
    )
    parser.add_argument("--phase3", type=Path, default=DRIVE / "ct-sft-phase3")
    parser.add_argument("--out", type=Path, default=DRIVE / "ct-sft-phase4")
    parser.add_argument("--dataset", choices=C["datasets"])
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    root = args.phase3.resolve()
    require(
        not out.is_relative_to(root) and not root.is_relative_to(out),
        "Separate output required",
    )
    out.mkdir(parents=True, exist_ok=True)
    mode = args.mode
    event(out, action=mode, command=sys.argv)
    if mode == "cpu":
        return cpu(out)
    if mode == "verify":
        r = verify(root)
        dump(out / "verified.json", r)
        print(r)
        return
    adapters(root)
    require(read(out / "verified.json")["config"] == PIN, "Verify inputs first")
    s = spec()
    if mode in ["technical", "benchmark"]:
        if (out / "execution_lock.json").exists():
            print("Reusing verified lock", lock(out, s)["batch"])
            return
        tok = tokenizer()
        if mode == "technical":
            from bitsandbytes.functional import quantize_4bit, dequantize_4bit

            q, state = quantize_4bit(
                torch.randn(256, device="cuda", dtype=torch.float16), quant_type="nf4"
            )
            require(torch.isfinite(dequantize_4bit(q, state)).all().item(), "NF4")
            model = load("zero_shot", root)
            print(generate(model, tok, read(checked(BENCH, C["benchmark"]))[-1:]))
            dump(out / "technical.json", s)
            return
        require(read(out / "technical.json") == s, "Run technical first")
        results = {}
        for v in MODELS:
            results[v] = benchmark(v, root, tok, [4, 8])
            release()
            print(
                v,
                {
                    k: {a: b for a, b in item.items() if a != "raw"}
                    for k, item in results[v].items()
                },
                flush=True,
            )
        dump(out / "benchmark.json", results)
        bs = choose(results, s["environment"]["device"]["total_bytes"])
        dump(
            out / "execution_lock.json",
            dict(spec=s, batch=bs, benchmark=sha(out / "benchmark.json")),
        )
        event(out, action="locked", batch=bs)
        return
    frozen = lock(out, s)
    require(
        args.dataset is not None and args.limit is not None, "Choose dataset and limit"
    )
    for v in MODELS if args.model == "all" else [args.model]:
        experiment(out, root, args.dataset, v, args.limit, frozen, mode == "audit")
        release()


if __name__ == "__main__":
    main()
