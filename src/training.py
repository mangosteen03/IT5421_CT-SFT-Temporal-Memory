"""Phase 3. Offline preflight and gated single-GPU QLoRA runs."""

import os

os.environ.update(USE_TF="0", USE_TORCH="1", USE_FLAX="0")
import argparse, hashlib, json, math, random, re, shutil, time
from pathlib import Path
from importlib.metadata import version
import torch, yaml
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from .validation import visible, rows, R
from .prompts import messages
from .metrics import KEY, score, aggregate
from .preprocessing import templates
from .phase2_audit import number, read_view
from .phase2 import TOKEN
from .augmentation import require, sha

ORDER = ("standard", "ct", "paraphrase")
PROV = R / "phase2_provenance.json"
LOCK = "7f5ad256110a8e048344e59065bee030e526751b3c231df4a60e33b9d127efa0"
LOCAL = Path("models/qwen")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def read(p):
    return json.loads(Path(p).read_text())


def identity(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cfg(variant="standard"):
    require(variant in ORDER, "Unknown variant")
    configs = [yaml.safe_load(Path(f"configs/{v}_sft.yaml").read_text()) for v in ORDER]
    for name, c in zip(ORDER, configs):
        require(
            c["variant"] == name
            and dict(c, variant=None) == dict(configs[0], variant=None),
            "Unmatched configurations",
        )
    c = configs[ORDER.index(variant)]
    pilot = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    require(
        c["revision"] == pilot["revision"]
        and c["model_name"] == pilot["model_name"]
        and c["seed"] == 42,
        "Model drift",
    )
    return c


def frozen():
    require(sha(PROV) == LOCK, "Phase 2 provenance changed")
    prov = read(PROV)
    paths = {}
    for key, spec in prov["files"].items():
        require(sha(spec["path"]) == spec["sha256"], key)
        paths[key] = Path(spec["path"])
    for name, n in [("original", 5509), ("challenge", 1000)]:
        m = read(paths[f"phase2_{name}_validation_manifest"])
        require(
            m["split"] == "validation"
            and m["checkpoint"] == dict(original=0.5, challenge=0.5, tie="earliest"),
            "Checkpoint policy",
        )
        require(sha(m["file"]) == m["sha256"], "Validation dataset drift")
        paths[name] = Path(m["file"])
        ids = [x["sample_id"] for x in rows(m["file"])]
        require(ids == m["ids"] and len(set(ids)) == n, "Validation manifest order")
    return paths


def tokenizer():
    pilot = yaml.safe_load(Path("configs/pilot.yaml").read_text())
    for file, h in pilot["tokenizer_hashes"].items():
        require(sha(LOCAL / file) == h, "Tokenizer drift")
    tok = AutoTokenizer.from_pretrained(
        LOCAL, local_files_only=True, padding_side="left"
    )
    require(tok.eos_token_id == 151645 and tok.pad_token_id == 151643, "Special tokens")
    return tok


def public(x):
    v = visible(x)
    require(
        set(v) == {"query", "memories"}
        and isinstance(v["query"], str)
        and v["query"]
        and v["memories"],
        "View schema",
    )
    for i, m in enumerate(v["memories"], 1):
        require(
            set(m) == {"text", "id"}
            and isinstance(m["text"], str)
            and m["text"]
            and m["id"] == f"M{i}",
            "Memory schema",
        )
    return v


def conversation(x):
    v = public(x)
    gold = x["gold_evidence_ids"]
    require(
        isinstance(gold, list)
        and all(isinstance(k, str) for k in gold)
        and len(set(gold)) == len(gold)
        and set(gold) <= {m["id"] for m in v["memories"]},
        "Gold schema",
    )
    return messages(v) + [dict(role="assistant", content=json.dumps({KEY: gold}))]


def format_row(tok, x, limit=1024):
    """Mask the full assistant prefix including empty thinking tags. Keep exactly one EOS."""
    chat = conversation(x)
    prefix = tok.apply_chat_template(
        chat[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    full = tok.apply_chat_template(
        chat, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    target = tok.encode(chat[-1]["content"], add_special_tokens=False) + [
        tok.eos_token_id
    ]
    ids = prefix + target
    require(
        full[: len(ids)] == ids and tok.decode(full[len(ids) :]).strip() == "",
        "Token boundary",
    )
    require(len(ids) <= limit, "Sequence overflow; refusing truncation")
    return dict(input_ids=ids, labels=[-100] * len(prefix) + target)


def collate(items, pad):
    """Right pad training sequences. Generation uses left padding separately."""
    width = max(len(x["input_ids"]) for x in items)

    def extend(k, value):
        return torch.tensor(
            [x[k] + [value] * (width - len(x[k])) for x in items], dtype=torch.long
        )

    return dict(
        input_ids=extend("input_ids", pad),
        labels=extend("labels", -100),
        attention_mask=torch.tensor(
            [
                [1] * len(x["input_ids"]) + [0] * (width - len(x["input_ids"]))
                for x in items
            ]
        ),
    )


def latest(v):
    """Exact visible L2 stem and relation match. Ignore end dates, return one latest start."""
    q = re.sub(r"^(?:In this scenario|Using this timeline), ", "", v["query"])
    m = re.fullmatch(rf"(.+) (?:in|on) ({TOKEN})\?", q)
    if not m:
        return [], "unsupported_query"
    stem, clock = m.groups()
    for form, pattern in templates:
        match = re.fullmatch(form.replace("@", "(.+)"), stem[0].upper() + stem[1:])
        if match:
            break
    else:
        return [], "unsupported_relation"
    expr = pattern.replace("#", ".+").replace("@", re.escape(match[1]))
    best = -1
    result = []
    for mem in v["memories"]:
        text = mem["text"]
        update = re.fullmatch(
            rf"Effective ({TOKEN}), (.+)\. This is the sole appointment and replaces all previous appointments to this post\.",
            text,
        )
        normal = re.fullmatch(
            rf"(.+) (?:from|starting) ({TOKEN})(?: to .+| through .+| onward|\. This record expires at the end of .+)\.",
            text,
        )
        if update:
            start, body = update.groups()
        elif normal:
            body, start = normal.groups()
        else:
            return [], "unsupported_fact"
        if re.fullmatch(expr, body) and best < number(start) <= number(clock):
            result = [mem["id"]]
            best = number(start)
    return result, ""


def summarize(records):
    vals = aggregate(records, len(records))
    return {k: float(v) if math.isfinite(v) else None for k, v in vals.items()}


def validation_score(orig, challenge):
    return 0.5 * orig + 0.5 * challenge


def select(scores):
    return min(
        scores, key=lambda epoch: (-validation_score(*scores[epoch]), int(epoch))
    )


def preflight():
    paths = frozen()
    tok = tokenizer()
    c = cfg()
    prov = read(PROV)
    require(
        c["revision"] == prov["config"]["revision"]
        and c["model_name"] == prov["config"]["model"],
        "Model revision",
    )
    result = dict(
        cuda=torch.cuda.is_available(),
        model=c["model_name"],
        revision=c["revision"],
        training={},
        validation={},
        gpu_smoke="NOT RUN",
    )
    common = list(rows(paths["common"]))
    for name in ORDER:
        n = loss = total = maximum = changes = 0
        seen = set()
        for i, x in enumerate(tqdm(rows(paths[name]), total=6000, desc=name)):
            require(
                x["split"] == "train"
                and x["source"] == "tempreason_l2"
                and x["sample_id"] not in seen,
                "Train identity",
            )
            seen.add(x["sample_id"])
            if i < 3000:
                require(x == common[i], "Common prefix")
            elif name == "ct":
                verify_pair(common[i - 3000], x)
                changes += 1
            require(
                read_view(public(x))[0] == set(x["gold_evidence_ids"]), "Label replay"
            )
            seq = format_row(tok, x, c["training"]["max_seq_length"])
            length = len(seq["labels"])
            maximum = max(maximum, length)
            total += length
            loss += sum(k != -100 for k in seq["labels"])
            n += 1
        require(n == 6000 and (name != "ct" or changes == 3000), "Count")
        result["training"][name] = dict(
            rows=n,
            maximum=maximum,
            sequence_tokens=total,
            loss_tokens=loss,
            changed_pairs=changes,
            sha256=sha(paths[name]),
        )
    for name in ("original", "challenge"):
        preds = []
        maximum = 0
        for i, x in enumerate(rows(paths[name])):
            require(
                x["split"] == "validation" and x["source"] == "tempreason_l2",
                "Wrong split",
            )
            if name == "challenge":
                if i % 2:
                    verify_pair(base, x)
                else:
                    base = x
                require(
                    read_view(public(x))[0] == set(x["gold_evidence_ids"]),
                    "Challenge replay",
                )
            v = public(x)
            chat = conversation(x)
            length = len(
                tok.apply_chat_template(
                    chat[:-1],
                    tokenize=True,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
            )
            maximum = max(maximum, length)
            ids, why = latest(v)
            preds.append(
                dict(
                    sample_id=x["sample_id"],
                    fallback=bool(why),
                    reason=why,
                    latency_ms=0,
                    **score(
                        json.dumps({KEY: ids}),
                        x["gold_evidence_ids"],
                        [m["id"] for m in v["memories"]],
                    ),
                )
            )
        metrics = summarize(preds)
        metrics.pop("latency_ms")
        for r in preds:
            r.pop("latency_ms")
        p = Path("outputs/predictions") / f"latest_nonfuture_{name}.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r) + "\n" for r in preds))
        result["validation"][name] = dict(
            rows=len(preds),
            maximum_prompt=maximum,
            sha256=sha(paths[name]),
            correct=sum(r["EM"] for r in preds),
            changed_pairs=len(preds) // 2 if name == "challenge" else 0,
            **metrics,
        )
    dump(R / "phase3_preflight.json", result)
    return result


def verify_pair(a, b):
    require(
        a["pair_id"] == b["pair_id"]
        and set(a["gold_evidence_ids"]) != set(b["gold_evidence_ids"]),
        "Unchanged support",
    )
    require(
        [(f["parent"], f["line"]) for f in a["audit"]["facts"]]
        == [(f["parent"], f["line"]) for f in b["audit"]["facts"]],
        "Identity drift",
    )
    if b["augmentation_type"] == "TQP":
        require(a["query"] != b["query"] and a["memories"] == b["memories"], "TQP")
    else:
        require(
            b["augmentation_type"] == "CCP"
            and a["query"] == b["query"]
            and a["memories"] != b["memories"],
            "CCP",
        )


def hardware():
    if not torch.cuda.is_available():
        return dict(cuda=False, status="NOT RUN — CUDA required")
    return dict(
        cuda=True,
        name=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
        cuda_version=torch.version.cuda,
        total_bytes=torch.cuda.get_device_properties(0).total_memory,
    )


def environment():
    import transformers, peft, accelerate, trl, bitsandbytes
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    from bitsandbytes.optim import PagedAdamW8bit

    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "Select one CUDA GPU",
    )
    return dict(
        device=hardware(),
        versions={
            s: version(s)
            for s in [
                "torch",
                "transformers",
                "peft",
                "trl",
                "accelerate",
                "bitsandbytes",
                "tokenizers",
                "huggingface-hub",
            ]
        },
    )


def run_spec(c, env):
    return dict(
        config={k: v for k, v in c.items() if k != "variant"},
        environment=env,
        provenance=LOCK,
        code={
            k: sha(f"src/{k}.py")
            for k in [
                "training",
                "metrics",
                "prompts",
                "validation",
                "gpu",
                "phase2_audit",
            ]
        },
        pilot=sha("configs/pilot.yaml"),
    )


def guard(path, obj):
    if path.exists():
        require(read(path) == obj, f"Run mismatch at {path}")
    else:
        dump(path, obj)


def load_model(c, adapter=None, trainable=True):
    """Always start with a fresh pinned base. Never merge adapters."""
    import bitsandbytes as bnb
    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training,
        PeftModel,
    )
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    dtype = torch.bfloat16 if hardware()["native_bf16"] else torch.float16
    q = c["quantization"]
    t = c["training"]
    l = c["lora"]
    quant = BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["quant_type"],
        bnb_4bit_use_double_quant=q["double_quantization"],
        bnb_4bit_compute_dtype=dtype,
    )
    base = AutoModelForCausalLM.from_pretrained(
        c["model_name"],
        revision=c["revision"],
        quantization_config=quant,
        device_map={"": 0},
        dtype=dtype,
    )
    require(
        base.config._commit_hash == c["revision"] and base.is_loaded_in_4bit,
        "Wrong base or quantization",
    )
    expected = {k for k, m in base.named_modules() if isinstance(m, bnb.nn.Linear4bit)}
    require(
        len(expected) == base.config.num_hidden_layers * 7,
        "Unexpected Qwen projection count",
    )
    base.config.use_cache = not trainable
    if trainable:
        base = prepare_model_for_kbit_training(
            base,
            use_gradient_checkpointing=t["gradient_checkpointing"],
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if adapter is None:
        model = get_peft_model(
            base,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=l["r"],
                lora_alpha=l["alpha"],
                lora_dropout=l["dropout"],
                target_modules=l["target_modules"],
                bias="none",
            ),
        )
    else:
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
    actual = [
        n
        for n, m in model.named_modules()
        if hasattr(m, "lora_A") and "default" in m.lora_A
    ]
    require(
        len(actual) == len(expected)
        and all(any(n.endswith("." + k) for n in actual) for k in expected),
        "LoRA coverage mismatch",
    )
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if trainable:
        require(names and all("lora_" in n for n in names), "Frozen base violated")
    model.train(trainable)
    info = dict(
        targets=actual,
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        dtype=str(dtype),
        revision=base.config._commit_hash,
    )
    return model, dtype, info


def order(n, epoch, seed):
    indices = list(range(n))
    random.Random(seed + epoch).shuffle(indices)
    return indices


def plan(c):
    t = c["training"]
    effective = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    require(
        6000 % effective == 0
        and t["completion_only_loss"]
        and t["optimizer"] == "paged_adamw_8bit"
        and t["scheduler"] == "cosine",
        "Unsupported configuration",
    )
    return effective, 6000 // effective, 6000 // effective * t["num_train_epochs"]


def checkpoint_dir(folder, step):
    return folder / f"step-{step:04d}"


def save_step(folder, step, model, opt, scheduler, scaler, run_id, history):
    dest = checkpoint_dir(folder, step)
    tmp = dest.with_suffix(".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(tmp, safe_serialization=True, save_embedding_layers=False)
    torch.save(
        dict(
            step=step,
            optimizer=opt.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            cpu=torch.get_rng_state(),
            gpu=torch.cuda.get_rng_state(),
            python=random.getstate(),
        ),
        tmp / "state.pt",
    )
    dump(tmp / "log.json", history)
    dump(
        tmp / "commit.json",
        dict(
            run=run_id,
            step=step,
            files={
                f: sha(tmp / f)
                for f in [
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "state.pt",
                    "log.json",
                ]
            },
        ),
    )
    tmp.rename(dest)


def verify_step(path, run_id, step):
    meta = read(path / "commit.json")
    require(meta["run"] == run_id and meta["step"] == step, "Checkpoint identity")
    for k, h in meta["files"].items():
        require(sha(path / k) == h, "Corrupt checkpoint")
    return meta


def fit(folder, c, paths, tok, run_id, smoke, stop):
    """Run a single variant. Resume only at a committed optimizer boundary."""
    from bitsandbytes.optim import PagedAdamW8bit
    from transformers import set_seed, get_cosine_schedule_with_warmup

    t = c["training"]
    effective, per_epoch, total = plan(c)
    if smoke:
        total = 2
    set_seed(c["seed"])
    torch.cuda.reset_peak_memory_stats()
    step = max(
        [int(p.name[5:]) for p in folder.glob("step-*") if p.name[5:].isdigit()] + [0]
    )
    if step >= stop:
        verify_step(checkpoint_dir(folder, step), run_id, step)
        return
    adapter = checkpoint_dir(folder, step) if step else None
    if adapter:
        verify_step(adapter, run_id, step)
    model, dtype, info = load_model(c, adapter)
    dump(folder / "modules.json", info)
    print(
        "Applied projections",
        len(info["targets"]),
        "Trainable parameters",
        info["trainable"],
        info["dtype"],
        flush=True,
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = PagedAdamW8bit(params, lr=t["learning_rate"], weight_decay=0.0)
    scheduler = get_cosine_schedule_with_warmup(
        opt, 0 if smoke else math.ceil(total * t["warmup_ratio"]), total
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=dtype == torch.float16, init_scale=1024
    )
    history = []
    if adapter:
        state = torch.load(adapter / "state.pt", map_location="cpu", weights_only=True)
        require(state["step"] == step, "Step mismatch")
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        random.setstate(state["python"])
        history = read(adapter / "log.json")
        require(len(history) == step, "Log length")
        print("Resumed", step, flush=True)
    data = list(rows(paths[c["variant"]]))
    batch = t["per_device_train_batch_size"]
    # Include the longest prompt in the smoke memory check.
    if smoke:
        data = sorted(data, key=lambda x: len(json.dumps(public(x))), reverse=True)[
            : 2 * effective
        ]
    for i in tqdm(range(step, stop), desc="Optimizer updates"):
        started = time.perf_counter()
        start = (i % per_epoch) * effective
        idx = order(len(data), i // per_epoch, c["seed"])[start : start + effective]
        features = [format_row(tok, data[j], t["max_seq_length"]) for j in idx]
        nt = sum(sum(k != -100 for k in z["labels"]) for z in features)
        require(len(features) == effective and nt > 0, "Batch shape")
        lr = opt.param_groups[0]["lr"]
        loss_value = 0.0
        opt.zero_grad(set_to_none=True)
        for j in range(0, effective, batch):
            micro = collate(features[j : j + batch], tok.pad_token_id)
            fraction = int((micro["labels"] != -100).sum()) / nt
            with torch.autocast("cuda", dtype=dtype):
                loss = (
                    model(
                        **{k: v.cuda() for k, v in micro.items()}, use_cache=False
                    ).loss
                    * fraction
                )
            require(torch.isfinite(loss).item(), "Non-finite loss")
            scaler.scale(loss).backward()
            loss_value += loss.detach().item()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        require(norm.item() > 0, "Missing gradient")
        probe = (
            next(
                p
                for p in params
                if p.grad is not None and p.grad.abs().max().item() > 0
            )
            if smoke
            else None
        )
        before = probe.detach().clone() if smoke else None
        scaler.step(opt)
        scaler.update()
        scheduler.step()
        torch.cuda.synchronize()
        if smoke:
            require(
                not torch.equal(before, probe), "Optimizer failed to change adapter"
            )
        row = dict(
            step=i + 1,
            loss=loss_value,
            lr=lr,
            grad_norm=norm.item(),
            seconds=time.perf_counter() - started,
            peak_bytes=torch.cuda.max_memory_allocated(),
            supervised_tokens=nt,
        )
        history.append(row)
        dump(folder / "training_log.json", history)
        if (i + 1) % t["save_steps"] == 0 or (i + 1) % per_epoch == 0 or i + 1 == stop:
            save_step(folder, i + 1, model, opt, scheduler, scaler, run_id, history)


def predict_batch(model, tok, xs, c):
    from .gpu import encode, suffix

    v = c["validation"]
    with torch.inference_mode():
        enc = encode(tok, [public(x) for x in xs])
        require(
            enc.input_ids.shape[1] + v["max_new_tokens"]
            <= model.config.max_position_embeddings,
            "Validation overflow",
        )
        enc = enc.to("cuda")
        result = model.generate(
            **enc,
            do_sample=v["do_sample"],
            num_beams=v["num_beams"],
            max_new_tokens=v["max_new_tokens"],
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
        return tok.batch_decode(
            suffix(result, enc.input_ids).cpu(), skip_special_tokens=True
        )


def evaluate_batches(folder, data, bs, run_id, generate):
    """Atomic batch files. Validate IDs, identity and raw text on every replay."""
    folder.mkdir(parents=True, exist_ok=True)
    guard(
        folder / "identity.json",
        dict(run=run_id, batch_size=bs, ids=[x["sample_id"] for x in data]),
    )
    results = []
    for i in tqdm(range(0, len(data), bs), desc=folder.name):
        xs = data[i : i + bs]
        p = folder / f"batch-{i:05d}.json"
        if p.exists():
            part = read(p)
            require(
                part["run"] == run_id
                and part["ids"] == [x["sample_id"] for x in xs]
                and identity(part["raw"]) == part["digest"],
                "Invalid cached batch",
            )
        else:
            start = time.perf_counter()
            raw = generate(xs)
            require(
                len(raw) == len(xs) and all(isinstance(s, str) for s in raw),
                "Generation count",
            )
            part = dict(
                run=run_id,
                ids=[x["sample_id"] for x in xs],
                raw=raw,
                digest=identity(raw),
                latency_ms=1000 * (time.perf_counter() - start) / len(xs),
            )
            dump(p, part)
        for x, s in zip(xs, part["raw"], strict=True):
            results.append(
                dict(
                    sample_id=x["sample_id"],
                    latency_ms=part["latency_ms"],
                    fallback=False,
                    **score(
                        s, x["gold_evidence_ids"], [m["id"] for m in x["memories"]]
                    ),
                )
            )
    require(
        len(results) == len(data) == len({x["sample_id"] for x in results}),
        "Invalid validation denominator",
    )
    out = folder / "predictions.jsonl"
    tmp = out.with_suffix(".partial")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    tmp.replace(out)
    metrics = summarize(results)
    metrics.update(correct=sum(r["EM"] for r in results), samples=len(data))
    dump(folder / "metrics.json", metrics)
    return metrics


def release():
    import gc

    gc.collect()
    torch.cuda.empty_cache()


def validate_epoch(folder, c, paths, tok, step, run_id, smoke=False):
    adapter = checkpoint_dir(folder, step)
    meta = verify_step(adapter, run_id, step)
    model, dtype, info = load_model(c, adapter, False)
    torch.cuda.reset_peak_memory_stats()
    out = folder / f"validation-{step}"
    scores = {}
    for name in ("original", "challenge"):
        xs = list(rows(paths[name]))
        if smoke:
            xs = xs[:5]
        rid = identity([meta, name, sha(paths[name])])
        scores[name] = evaluate_batches(
            out / name,
            xs,
            c["validation"]["batch_size"],
            rid,
            lambda batch: predict_batch(model, tok, batch, c),
        )
        if smoke:
            print(name, read(out / name / "batch-00000.json")["raw"])
            require(
                scores[name]["invalid_output"] < 1,
                "No valid generated JSON in smoke split",
            )
    result = dict(
        scores=scores,
        step=step,
        run=run_id,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )
    if not smoke:
        result["S_val"] = validation_score(
            scores["original"]["EM"], scores["challenge"]["EM"]
        )
    dump(out / "summary.json", result)
    return result


def execute(mode, variant, root, confirmed=False):
    if not hardware()["cuda"]:
        print("NOT RUN — CUDA required")
        return
    c = cfg(variant)
    paths = frozen()
    tok = tokenizer()
    spec = run_spec(c, environment())
    smoke = mode == "smoke"
    require(mode in ("smoke", "main"), "Mode")
    if smoke:
        require(variant == "standard", "Use the isolated standard smoke subset")
    else:
        require(
            confirmed
            and read(root / "smoke" / "passed.json")["spec"] == identity(spec),
            "Smoke confirmation required",
        )
        for previous in ORDER[: ORDER.index(variant)]:
            require(
                read(root / previous / "selected.json")["spec"] == identity(spec),
                "Complete earlier variant first",
            )
        guard(root / "locked.json", spec)
    folder = root / ("smoke" if smoke else variant)
    run = dict(spec=spec, mode=mode, variant=variant, source=sha(paths[variant]))
    guard(folder / "run.json", run)
    run_id = identity(run)
    _, per_epoch, total = plan(c)
    if smoke:
        for stop in [1, 2]:
            fit(folder, c, paths, tok, run_id, True, stop)
            release()
        result = validate_epoch(folder, c, paths, tok, 2, run_id, True)
        dump(
            folder / "passed.json", dict(spec=identity(spec), run=run_id, result=result)
        )
        print("GPU SMOKE TEST PASSED")
        return
    scores = {}
    for step in range(per_epoch, total + 1, per_epoch):
        fit(folder, c, paths, tok, run_id, False, step)
        release()
        result = validate_epoch(folder, c, paths, tok, step, run_id)
        release()
        scores[step] = tuple(
            result["scores"][k]["EM"] for k in ("original", "challenge")
        )
    best = select(scores)
    source = checkpoint_dir(folder, best)
    verify_step(source, run_id, best)
    dest = folder / "best_adapter"
    dest.mkdir(exist_ok=True)
    for k in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(source / k, dest / k)
        require(sha(dest / k) == sha(source / k), "Export mismatch")
    dump(
        folder / "selected.json",
        dict(
            run=run_id,
            spec=identity(spec),
            step=best,
            epoch=best // per_epoch,
            S_val=validation_score(*scores[best]),
            scores=scores,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["verify", "smoke", "main"])
    parser.add_argument("--variant", choices=ORDER, default="standard")
    parser.add_argument("--root", type=Path, default=Path("outputs/phase3"))
    parser.add_argument("--confirm-smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "verify":
        print(preflight())
    else:
        execute(args.mode, args.variant, args.root, args.confirm_smoke)
