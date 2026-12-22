"""CUDA-only pilot. Checkpoint a complete manifest prefix after each batch."""

import json, os, re, time, hashlib
from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm
from .verification import load_pilot, digest, manifest, pilot_path
from .baselines import config
from .prompts import messages, SYSTEM
from .validation import visible, rows, write
from .pilot import record
from .metrics import aggregate


def suffix(output, input_ids):
    """Decoder-only continuations begin after the entire padded input."""
    return output[:, input_ids.shape[1] :]


def checkpoint(path, records, ids, identity):
    if (
        len(records) > len(ids)
        or any(
            r["sample_id"] != ids[i] or r["run_hash"] != identity
            for i, r in enumerate(records)
        )
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Duplicate, incompatible or out-of-order prediction")
    if records:
        tmp = path.with_suffix(".tmp")
        write(tmp, records)
        tmp.replace(path)


def resume(path, ids, identity):
    if not path.exists():
        return []
    records = list(rows(path))
    checkpoint(path, records, ids, identity)
    return records


def encode(tok, views):
    if tok.padding_side != "left" or tok.pad_token_id is None:
        raise ValueError("Missing left padding or pad token")
    texts = [
        tok.apply_chat_template(
            messages(v),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for v in views
    ]
    return tok(
        texts,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
        add_special_tokens=False,
        truncation=False,
    )


def execute():
    import torch, transformers

    if not torch.cuda.is_available():
        print("NOT RUN — GPU REQUIRED")
        return
    data = load_pilot()
    ids = [x["sample_id"] for x in data]
    name = config["model_name"]
    rev = config["revision"]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    batch = int(os.getenv("BATCH", config["batch_size"]))
    exp = os.getenv("RUN_ID", "pilot_v11")
    if batch < 1 or not re.fullmatch("[a-zA-Z0-9_-]+", exp):
        raise ValueError("Invalid batch or RUN_ID")
    folder = Path("outputs/predictions") / exp
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "pilot_zero_shot.jsonl"
    from huggingface_hub import hf_hub_download

    for filename, expected in config["tokenizer_hashes"].items():
        if digest(hf_hub_download(name, filename, revision=rev)) != expected:
            raise ValueError("Tokenizer revision mismatch")
    tok = transformers.AutoTokenizer.from_pretrained(
        name, revision=rev, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    spec = dict(
        experiment=exp,
        dataset=digest(pilot_path),
        manifest=digest(manifest),
        model=name,
        revision=rev,
        tokenizer_revision=rev,
        template=tok.chat_template,
        system=SYSTEM,
        source={
            p: digest("src/" + p + ".py")
            for p in ["gpu", "prompts", "validation", "pilot", "metrics"]
        },
        generation=dict(
            max_new_tokens=config["max_new_tokens"],
            do_sample=False,
            num_beams=1,
            pad_token_id=tok.pad_token_id,
        ),
        context=config["context"],
        thinking=False,
        precision=str(dtype),
        batch=batch,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        seed=42,
    )
    encoded = json.dumps(spec, sort_keys=True, indent=2)
    identity = hashlib.sha256(encoded.encode()).hexdigest()
    meta = folder / "configuration.json"
    if meta.exists() and meta.read_text() != encoded:
        raise ValueError("Configuration changed. Choose another RUN_ID.")
    if path.exists() and not meta.exists():
        raise ValueError("Missing run configuration")
    meta.write_text(encoded)
    out = resume(path, ids, identity)
    for x, r in zip(data, out):
        checked = record(
            x, visible(x), "zero_shot", r["raw"], r["latency_ms"], length=r["tokens"]
        )
        if any(checked[k] != r[k] for k in checked):
            raise ValueError("Prediction integrity failure")
    if len(out) < len(data):
        torch.manual_seed(42)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            name, revision=rev, dtype=dtype, device_map={"": "cuda:0"}
        ).eval()
        if model.config._commit_hash != rev:
            raise ValueError("Model revision mismatch")
        torch.cuda.reset_peak_memory_stats()

        @torch.inference_mode()
        def infer(xs):
            vs = list(map(visible, xs))
            torch.cuda.synchronize()
            start = time.perf_counter()
            enc = encode(tok, vs)
            lengths = enc.attention_mask.sum(1).tolist()
            if max(lengths) + config["max_new_tokens"] > min(
                config["context"], model.config.max_position_embeddings
            ):
                raise ValueError("Context overflow. No truncation permitted.")
            enc = enc.to("cuda")
            generated = suffix(
                model.generate(**enc, **spec["generation"]), enc.input_ids
            ).cpu()
            texts = tok.batch_decode(generated, skip_special_tokens=True)
            ms = (time.perf_counter() - start) * 1000 / len(xs)
            recs = []
            for x, v, text, n, row in zip(
                xs, vs, texts, lengths, generated.tolist(), strict=True
            ):
                eos = model.generation_config.eos_token_id
                end = set(eos if isinstance(eos, list) else [eos])
                completion = next(
                    (i + 1 for i, t in enumerate(row) if t in end), len(row)
                )
                recs.append(
                    dict(
                        record(x, v, "zero_shot", text, ms, length=n),
                        completion_tokens=completion,
                        total_tokens=n + completion,
                        run_hash=identity,
                        peak_bytes=torch.cuda.max_memory_allocated(),
                    )
                )
            return recs

        smoke = infer(data[: min(3, batch)])
        print(
            "Smoke results",
            [(r["tokens"], r["raw"], r["error"], r["peak_bytes"]) for r in smoke],
        )
        if os.getenv("SMOKE_ONLY") == "1":
            return
        for i in tqdm(range(len(out), len(data), batch)):
            out.extend(infer(data[i : i + batch]))
            checkpoint(path, out, ids, identity)
    summary = dict(
        aggregate(out, len(data)),
        peak_bytes=max(r["peak_bytes"] for r in out),
        inference_seconds=sum(r["latency_ms"] for r in out) / 1000,
        run_hash=identity,
    )
    pd.DataFrame([summary]).to_csv(folder / "metrics.csv", index=False)
    pd.DataFrame(out).explode("errors").dropna(subset=["errors"])[
        ["sample_id", "errors", "relation", "facts"]
    ].to_csv(folder / "errors.csv", index=False)
    print(summary)
    return out


if __name__ == "__main__":
    execute()
