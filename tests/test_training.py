import json
from copy import deepcopy
from itertools import islice
import pytest
import torch
from src.training import (
    tokenizer,
    conversation,
    format_row,
    collate,
    latest,
    select,
    validation_score,
    evaluate_batches,
    plan,
    cfg,
    order,
    verify_pair,
    frozen,
    guard,
    checkpoint_dir,
    save_step,
    verify_step,
)
from src.validation import rows, visible
from src.prompts import SYSTEM
from src.metrics import KEY


@pytest.fixture(scope="module")
def tok():
    return tokenizer()


@pytest.fixture(scope="module")
def examples():
    out = {}
    for x in rows("data/augmented/common.jsonl"):
        out.setdefault(len(x["gold_evidence_ids"]), x)
        if len(out) == 3:
            break
    return out


@pytest.mark.parametrize("count", [0, 1, 2])
def test_token_alignment(tok, examples, count):
    x = examples[count]
    chat = conversation(x)
    features = format_row(tok, x)
    assert chat[0]["content"] == SYSTEM and json.loads(chat[1]["content"]) == visible(x)
    prefix = tok.apply_chat_template(
        chat[:-1], enable_thinking=False, add_generation_prompt=True
    )
    assert features["input_ids"][: len(prefix)] == prefix
    assert features["labels"][: len(prefix)] == [-100] * len(prefix)
    supervised = features["labels"][len(prefix) :]
    assert supervised == features["input_ids"][len(prefix) :]
    assert (
        supervised[-1] == tok.eos_token_id and supervised.count(tok.eos_token_id) == 1
    )
    assert json.loads(tok.decode(supervised[:-1])) == {KEY: x["gold_evidence_ids"]}
    assert "<think>" not in tok.decode(supervised)
    assert format_row(tok, x, len(features["labels"])) == features
    with pytest.raises(ValueError):
        format_row(tok, x, len(features["labels"]) - 1)


def test_hidden_labels(examples):
    x = examples[1]
    y = dict(x, group_id="hidden", audit={"canary": "hidden"}, gold_evidence_ids=[])
    assert conversation(x)[:2] == conversation(y)[:2]
    assert "hidden" not in str(conversation(y))


@pytest.mark.parametrize("bad", [["M999"], ["M1", "M1"], ["M0"], [3], "M1"])
def test_bad_targets(examples, bad):
    with pytest.raises(ValueError):
        conversation(dict(examples[0], gold_evidence_ids=bad))


def test_masks(examples, tok):
    batch = collate([format_row(tok, x) for x in examples.values()], tok.pad_token_id)
    pad = batch["attention_mask"] == 0
    assert (
        pad.any()
        and (batch["labels"][pad] == -100).all()
        and (batch["input_ids"][pad] == tok.pad_token_id).all()
    )
    mask = batch["labels"] != -100
    assert torch.equal(batch["labels"][mask], batch["input_ids"][mask])


def test_training_budget():
    for v in ["standard", "ct", "paraphrase"]:
        assert plan(cfg(v)) == (16, 375, 750)
    assert order(100, 1, 42) == order(100, 1, 42) != order(100, 0, 42)
    assert sorted(order(100, 1, 42)) == list(range(100))


def test_latest():
    v = dict(
        query="Which team did Alex play for in Jan, 2015?",
        memories=[
            dict(id=f"M{i}", text=text)
            for i, text in enumerate(
                [
                    "Alex plays for X from Jan, 2020 to Feb, 2021.",
                    "Bob plays for Y from Jan, 2014 to Jan, 2017.",
                    "Alex plays for A from Jan, 2010 to Feb, 2010.",
                    "Alex plays for B from Jan, 2010 to Feb, 2016.",
                ],
                1,
            )
        ],
    )
    assert latest(v) == (["M3"], "")
    v["query"] = v["query"].replace("2015", "2009")
    assert latest(v) == ([], "")
    v["query"] = "Using this timeline, which team did Alex play for on Day 4?"
    v["memories"] = [dict(id="M1", text="Alex plays for X from Day 4 onward.")]
    assert latest(v) == (["M1"], "")


def test_validation_policy():
    assert (
        validation_score(1, 0) == 0.5
        and select({750: (0.5, 0.5), 375: (0.25, 0.75)}) == 375
    )
    assert select({375: (0.1, 0.9), 750: (0.8, 0.4)}) == 750
    paths = frozen()
    assert "test" not in paths and "validmem" not in paths


def test_batch_recovery(tmp_path, examples):
    data = list(examples.values())

    def interrupted(xs):
        if len(xs) == 1:
            raise RuntimeError
        return ["bad"] * len(xs)

    with pytest.raises(RuntimeError):
        evaluate_batches(tmp_path, data, 2, "fixed", interrupted)
    seen = []

    def resume(xs):
        seen.extend(xs)
        return [conversation(x)[-1]["content"] for x in xs]

    a = evaluate_batches(tmp_path, data, 2, "fixed", resume)
    assert len(seen) == 1 and a["samples"] == 3 and a["EM"] == pytest.approx(1 / 3)
    assert evaluate_batches(tmp_path, data, 2, "fixed", None) == a
    with pytest.raises(ValueError):
        evaluate_batches(tmp_path, data, 2, "changed", None)
    with pytest.raises(ValueError):
        evaluate_batches(tmp_path, data[::-1], 2, "fixed", None)
    p = tmp_path / "batch-00000.json"
    b = json.loads(p.read_text())
    b["raw"][0] = "tamper"
    p.write_text(json.dumps(b))
    with pytest.raises(ValueError):
        evaluate_batches(tmp_path, data, 2, "fixed", None)


def test_unchanged_set_rejected(examples):
    x = deepcopy(examples[2])
    y = dict(x, gold_evidence_ids=x["gold_evidence_ids"][::-1])
    with pytest.raises(ValueError):
        verify_pair(x, y)


def test_run_guard(tmp_path):
    p = tmp_path / "spec.json"
    guard(p, {"id": "a"})
    guard(p, {"id": "a"})
    with pytest.raises(ValueError):
        guard(p, {"id": "b"})


def test_checkpoint_archive(tmp_path, monkeypatch):
    class Stub:
        def save_pretrained(self, path, **kwargs):
            assert kwargs["save_embedding_layers"] is False
            for f in ("adapter_config.json", "adapter_model.safetensors"):
                (path / f).write_text("fixture")

        def state_dict(self):
            return {"a": torch.tensor(1)}

    monkeypatch.setattr(torch.cuda, "get_rng_state", torch.get_rng_state)
    stub = Stub()
    save_step(tmp_path, 1, stub, stub, stub, stub, "a", [{}])
    path = checkpoint_dir(tmp_path, 1)
    assert torch.load(path / "state.pt", weights_only=True)["step"] == 1
    verify_step(path, "a", 1)
    with pytest.raises(ValueError):
        verify_step(path, "b", 1)
    (path / "state.pt").write_text("corrupt")
    with pytest.raises(ValueError):
        verify_step(path, "a", 1)
