from pathlib import Path
import json
import pytest
from src import evaluation as e


@pytest.mark.parametrize("name,n", [("validmem", 466), ("tempreason", 5384)])
def test_frozen(name, n):
    m, a = e.dataset(name)
    assert len(a) == n
    for x in a:
        v = e.public(dict(x, audit="hidden", gold_evidence_ids=["hidden"]), name)
        assert "hidden" not in json.dumps(v)
        assert ("current_day" in v) == (name == "validmem")
        for item in v["memories"]:
            assert set(item) == (
                {"id", "text", "created_day", "expires_day"}
                if name == "validmem"
                else {"id", "text"}
            )


def test_wrong_dataset():
    _, xs = e.dataset("validmem")
    with pytest.raises(ValueError):
        e.public(xs[0], "tempreason")


@pytest.mark.parametrize("bs", [4, 8])
def test_resume_full(tmp_path, bs):
    m, a = e.dataset("tempreason")
    seen = []

    def generate(batch):
        seen.extend(x["query"] for x in batch)
        return ['{"selected_memory_ids":[]}'] * len(batch), 1, 2

    def interrupted(batch):
        if seen:
            raise RuntimeError
        return generate(batch)

    def run(n, fn=generate, key=1):
        return e.process(tmp_path, m, a, "tempreason", n, bs, {"key": key}, fn)

    with pytest.raises(RuntimeError):
        run(500, interrupted)
    for n in m["limits"]:
        r = run(n)
        assert len(seen) == n and r["full_coverage"] == n / 5384
        assert r["scope"] == ("full" if n == 5384 else "subset")
    assert run(5384, None) == r
    assert seen == [x["query"] for x in a]
    with pytest.raises(ValueError):
        run(500, key=2)
    p = tmp_path / "batches/00000.json"
    q = e.read(p)
    q["raw"][0] = "bad"
    e.dump(p, q)
    with pytest.raises(ValueError):
        run(500)
    q.pop("digest")
    q["ids"].reverse()
    e.dump(p, dict(q, digest=e.identity(q)))
    with pytest.raises(ValueError):
        run(500)


@pytest.mark.parametrize(
    "change", [{"oom": True}, {"peak": 90}, {"samples_s": 1}, {"raw": ["different"]}]
)
def test_benchmark(change):
    x = dict(peak=40, raw=["same"], samples_s=1)
    a = {"4": x, "8": dict(x, samples_s=2)}
    assert e.choose({"ct": a}, 100) == 8
    a["8"].update(change)
    assert e.choose({"ct": a}, 100) == 4


def test_invalid_output():
    _, a = e.dataset("validmem")
    x = next(x for x in a if not x["gold_evidence_ids"])
    assert e.record(x, "bad", 0)["EM"] == 0
    assert e.record(x, '{"selected_memory_ids":[]}', 0)["EM"] == 1


def test_checksum(tmp_path):
    p = tmp_path / "p"
    p.write_text("a")
    h = e.sha(p)
    p.write_text("b")
    with pytest.raises(ValueError):
        e.checked(p, h)


def test_base_no_adapter(monkeypatch):
    import transformers

    class Model:
        is_loaded_in_4bit = True
        config = type("Config", (), {"_commit_hash": e.C["revision"]})

        def modules(self):
            return []

        def eval(self):
            pass

    model = Model()
    monkeypatch.setattr(e.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model
    )
    monkeypatch.setattr(
        transformers.BitsAndBytesConfig, "__init__", lambda self, **k: None
    )
    assert e.load("zero_shot", None) is model
