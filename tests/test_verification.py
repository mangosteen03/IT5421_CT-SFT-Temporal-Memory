import json, subprocess, sys, os
import pytest, torch
from transformers import AutoTokenizer
from src.gpu import suffix, checkpoint, resume, encode
from src.verification import position, load_pilot, manifest
from src.validation import visible
from src.baselines import predict, rank, bm25_scores
from src.metrics import score, aggregate


@pytest.mark.parametrize(
    "method",
    ["recency", "random", "bm25", "bm25_recency", "rule_based", "temporal_only"],
)
def test_empty_and_hidden(method):
    x = load_pilot()[0]
    assert predict(method, {"memories": []}) == ([], "")
    assert predict(method, visible(x)) == predict(
        method,
        visible(
            dict(x, gold_evidence_ids=[], gold_answer=["secret"], relation="secret")
        ),
    )


def test_relevance():
    v = {
        "query": "apple Jan, 2010",
        "memories": [
            dict(id="M1", text="apple from Jan, 2009 to Feb, 2010."),
            dict(id="M2", text="pear from Jan, 2018 to Feb, 2019."),
        ],
    }
    assert all(s > 0 for s in bm25_scores(v))
    assert predict("recency", v)[0] == ["M2"]
    assert predict("rule_based", v)[0] == predict("temporal_only", v)[0] == ["M1"]
    v["query"] = "apple"
    assert predict("bm25_recency", v)[0] == ["M1"]
    assert predict("temporal_only", v) == (["M2"], "unsupported_query")
    assert rank(dict(v, query="unknown")) == []


def test_position():
    assert position(["M1", "M2"], -1) == ["M2"] and position(["M1"], 2) == []


def test_cross_process():
    code = 'from src.validation import normalize;print(normalize("a","train","q",{k:(k,{}) for k in set("abcdef")},["a"],"g")["forward"])'
    assert (
        len(
            {
                subprocess.check_output(
                    [sys.executable, "-c", code], env=dict(os.environ, PYTHONHASHSEED=k)
                )
                for k in ["123", "321"]
            }
        )
        == 1
    )


def test_padding():
    tok = AutoTokenizer.from_pretrained("models/qwen", padding_side="left")
    views = [dict(query="x", memories=[]), dict(query="many words " * 12, memories=[])]
    enc = encode(tok, views)
    assert enc.attention_mask[0, 0] == 0 and enc.attention_mask[1, 0] == 1
    assert "think" in tok.decode(enc.input_ids[0])
    out = torch.cat([enc.input_ids, torch.tensor([[17], [19]])], dim=1)
    assert suffix(out, enc.input_ids).tolist() == [[17], [19]]
    tok.padding_side = "right"
    with pytest.raises(ValueError):
        encode(tok, views)


def test_checkpoint(tmp_path):
    p = tmp_path / "a.jsonl"
    ids = ["a", "b"]
    a = dict(sample_id="a", run_hash="v")
    checkpoint(p, [a], ids, "v")
    assert resume(p, ids, "v") == [a]
    with pytest.raises(ValueError):
        resume(p, ids, "other")
    with pytest.raises(ValueError):
        checkpoint(p, [a, a], ids, "v")
    assert resume(p, ids, "v") == [a]
    checkpoint(p, [a, dict(a, sample_id="b")], ids, "v")
    assert len(resume(p, ids, "v")) == 2


def test_manifest(monkeypatch, tmp_path):
    p = tmp_path / "bad"
    p.write_text('{"ids":[]}')
    monkeypatch.setattr("src.verification.manifest", p)
    with pytest.raises(ValueError):
        load_pilot()


def test_denominator():
    records = [
        dict(score(raw, [], []), fallback=False, latency_ms=0)
        for raw in ['{"selected_memory_ids":[]}', "NaN"]
    ]
    assert records[1]["invalid_json"] == 1
    assert aggregate(records, 2)["EM"] == 0.5
