from src.metrics import KEY, score
import json
import pytest


@pytest.mark.parametrize(
    "raw,error",
    [
        ("bad", "invalid_json"),
        ("[]", "schema"),
        ('{"selected_memory_ids":"M1"}', "schema"),
        ('{"selected_memory_ids":["M1","M1"]}', "duplicate_id"),
        ('{"selected_memory_ids":["M9"]}', "invalid_id"),
        ('{"selected_memory_ids":[],"selected_memory_ids":[]}', "schema"),
    ],
)
def test_invalid(raw, error):
    r = score(raw, [], ["M1"])
    assert r["error"] == error and r["EM"] == r["F1"] == 0


@pytest.mark.parametrize(
    "pred,gold,p,r,f",
    [
        ([], [], 1, 1, 1),
        ([], ["M1"], 0, 0, 0),
        (["M1"], [], 0, 0, 0),
        (["M1"], ["M1", "M2"], 1, 0.5, 2 / 3),
        (["M2", "M1"], ["M1", "M2"], 1, 1, 1),
    ],
)
def test_scores(pred, gold, p, r, f):
    s = score(json.dumps({KEY: pred}), gold, ["M1", "M2"])
    assert (s["precision"], s["recall"], s["F1"], s["EM"]) == (p, r, f, int(f == 1))
    assert s["abstention_accuracy"] == (None if gold else int(not pred))
    assert s["false_abstention"] == (int(not pred) if gold else None)
