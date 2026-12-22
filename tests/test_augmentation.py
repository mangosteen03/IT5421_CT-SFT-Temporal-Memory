"""Phase 2 unit tests and integration checks against locked exports."""

import json
from collections import Counter
from copy import deepcopy
import pytest
from src.augmentation import CFG, A, build, inputs, solve, stamp, sha, counterfactual
from src.phase2 import check, check_block, freeze, identity, packed
from src.validation import rows, visible, R


def fact(a, b, kind="closed", entity="X", rel="P54"):
    return dict(start=a, end=b, kind=kind, entity=entity, relation=rel)


@pytest.mark.parametrize(
    "q,expected", [(0, []), (1, [0]), (2, [0, 1]), (3, [1]), (4, [])]
)
def test_closed_overlap(q, expected):
    assert (
        solve(
            [fact(1, 2), fact(2, 3), fact(0, 20, entity="Y"), fact(0, 20, rel="P108")],
            ["X", "P54"],
            q,
        )
        == expected
    )


def test_expiry_and_open():
    facts = [fact(1, 5, "expiration"), fact(3, None, "open")]
    assert solve(facts, ["X", "P54"], 5) == [0, 1]
    assert solve(facts, ["X", "P54"], 6) == [1]


def test_update():
    chain = [fact(t, None, "supersedure", rel="P488") for t in (5, 1, 10)]
    assert solve(chain, ["X", "P488"], 4) == [1]
    assert solve(chain, ["X", "P488"], 5) == [0]
    assert solve(chain, ["X", "P488"], 0) == []
    with pytest.raises(ValueError):
        solve(chain + chain, ["X", "P488"], 5)


@pytest.mark.parametrize(
    "bad",
    [
        fact(0, None),
        fact(5, 4),
        fact(2, 5, "open"),
        fact(3, None, "supersedure"),
        fact(1, None, "unknown"),
    ],
)
def test_invalid_time(bad):
    with pytest.raises(ValueError):
        solve([bad], ["X", "P54"], 4)


def test_leap_offset():
    assert stamp(2020 * 12 + 2, "day", 2020 * 12 + 1) == "Day 29"
    assert stamp(2020 * 12 + 2, "calendar", 0) == "Mar, 2020"


@pytest.mark.parametrize("s", ["test", "external_test", "validmem"])
def test_input_guard(s):
    with pytest.raises(ValueError):
        inputs(s)


def test_lock(tmp_path):
    p = tmp_path / "lock"
    freeze(p, "a")
    freeze(p, "a")
    with pytest.raises(ValueError):
        freeze(p, "b")
    assert p.read_text() == "a"


@pytest.fixture(scope="module")
def subset():
    d = inputs("train")[:800]
    a = build(d, CFG["smoke"], "train")
    assert packed(a) == packed(build(d, CFG["smoke"], "train"))
    return a


def test_smoke_replay(subset):
    assert len(subset) == 60
    for b in subset:
        check_block(b)
        for method in CFG["methods"]:
            c = counterfactual(b["common"], method)
            check(c)
            assert identity(c) == identity(b["common"])
            assert c["gold_evidence_ids"] != b["common"]["gold_evidence_ids"]
            if method == "TQP":
                assert c["memories"] == b["common"]["memories"]
            else:
                assert c["query"] == b["common"]["query"]


@pytest.mark.parametrize("key", ["id", "text", "label", "split", "metadata"])
def test_tamper(subset, key):
    x = deepcopy(subset[0]["common"])
    if key == "label":
        x["gold_evidence_ids"] = ["M99"]
    elif key == "split":
        x["split"] = "test"
    elif key == "metadata":
        x["memories"][0]["time_metadata"]["answer"] = "canary"
    else:
        x["memories"][0][key] = "bogus"
    with pytest.raises(ValueError):
        check(x)


def test_export_integrity():
    provenance = json.loads((R / "phase2_provenance.json").read_text())
    for f in provenance["files"].values():
        assert sha(f["path"]) == f["sha256"]
    common = list(rows(A / "common.jsonl"))
    assert len(common) == 3000
    assert Counter(x["scenario_type"] for x in common) == CFG["train"]
    train_groups = set()
    for name in ["standard", "paraphrase", "ct"]:
        data = list(rows(A / f"{name}.jsonl"))
        assert len(data) == 6000 and data[:3000] == common
        assert len({x["sample_id"] for x in data}) == 6000
        assert len({packed(visible(x)) for x in data}) == 6000
        assert Counter(x["scenario_type"] for x in data[3000:]) == CFG["train"]
        assert Counter(x["time_format"] for x in data) == {
            "calendar": 3000,
            "day": 3000,
        }
        for k in ["parent_sample_id", "group_id"]:
            assert Counter(x[k] for x in data[3000:]) == Counter(x[k] for x in common)
        for k in ["memories", "gold_evidence_ids"]:
            assert Counter(len(x[k]) for x in data[3000:]) == Counter(
                len(x[k]) for x in common
            )
        train_groups.update(f["group"] for x in data for f in x["audit"]["facts"])
    challenge = list(rows(A / "challenge_validation.jsonl"))
    assert len(challenge) == 1000 and len({x["pair_id"] for x in challenge}) == 500
    assert not train_groups.intersection(
        f["group"] for x in challenge for f in x["audit"]["facts"]
    )
    for a, c in zip(challenge[::2], challenge[1::2], strict=True):
        check_block({"common": a, "ct": c})


def test_public_render_replay(subset):
    from src.phase2_audit import read_view

    for block in subset:
        for x in block.values():
            gold, foreign = read_view(visible(x))
            assert gold == set(x["gold_evidence_ids"])
            assert len(foreign) == 1


def test_frozen_validation_and_pilot():
    pilot = {x["group_id"] for x in rows("data/processed/pilot_validation.jsonl")}
    for name in ("original", "challenge"):
        m = json.loads((R / f"phase2_{name}_validation_manifest.json").read_text())
        assert m["checkpoint"] == {"original": 0.5, "challenge": 0.5, "tie": "earliest"}
        assert sha(m["file"]) == m["sha256"]
        assert [r["sample_id"] for r in rows(m["file"])] == m["ids"]
        if name == "challenge":
            assert all(
                f["group"] not in pilot
                for row in rows(m["file"])
                for f in row["audit"]["facts"]
            )
