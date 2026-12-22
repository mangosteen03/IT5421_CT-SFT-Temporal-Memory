from src.validation import R, D, rows, visible, normalize
import json
from src.prompts import messages
import pytest


def test_order():
    pool = {str(i): ("text", {}) for i in range(9)}

    def make(pool, gold):
        return normalize("sid", "train", "q", pool, gold, "group", "hidden")

    a = make(pool, ["1"])
    b = make(dict(reversed(pool.items())), ["2"])
    assert visible(a) == visible(b) and a["forward"] == b["forward"]
    assert "hidden" not in str(messages(visible(a)))
    assert a["reverse"][a["gold_evidence_ids"][0]] == "1"
    with pytest.raises(ValueError):
        make(pool, [])


def test_split():
    groups = set()
    for s in ["train", "validation", "test"]:
        current = set()
        for x in rows(D / f"tempreason_{s}.jsonl"):
            assert (
                x["source"] == "tempreason_l2"
                and x["split"] == s
                and x["gold_evidence_ids"]
            )
            current.add(x["group_id"])
        assert not groups & current
        groups.update(current)


def test_allowlist():
    for x in rows(D / "validmem_external_test.jsonl"):
        v = visible(x)
        body = json.dumps(messages(v))
        assert set(v) == {"query", "current_day", "memories"}
        assert all(
            set(m) == {"id", "text", "created_day", "expires_day"}
            for m in v["memories"]
        )
        assert not any(
            k in body
            for k in list(x["forward"])
            + [
                x["sample_id"],
                "ground_truth",
                "supersedes",
                "conflict_entity",
                "expected_answer",
            ]
        )


def test_manifest():
    records = list(rows(D / "pilot_validation.jsonl"))
    assert [r["sample_id"] for r in records] == json.loads(
        (R / "pilot_sample_manifest.json").read_text()
    )["ids"]
    for r in records:
        assert r["split"] == "validation"
        assert len(visible(r)["memories"]) == len(r["forward"])
        body = json.dumps(messages(visible(r)))
        assert r["sample_id"] not in body
        assert all(
            k not in body
            for k in (
                "neg_answers",
                "gold_answer",
                "gold_evidence_ids",
                "boundary_label",
            )
        )
