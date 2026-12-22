import pytest
from src.preprocessing import mapping
from src.validation import external, union
from src.baselines import temporal


def example():
    return dict(
        question="Which team did Alex play for in Jan, 2010?",
        fact_context="Alex plays for A from Jan, 2010 to Jan, 2010.",
        text_answers=dict(text=["A"]),
    )


def test_boundary():
    assert mapping(example())[3:] == (["0"], True)


def test_multi():
    r = example()
    r["fact_context"] += "\n" + r["fact_context"].replace("for A ", "for B ")
    assert mapping(r)[0] == "ambiguous"
    r["text_answers"]["text"].append("B")
    assert mapping(r)[3] == ["0", "1"]


@pytest.mark.parametrize(
    "replacement,status",
    [
        ("Alex plays for AA from Jan, 2010 to Jan, 2010.", "no_matching_evidence"),
        ("Other plays for A from Jan, 2010 to Jan, 2010.", "parse_error"),
        ("Alex plays for A from Jan, 2011 to Jan, 2010.", "parse_error"),
        ("unknown", "parse_error"),
    ],
)
def test_bad(replacement, status):
    assert mapping(dict(example(), fact_context=replacement))[0] == status


def test_union():
    c = dict(
        id="case-secret",
        current_day=1,
        query="q",
        ground_truth=[],
        expired_decoys=["secret"],
        superseded_decoys=["secret"],
        irrelevant_decoys=["other"],
    )
    with pytest.raises(KeyError):
        external(c, {})
    x = external(
        c,
        {
            k: dict(description="text", created_day=0, expires_day=None)
            for k in union(c)
        },
    )
    assert len(x["memories"]) == 2 and not x["gold_evidence_ids"]


@pytest.mark.parametrize("day,expected", [(1, ["M1"]), (2, ["M2"]), (3, [])])
def test_updates(day, expected):
    ms = [
        dict(id="M1", text="A's legal name is B", created_day=1, expires_day=2),
        dict(id="M2", text="A's legal name is now C", created_day=2, expires_day=2),
    ]
    assert temporal(dict(query=f"Day {day}"), ms)[0] == expected


def test_wrong_schema():
    with pytest.raises(KeyError):
        mapping({})


def test_unknown_endpoint():
    assert (
        mapping(
            dict(example(), fact_context="Alex plays for A from Jan, 2010 to unknown.")
        )[0]
        == "parse_error"
    )


def test_explicit_open():
    assert temporal(
        {"query": "Jan, 2011"}, [dict(id="M1", text="Active since Jan, 2010")]
    ) == (["M1"], "")


def test_fallback():
    assert temporal({"query": "Yesterday"}, [dict(id="M1", text="Active")]) == (
        ["M1"],
        "unsupported_query",
    )
