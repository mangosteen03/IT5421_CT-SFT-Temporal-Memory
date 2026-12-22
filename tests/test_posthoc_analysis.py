import pytest
from src.posthoc_analysis import (
    normalize,
    measure,
    metrics,
    abstain,
    align,
    paired,
    inputs,
    strict,
    P4,
    SETS,
)

J = '{"selected_memory_ids":["M1"]}'


def sample(i="a", g=("M1",)):
    return dict(
        sample_id=i, gold_evidence_ids=list(g), memories=[dict(id="M1"), dict(id="M2")]
    )


@pytest.mark.parametrize(
    "txt",
    [
        J,
        "  " + J + "  ",
        "```json\n" + J + "\n```",
        " \n``` json \r\n" + J + "\r\n ``` ",
        "```\n" + J + "\n```",
    ],
)
def test_format(txt):
    assert normalize(txt) == J and measure(sample(), normalize(txt))["EM"] == 1


@pytest.mark.parametrize(
    "txt",
    [
        "",
        "```json\n" + J,
        "```json\n{bad}\n```",
        "```\n" + J + "\n```\n```\n" + J + "\n```",
        "why\n```json\n" + J + "\n```",
        "```\n" + J + "\n``` after",
        "```python\n" + J + "\n```",
    ],
)
def test_no_repair(txt):
    assert measure(sample(), normalize(txt))["invalid_json"]


def test_actual_candidate():
    assert measure(sample(), J.replace("M1", "M3"))["invalid_id"]
    assert measure(sample(), J.replace('"M1"', '"M1","M1"'))["error"] == "duplicate_id"


def test_denominators():
    z = sample(g=[])
    empty = '{"selected_memory_ids":[]}'
    a = [measure(z, t) for t in [empty, J, "bad"]] + [measure(sample(), empty)]
    r = abstain(a)
    assert (r["correct"], r["fail"], r["invalid_empty"], r["false"]) == (1, 1, 1, 1)
    assert (
        r["correct_rate"] == 1 / 3
        and r["false_rate"] == 1
        and metrics(a)["missing_rate"] == 1 / 3
    )
    assert abstain(a[-1:])["correct_rate"] is None


def test_cardinality():
    a = measure(sample(g=["M1", "M2"]), J)
    assert (
        a["k"] == 2 and a["missing_ids"] == ["M2"] and a["category"] == "missing_only"
    )
    assert metrics([])["EM"] is None


def test_alignment():
    x, y = sample(), sample("b")
    r, s = [dict(sample_id=t["sample_id"], gold_ids=["M1"]) for t in [x, y]]
    assert align([x, y], [s, r]) == [r, s]
    for a in [[r, r], [r], [r, dict(s, gold_ids=[])]]:
        with pytest.raises(ValueError):
            align([x, y], a)
    with pytest.raises(ValueError):
        align([x, x], [r, s])


def test_paired():
    a = [measure(sample(str(i)), J) for i in range(6)]
    b = [measure(sample(str(i)), J.replace("M1", "M2")) for i in range(6)]
    assert paired(b, a, reps=100)["p"] == 0.03125
    assert paired(a, a, reps=100)["p"] == 1
    with pytest.raises(ValueError):
        paired(a, b[::-1], reps=100)


def test_l2_regression():
    name, n = SETS["L2"]
    xs = inputs(name, n)[:n]
    s, c = [strict(xs, P4 / name / v / str(n)) for v in ["standard", "ct"]]
    assert metrics(s)["EM"] == 0.856 and metrics(c)["EM"] == 0.882
    r = paired(s, c, reps=100)
    assert r["EM_pp"] == pytest.approx(2.60) and r["p"] == pytest.approx(
        0.02208, abs=0.00001
    )
