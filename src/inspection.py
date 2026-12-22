from .validation import rows, union, R, save
import json
import pandas as pd, re, itertools
from collections import Counter
import matplotlib.pyplot as plt
from tokenizers import Tokenizer
from tqdm.auto import tqdm

splits = {"train": "train", "validation": "val", "test": "test"}


def raw(s):
    return rows(f"data/raw/tempreason/{splits[s]}_l2.json")


def tables():
    return [list(rows(f"data/raw/validmem/{f}.jsonl")) for f in ["cases", "memories"]]


def plot(s, title, y="Samples", bar=True):
    """Save a labelled chart and render in Jupyter."""
    fig, ax = plt.subplots(figsize=(8, 4))
    if bar:
        s.plot.bar(
            ax=ax, cmap="viridis" if isinstance(s, pd.DataFrame) else None, rot=40
        )
    else:
        s.plot.hist(ax=ax, bins=40, color="#177975")
    ax.set(title=title, xlabel=getattr(s, "name", None) or title, ylabel=y)
    fig.tight_layout()
    fig.savefig("outputs/figures/" + title.replace(" ", "_") + ".png", dpi=220)
    plt.show()
    plt.close(fig)


def schema(data):
    return {
        k: dict(
            types=sorted({type(r.get(k)).__name__ for r in data}),
            missing=sum(r.get(k) in (None, "") for r in data),
        )
        for k in data[0]
    }


def inspect():
    """Audit official splits without exploratory test analysis."""
    tok = Tokenizer.from_file("models/qwen/tokenizer.json")
    stat = {}
    sets = {}
    records = []
    for s in splits:
        data = list(raw(s))
        ids = [r["id"] for r in data]
        qs = [r["question"] for r in data]
        cs = [r["fact_context"] for r in data]
        groups = ["_".join(i.split("_")[1:3]) for i in ids]
        sets[s] = dict(
            ids=set(ids),
            question=set(qs),
            context=set(cs),
            entity_relation=set(groups),
            near=set(re.sub(r"\w{3}, \d{4}", "#", q.lower()) for q in qs),
        )
        stat[s] = dict(
            size=len(ids),
            schema=schema(data),
            duplicate_ids=len(ids) - len(set(ids)),
            duplicate_samples=len(ids) - len(set(zip(qs, cs))),
        )
        if s == "test":
            continue
        stat[s]["entities"] = Counter(i.split("_")[1] for i in ids)
        for r in tqdm(data):
            c = r["fact_context"]
            facts = c.splitlines()
            dates = re.findall(r" from (\w{3}, \d{4}) to (\w{3}, \d{4})\.\s*$", c, re.M)
            records.append(
                dict(
                    split=s,
                    relation=r["id"].split("_")[2],
                    facts=len(facts),
                    answers=len(r["text_answers"]["text"]),
                    negatives=len(r["neg_answers"]),
                    characters=len(c),
                    tokens=len(tok.encode(c).ids),
                    granularity="month" if len(dates) == len(facts) else "review",
                    query_month=bool(re.search(r"\w{3}, \d{4}\?$", r["question"])),
                    unknown_intervals=len(facts) - len(dates),
                )
            )
        del data
    stat["overlap"] = {
        a + "-" + b: {k: len(sets[a][k] & sets[b][k]) for k in sets[a]}
        for a, b in itertools.combinations(splits, 2)
    }
    frame = pd.DataFrame(records)
    frame.to_csv(R / "inspection.csv", index=False)
    stat["profiles"] = json.loads(frame.groupby("split").describe().T.to_json())
    cases, mem = tables()
    index = {m["mem_id"]: m for m in mem}
    refs = set().union(*map(union, cases))
    vm = pd.DataFrame(
        [
            dict(
                candidates=len(union(c)),
                gold=len(c["ground_truth"]),
                language=c["language"],
                characters=len(t),
                tokens=len(tok.encode(t).ids),
            )
            for c in cases
            for t in ["\n".join(index[k]["description"] for k in sorted(union(c)))]
        ]
    )
    vm.to_csv(R / "external_integrity.csv", index=False)
    stat["external"] = dict(
        cases=len(cases),
        memories=len(mem),
        unique=len(index),
        case_ids=len(set(c["id"] for c in cases)),
        referenced=len(refs),
        unresolved=len(refs - index.keys()),
        empty=int((vm.gold == 0).sum()),
        languages=Counter(vm.language),
        case_schema=schema(cases),
        memory_schema=schema(mem),
        days={
            f: pd.Series([x[f] for x in table]).describe().to_dict()
            for table, f in [
                (cases, "current_day"),
                (mem, "created_day"),
                (mem, "expires_day"),
            ]
        },
    )
    save("dataset_statistics.json", stat)
    print(stat["overlap"], stat["external"], frame.describe())
    plot(pd.Series({s: stat[s]["size"] for s in splits}), "Official splits")
    for k in ["facts", "answers", "characters", "tokens", "granularity", "relation"]:
        plot(
            (
                frame[k]
                if k in ("characters", "tokens", "facts")
                else frame[k].value_counts()
            ),
            "Train and validation " + k,
            bar=k not in ("characters", "tokens", "facts"),
        )
    for k in ["candidates", "gold", "language"]:
        plot(vm[k].value_counts(), "ValidMem " + k)
    plot((vm.gold == 0).value_counts(), "ValidMem empty gold")
