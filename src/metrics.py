import json
import pandas as pd

KEY = "selected_memory_ids"


def reject_constant(value):
    raise ValueError(value)


def score(raw, gold, allowed):
    """Strict parsing with zero credit for any malformed response."""
    pred = []
    error = ""
    try:
        pairs = json.loads(
            raw,
            parse_constant=reject_constant,
            object_pairs_hook=lambda items: tuple(items),
        )
        if (
            not isinstance(pairs, tuple)
            or len(pairs) != 1
            or pairs[0][0] != KEY
            or not isinstance(pairs[0][1], list)
        ):
            error = "schema"
        else:
            pred = pairs[0][1]
            if any(not isinstance(i, str) or i not in allowed for i in pred):
                error = "invalid_id"
            elif len(set(pred)) != len(pred):
                error = "duplicate_id"
    except (ValueError, TypeError):
        error = "invalid_json"
    p = set(pred) if not error else set()
    g = set(gold)
    hits = len(p & g)
    both = int(not p and not g and not error)
    return dict(
        raw=raw,
        predicted_ids=pred,
        gold_ids=gold,
        valid=not error,
        error=error,
        EM=int(not error and p == g),
        precision=hits / len(p) if p else both,
        recall=hits / len(g) if g else both,
        F1=2 * hits / (len(g) + len(p)) if g or p else both,
        invalid_json=int(error == "invalid_json"),
        invalid_id=int(error == "invalid_id"),
        invalid_output=int(bool(error)),
        abstention_accuracy=both if not g else None,
        false_abstention=int(not p and not error) if g else None,
    )


def aggregate(records, total):
    """Macro averages including invalid generations."""
    df = pd.DataFrame(records)
    cols = "EM precision recall F1 invalid_json invalid_id invalid_output abstention_accuracy false_abstention latency_ms fallback".split()
    return dict(df[cols].astype(float).mean(), coverage=len(records) / total)
