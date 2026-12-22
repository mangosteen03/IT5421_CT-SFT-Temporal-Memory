"""Regression checks for the T4 run and its failure partition."""

import ast
import inspect
import os
import subprocess
import sys

import pytest

from src import gpu
from src.metrics import score
from src.zero_analysis import classify


def test_t4_does_not_use_emulated_bfloat():
    # Preserve the exact archived gpu.py hash by testing its dtype expression.
    tree = ast.parse(inspect.getsource(gpu.execute))
    expr = next(
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "dtype"
    )
    assert (
        ast.unparse(expr.test)
        == "torch.cuda.is_bf16_supported(including_emulation=False)"
    )
    assert ast.unparse(expr.orelse) == "torch.float16"


def test_colab_text_backend_before_transformers():
    code = """import src.colab
from transformers.utils import is_tf_available, is_flax_available, is_torch_available
assert is_torch_available() and not is_tf_available() and not is_flax_available()
"""
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=dict(os.environ, USE_TORCH="0", USE_FLAX="1", USE_TF="1"),
    )


@pytest.mark.parametrize(
    "chosen,label",
    [
        ([], "False abstention"),
        (["M1"], "Missing only"),
        (["M3"], "Disjoint"),
        (["M1", "M3"], "Partial swap"),
        (["M1", "M2", "M3"], "Extra only"),
        (["M2", "M1"], "Exact"),
    ],
)
def test_partition(chosen, label):
    assert classify(True, set(chosen), {"M1", "M2"}) == label


def test_incomplete_array_is_not_abstention():
    s = score('{"selected_memory_ids":["M1",', ["M1"], ["M1"])
    assert s["invalid_json"] == 1 and s["false_abstention"] == 0
    assert s["abstention_accuracy"] is None
    assert classify(s["valid"], set(), {"M1"}) == "Invalid output"
