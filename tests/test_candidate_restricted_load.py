"""Restricted QuickSRNet reader used when weights-only loading cannot read it."""

from collections import defaultdict
import io
import os
import pickle

import pytest

torch = pytest.importorskip("torch")

from isharescreen.enhancement import candidates


class _Optimizer:  # pickled under the official file's optimizer name below
    def __init__(self):
        self.state = defaultdict(dict, {0: {"step": 3}})


_Optimizer.__module__, _Optimizer.__qualname__ = "torch.optim.adam", "Adam"


def _checkpoint(extra):
    buffer = io.BytesIO()
    import torch.optim.adam as adam
    original = adam.Adam
    adam.Adam = _Optimizer  # let pickle resolve the class by its official name
    try:
        torch.save({"state_dict": {"w": torch.ones(2)}, **extra}, buffer)
    finally:
        adam.Adam = original
    buffer.seek(0)
    return buffer


def test_reads_tensors_and_discards_optimizer_state():
    state = candidates._load_quicksrnet_restricted(
        _checkpoint({"optimizer": _Optimizer(), "epoch": 1}))
    assert list(state) == ["state_dict"]
    assert torch.equal(state["state_dict"]["w"], torch.ones(2))


def test_rejects_globals_outside_the_allowlist():
    with pytest.raises(pickle.UnpicklingError, match="disallowed"):
        candidates._load_quicksrnet_restricted(_checkpoint({"x": os.system}))
