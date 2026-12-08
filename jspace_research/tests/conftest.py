"""Shared fixtures: a tiny random Qwen3 (same module layout as Qwen3-1.7B) on CPU."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from jspace.config import TINY_MODEL_ID, make_config  # noqa: E402
from jspace.data import FALLBACK_PASSAGES  # noqa: E402


@pytest.fixture(scope="session")
def cfg(tmp_path_factory):
    work = str(tmp_path_factory.mktemp("work"))
    return make_config("smoke_test", {"model": {"model_id": TINY_MODEL_ID}, "paths": {"work_dir": work}})


@pytest.fixture(scope="session")
def tiny(cfg):
    from jspace import modeling
    from jspace.lens_fit import wrap_model

    model, tok, info = modeling.load_model(cfg)
    lm = wrap_model(model, tok)
    return model, tok, lm


@pytest.fixture(scope="session")
def tiny_lens(tiny, cfg):
    import jlens

    model, tok, lm = tiny
    return jlens.fit(lm, FALLBACK_PASSAGES[:2], dim_batch=16, max_seq_len=32, skip_first=4)


@pytest.fixture(scope="session")
def reader(tiny, tiny_lens):
    from jspace.readout import LensReader

    return LensReader(tiny[2], tiny_lens, torch.device("cpu"))
