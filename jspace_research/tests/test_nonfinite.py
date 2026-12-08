"""NaN/inf handling: broken numbers must never be scored as hits (regression tests for the rank-1 bug)."""

from __future__ import annotations

import copy
import types

import pytest
import torch

from jspace.experiments.common import Ctx, rank_of
from jspace.readout import LensReader, NonFiniteOutput
from jspace.tokens import concept_ids


def test_rank_of_rejects_nan():
    ok = torch.log_softmax(torch.randn(10), -1)
    assert rank_of(ok, [int(ok.argmax())]) == 1
    with pytest.raises(NonFiniteOutput):
        rank_of(torch.full((10,), float("nan")), [3])      # used to return rank 1
    bad = ok.clone(); bad[2] = float("inf")
    with pytest.raises(NonFiniteOutput):
        rank_of(bad, [3])


def test_ctx_logprobs_rejects_nan_logits():
    class FakeModel:
        def __call__(self, ids, use_cache=False):
            return types.SimpleNamespace(logits=torch.full((1, ids.shape[1], 7), float("nan")))
    ctx = Ctx(FakeModel(), None, None, None, None, {}, torch.device("cpu"), [])
    with pytest.raises(NonFiniteOutput):
        ctx.logprobs(torch.zeros(1, 3, dtype=torch.long))


def test_decode_marks_nonfinite_id(tiny):
    ctx = Ctx(tiny[0], tiny[1], tiny[2], None, None, {}, torch.device("cpu"), [])
    assert ctx.decode(-1) == "<nan>"


def _broken_reader(tiny, tiny_lens, layer):
    r = LensReader(tiny[2], tiny_lens, torch.device("cpu"))
    r.J[layer] = torch.full_like(r.J[layer], float("nan"))
    return r


def test_lens_health_check_reports_bad_layer(tiny, tiny_lens, caplog):
    layer = tiny_lens.source_layers[0]
    assert LensReader(tiny[2], tiny_lens, torch.device("cpu")).bad_layers == {}
    broken = copy.copy(tiny_lens)
    broken.jacobians = {l: (torch.full_like(J, float("inf")) if l == layer else J)
                        for l, J in tiny_lens.jacobians.items()}
    with caplog.at_level("ERROR", logger="jspace"):
        r = LensReader(tiny[2], broken,
                       torch.device("cpu"))
    assert set(r.bad_layers) == {layer} and r.bad_layers[layer] > 0
    assert "non-finite entries" in caplog.text


def test_readout_marks_nonfinite_positions_never_rank_one(tiny, tiny_lens):
    model, tok, lm = tiny
    layer = tiny_lens.source_layers[0]
    r = _broken_reader(tiny, tiny_lens, layer)
    ids = tok("The language spoken in the country is", return_tensors="pt").input_ids
    tid = concept_ids(tok, ["France"])[0]
    out = r.readout(ids, method="jacobian", k=5, track_ids=tid)
    li = out.layers.index(layer)
    assert out.nonfinite[layer] == ids.shape[1]
    assert (out.topk_ids[li] == -1).all()
    assert torch.isnan(out.entropy[li]).all()
    rank = out.tracked[tid[0]][li]
    assert torch.isnan(rank).all() and not (rank <= 20).any()          # NaN is never a hit
    healthy = [i for i, l in enumerate(out.layers) if l != layer and l != r.final_layer]
    assert healthy and torch.isfinite(out.entropy[healthy]).all()
    assert r.nonfinite_seen[layer] == ids.shape[1]


def test_directions_and_topk_raise_on_nonfinite_lens(tiny, tiny_lens):
    layer = tiny_lens.source_layers[0]
    r = _broken_reader(tiny, tiny_lens, layer)
    tid = concept_ids(tiny[1], ["France"])[0][:1]
    with pytest.raises(NonFiniteOutput):
        r.directions(tid, layer)
    with pytest.raises(NonFiniteOutput):
        r.topk_lens_ids(torch.randn(2, r.d_model), layer, 3)
