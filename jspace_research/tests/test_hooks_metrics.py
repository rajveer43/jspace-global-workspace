"""Activation recording, intervention hooks, metrics and token utilities."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import jlens
from jspace import interventions as iv
from jspace import metrics
from jspace.hooks import ComponentRecorder, intervene
from jspace.tokens import answer_first_token, concept_ids, match_word, normalize_word


def _ids(tok, text="The old painting hung crookedly on the wall ."):
    return tok(text, return_tensors="pt").input_ids


# --------------------------------------------------------------------------- recording
def test_component_recorder_decomposition(tiny):
    model, tok, lm = tiny
    ids = _ids(tok)
    with torch.no_grad(), ComponentRecorder(model, [1, 2]) as rec:
        out = model(ids, output_hidden_states=True)
    for l in (1, 2):
        assert torch.allclose(rec.heads[l].sum(0), rec.attn[l], atol=1e-5), "heads must sum to attn output"
        assert torch.allclose(rec.resid[l], out.hidden_states[l + 1][0].float(), atol=1e-5)
        # residual update = attention + MLP
        assert torch.allclose(rec.resid[l] - out.hidden_states[l][0].float(), rec.attn[l] + rec.mlp[l], atol=1e-4)


# --------------------------------------------------------------------------- interventions
def _resid(lm, ids, layer):
    with torch.no_grad(), jlens.ActivationRecorder(lm.layers, at=[layer]) as rec:
        lm.forward(ids)
        return rec.activations[layer][0].float()


def test_identity_edit_and_cleanup(tiny):
    model, tok, lm = tiny
    ids = _ids(tok)
    base = model(ids).logits
    before = [len(b._forward_hooks) for b in lm.layers]
    with intervene(lm.layers, {1: lambda l, h, p: h}):
        same = model(ids).logits
    assert torch.allclose(base, same)
    assert [len(b._forward_hooks) for b in lm.layers] == before, "hooks must be removed"


def test_project_out_and_positions(tiny):
    model, tok, lm = tiny
    ids = _ids(tok)
    d = lm.d_model
    V = torch.randn(3, d)
    clean = _resid(lm, ids, 1)
    with intervene(lm.layers, {1: iv.project_out({1: V})}, positions=[2, -1]):
        edited = _resid(lm, ids, 1)
    Q = iv.orthonormal(V)
    assert (edited[[2, -1]] @ Q).abs().max() < 1e-4
    untouched = [i for i in range(ids.shape[1]) if i not in (2, ids.shape[1] - 1)]
    assert torch.allclose(edited[untouched], clean[untouched])


def test_matched_norm_removes_same_norm(tiny):
    model, tok, lm = tiny
    ids = _ids(tok)
    V = torch.randn(2, lm.d_model)
    clean = _resid(lm, ids, 2)
    with intervene(lm.layers, {2: iv.matched_norm_for({2: V}, seed=0)}):
        edited = _resid(lm, ids, 2)
    Q = iv.orthonormal(V)
    want = ((clean @ Q) @ Q.T).norm(dim=-1)
    assert torch.allclose((clean - edited).norm(dim=-1), want, atol=1e-4)


def test_swap_coordinates_swaps():
    d = 16
    vs, vt = torch.randn(d), torch.randn(d)
    h = 2.0 * vs + 0.5 * vt + torch.randn(d) * 0.01
    fn = iv.swap_coordinates({0: vs}, {0: vt}, alpha=1.0, clean={0: h[None]})
    out = fn(0, h[None], torch.tensor([0]))[0]
    V = torch.stack([vs, vt], 1)
    c_in, c_out = torch.linalg.pinv(V) @ h, torch.linalg.pinv(V) @ out
    assert torch.allclose(c_out, c_in.flip(0), atol=1e-4)
    P = V @ torch.linalg.pinv(V)
    assert torch.allclose((torch.eye(d) - P) @ out, (torch.eye(d) - P) @ h, atol=1e-4)


def test_swap_coordinates_is_idempotent_and_scaled():
    """Clamped: applying the edit again (as at every layer of a band) changes nothing, even for alpha=2."""
    d = 16
    vs, vt = torch.randn(d), torch.randn(d)
    clean = (2.0 * vs + 0.5 * vt)[None]
    fn = iv.swap_coordinates({0: vs}, {0: vt}, alpha=2.0, clean={0: clean})
    pos = torch.tensor([0])
    once = fn(0, clean, pos)
    twice = fn(0, once, pos)
    assert torch.allclose(once, twice, atol=1e-4)
    V = torch.stack([vs, vt], 1)
    c = torch.linalg.pinv(V) @ once[0]
    assert torch.allclose(c, 2.0 * torch.tensor([0.5, 2.0]), atol=1e-4)      # alpha * swapped clean coordinates


def test_swap_coordinates_requires_clean_and_checks_shape():
    vs, vt = torch.randn(8), torch.randn(8)
    with pytest.raises(TypeError):
        iv.swap_coordinates({0: vs}, {0: vt}, 1.0)                           # clean is keyword-only and required
    fn = iv.swap_coordinates({0: vs}, {0: vt}, 1.0, clean={0: torch.randn(3, 8)})
    with pytest.raises(ValueError):
        fn(0, torch.randn(2, 8), torch.tensor([0, 1, 2]))


def test_old_cumulative_swap_overflows_fp16():
    """Documents the failure mode of the previous implementation: recomputing coordinates from the already
    edited stream at every layer multiplies them by alpha each time (2**16 > FP16 max)."""
    d = 16
    vs, vt = torch.randn(d), torch.randn(d)
    V = torch.stack([vs, vt], 1)
    Vp = torch.linalg.pinv(V)
    h = (1000.0 * vs + 800.0 * vt).half()
    for _ in range(16):
        c = h.float() @ Vp.T
        h = (h.float() + (2.0 * c.flip(-1) - c) @ V.T).half()
    assert not torch.isfinite(h).all()
    clean = {0: (1000.0 * vs + 800.0 * vt)[None]}
    fn = iv.swap_coordinates({0: vs}, {0: vt}, alpha=2.0, clean=clean)
    h = clean[0].half()
    for _ in range(16):
        h = fn(0, h.float(), torch.tensor([0])).half()
    assert torch.isfinite(h).all()


def test_clamped_swap_through_model_hooks_is_stable(reader, tiny):
    """End to end on the tiny model: swapping at every layer with alpha=2 yields finite logits and the
    edited residual at each layer carries exactly alpha * swapped clean coordinates."""
    model, tok, lm = tiny
    ids = _ids(tok)
    layers = list(range(lm.n_layers - 1))
    tid_s = concept_ids(tok, ["France"])[0][:1]
    tid_t = concept_ids(tok, ["Japan"])[0][:1]
    src = {l: reader.directions(tid_s, l)[0] for l in layers}
    tgt = {l: reader.directions(tid_t, l)[0] for l in layers}
    clean = {l: _resid(lm, ids, l) for l in layers}
    edits = {l: iv.swap_coordinates(src, tgt, 2.0, clean=clean) for l in layers}
    with intervene(lm.layers, edits):
        assert torch.isfinite(model(ids, use_cache=False).logits).all()
        edited = {l: _resid(lm, ids, l) for l in layers}
    for l in layers:
        V = torch.stack([src[l], tgt[l]], 1)
        want = 2.0 * (clean[l] @ torch.linalg.pinv(V).T).flip(-1)
        got = edited[l] @ torch.linalg.pinv(V).T
        assert torch.allclose(got, want, atol=1e-3, rtol=1e-3)


def test_replace_component():
    d, r = 12, 3
    Q = iv.orthonormal(torch.randn(r, d))
    h = torch.randn(4, d)
    c = torch.randn(r)
    out = iv.replace_component({0: Q}, {0: c})(0, h, torch.arange(4))
    assert torch.allclose(out @ Q, c.expand(4, -1), atol=1e-5)


def test_jspace_topk_ablation_modes(reader, tiny):
    model, tok, lm = tiny
    ids = _ids(tok)
    l = reader.lens.source_layers[1]
    h = _resid(lm, ids, l)
    pos = torch.arange(h.shape[0])
    a = iv.jspace_topk_ablation(reader, 4, [], "jspace")(l, h, pos)
    ids_top = reader.topk_lens_ids(h, l, 4)
    for t in range(h.shape[0]):
        Q = iv.orthonormal(reader.directions(ids_top[t].tolist(), l))
        assert (a[t] @ Q).abs().max() < 1e-3
    m = iv.jspace_topk_ablation(reader, 4, [], "matched_norm")(l, h, pos)
    assert torch.allclose((h - m).norm(dim=-1), (h - a).norm(dim=-1), atol=1e-3)
    prot = ids_top[:, 0].tolist()
    assert not set(reader.topk_lens_ids(h, l, 4, exclude=prot).flatten().tolist()) & set(prot)


# --------------------------------------------------------------------------- metrics
def test_ranking_metrics():
    ranked = ["paris", "france", "london", "city"]
    assert metrics.precision_at_k(ranked, ["paris", "france"], 2) == 1.0
    assert metrics.recall_at_k(ranked, ["paris", "rome"], 4) == 0.5
    assert metrics.overlap(["paris", "rome"], ranked) == 0.5
    assert metrics.jaccard(["a1b2", "xyz"], ["a1b2"]) == pytest.approx(0.5)
    assert metrics.rank_agreement(["a", "b", "c"], ["a", "b", "c"]) == pytest.approx(1.0)


def test_stats_and_labels():
    est, lo, hi = metrics.bootstrap_ci([1.0] * 10, n_boot=100)
    assert est == lo == hi == 1.0
    assert metrics.paired_diff_ci([1, 2, 3], [0, 1, 2], n_boot=100)[0] == pytest.approx(1.0)
    assert metrics.evidence_label((0.5, 0.3, 0.7), 30, min_n=20, min_effect=0.2)[0] == "Supported"
    assert metrics.evidence_label((0.1, 0.05, 0.2), 30, min_n=20, min_effect=0.2)[0] == "Partially supported"
    assert metrics.evidence_label((0.1, -0.1, 0.3), 30, min_n=20, min_effect=0.2)[0] == "Not supported"
    assert metrics.evidence_label((0.5, 0.3, 0.7), 5, min_n=20, min_effect=0.2)[0] == "Inconclusive"
    assert metrics.evidence_label((0.5, 0.3, 0.7), 30, min_n=20, min_effect=0.2, secondary_ok=False)[0] == "Partially supported"
    assert np.isnan(metrics.sign_test_p([1, 1], [1, 1]))


def test_cka_kl_pr():
    X = torch.randn(50, 8)
    assert metrics.linear_cka(X, X) == pytest.approx(1.0, abs=1e-5)
    assert metrics.linear_cka(X, 3 * X @ torch.linalg.qr(torch.randn(8, 8))[0]) == pytest.approx(1.0, abs=1e-4)
    lp = torch.log_softmax(torch.randn(10), -1)
    assert metrics.kl_div(lp, lp) == pytest.approx(0.0, abs=1e-6)
    assert metrics.participation_ratio([1, 1, 1, 1]) == pytest.approx(4.0)
    assert metrics.participation_ratio([1, 0, 0]) == pytest.approx(1.0)


# --------------------------------------------------------------------------- tokens
def test_token_utils(tiny):
    tok = tiny[1]
    assert normalize_word("ĠParis,") == "paris"
    assert match_word("french", "fren") and not match_word("fr", "french")
    ids, info = concept_ids(tok, ["France"])
    assert ids and not info["multi_token"]
    a = answer_first_token(tok, "The capital of France is", "Paris")
    assert tok.decode([a]).strip() == "Paris"
