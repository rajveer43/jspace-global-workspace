"""Adapter, Jacobian fitting and Jacobian application tests (tiny Qwen3, CPU)."""

from __future__ import annotations

import copy
import json
import os

import pytest
import torch

import jlens
from jspace import lens_fit, modeling
from jspace.data import FALLBACK_PASSAGES


# --------------------------------------------------------------------------- adapter
def test_adapter_layout_and_validation(tiny):
    model, tok, lm = tiny
    assert lm.layers is model.model.layers
    assert lm.n_layers == model.config.num_hidden_layers and lm.d_model == model.config.hidden_size
    assert all(not p.requires_grad for p in model.parameters()), "adapter must freeze params"
    res = lens_fit.validate_adapter(lm, model, tok, FALLBACK_PASSAGES[0])
    assert res["unembed_rel_diff"] < 1e-5
    assert res["max_hidden_state_diff"] < 1e-5
    assert res["grad_finite"] and res["grad_norm_layer0"] > 0


def test_verify_model_rejects_quantization(tiny, cfg):
    model = tiny[0]
    assert modeling.verify_model(model, cfg)
    model.config.quantization_config = {"load_in_4bit": True}
    try:
        with pytest.raises(AssertionError):
            modeling.verify_model(model, cfg)
    finally:
        del model.config.quantization_config


# --------------------------------------------------------------------------- estimator
def _exact_estimator(lm, ids: torch.Tensor, src: int, skip_first: int) -> torch.Tensor:
    """Reference: sum over valid target positions, mean over valid source positions,
    computed with torch.autograd.functional.jacobian (no batching tricks)."""
    T = ids.shape[1]
    valid = list(range(skip_first, T - 1))
    with torch.no_grad(), jlens.ActivationRecorder(lm.layers, at=[src]) as rec:
        lm.forward(ids)
        h0 = rec.activations[src].detach().clone()

    def f(x):
        handle = lm.layers[src].register_forward_hook(lambda m, i, o: x)
        try:
            with jlens.ActivationRecorder(lm.layers, at=[lm.n_layers - 1]) as r2:
                lm.forward(ids)
                return r2.activations[lm.n_layers - 1][0, valid].sum(0)     # [d]
        finally:
            handle.remove()

    Jfull = torch.autograd.functional.jacobian(f, h0)   # [d, 1, T, d]
    return Jfull[:, 0, valid, :].mean(1)                # [d_out, d_in]


def test_official_estimator_matches_exact_jacobian(tiny):
    model, tok, lm = tiny
    m64 = copy.deepcopy(model).double()
    lm64 = jlens.from_hf(m64, tok)
    prompt = FALLBACK_PASSAGES[3]
    ids = lm64.encode(prompt, max_length=24)
    for src in (0, 2):
        J, seq_len, n_valid = jlens.jacobian_for_prompt(lm64, prompt, [src], dim_batch=8, max_seq_len=24, skip_first=4)
        ref = _exact_estimator(lm64, ids, src, 4).float()
        rel = (J[src] - ref).norm() / ref.norm()
        assert rel < 1e-5, f"layer {src}: rel err {rel:.2e}"


def test_fit_lens_resume_equals_single_call(tiny, cfg, tmp_path):
    model, tok, lm = tiny
    prompts = FALLBACK_PASSAGES[:3]
    c = copy.deepcopy(cfg)
    c["fit"].update({"max_seq_len": 32, "dim_batch": 16, "skip_first": 4})
    ck = str(tmp_path / "ck")
    lens_a, rows = lens_fit.fit_lens(lm, prompts[:2], c, ckpt_dir=ck, device=torch.device("cpu"), progress=False)
    # simulated interruption: the next call must resume, not restart
    with pytest.raises(ValueError):
        lens_fit.fit_lens(lm, prompts, c, ckpt_dir=ck, device=torch.device("cpu"), progress=False)  # prompt list changed
    os.remove(os.path.join(ck, "fit_meta.json"))
    lens_b, rows_b = lens_fit.fit_lens(lm, prompts, c, ckpt_dir=ck, device=torch.device("cpu"), progress=False)
    assert len(rows_b) == 3 and lens_b.n_prompts == 3
    ref = jlens.fit(lm, prompts, dim_batch=7, max_seq_len=32, skip_first=4)  # different dim_batch: same estimator
    for l in ref.source_layers:
        assert torch.allclose(lens_b.jacobians[l], ref.jacobians[l], rtol=1e-4, atol=1e-5)
    num = lens_fit.lens_numerics(lens_b, ck)
    assert all(r["finite"] for r in num) and "split_half_rel_diff" in num[0]


def test_save_reload(tiny_lens, cfg):
    meta = lens_fit.save_lens_with_config(tiny_lens, cfg, {"model_id": "x", "revision": "y", "param_dtypes": ["f32"]},
                                          {"source": "test"}, [{"seconds": 1.0, "peak_gib": None}])
    assert os.path.exists(cfg["paths"]["lens_path"])
    with open(cfg["paths"]["lens_config_path"]) as fh:
        js = json.load(fh)
    for key in ("model_id", "model_revision", "dataset", "n_prompts", "sequence_length", "fitting_parameters",
                "software_versions", "timestamp_utc"):
        assert key in js
    assert lens_fit.reload_and_check(cfg, tiny_lens)["max_rel_diff_after_reload"] < 5e-3


# --------------------------------------------------------------------------- application
def test_reader_matches_official_apply(tiny, tiny_lens, reader):
    model, tok, lm = tiny
    prompt = "The capital of France is"
    for use_j, method in ((True, "jacobian"), (False, "logit")):
        lens_logits, model_logits, ids = tiny_lens.apply(lm, prompt, use_jacobian=use_j)
        r = reader.readout(ids, method=method, k=5)
        for i, l in enumerate(tiny_lens.source_layers):
            ref = torch.log_softmax(lens_logits[l], -1)
            assert torch.equal(r.topk_ids[l], ref.topk(5).indices)
            assert torch.allclose(r.topk_logprobs[l], ref.topk(5).values, atol=1e-4)
        assert torch.equal(r.topk_ids[-1], torch.log_softmax(model_logits, -1).topk(5).indices)


def test_unembed_matches_official(tiny, reader):
    x = torch.randn(5, tiny[2].d_model) * 50
    assert torch.allclose(reader.unembed(x), tiny[2].unembed(x).float(), atol=1e-4)


def test_direction_inner_product_orders_lens_logits(reader):
    h = torch.randn(3, reader.d_model)
    l = reader.lens.source_layers[1]
    logits = reader.lens_logits(h, l)
    ids = list(range(50))
    V = reader.directions(ids, l, normalize=False)              # [50, d]
    x = reader.transport(h, l)
    rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + reader.eps)
    assert torch.allclose(logits[:, ids], (h @ V.T) / rms, atol=1e-3)


def test_tracked_ranks(reader, tiny):
    ids = tiny[1]("The capital of France is", return_tensors="pt").input_ids
    r = reader.readout(ids, k=3, track_ids=[5, 9])
    top1 = r.topk_ids[:, :, 0]
    r2 = reader.readout(ids, k=3, track_ids=top1[0, 0:1].tolist())
    assert r2.tracked[int(top1[0, 0])][0, 0] == 1
    assert (r.tracked[5] >= 1).all()
