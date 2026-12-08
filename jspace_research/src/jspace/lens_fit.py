"""Integration with Anthropic's official ``jlens`` package.

We use the official adapter (:func:`jlens.from_hf`), the official estimator
(:func:`jlens.fitting.fit` / :func:`jlens.fitting.jacobian_for_prompt`), and the
official :class:`jlens.JacobianLens` container unchanged. This module only adds
orchestration around them: per-prompt resumable checkpoints, OOM back-off,
throughput/ETA, convergence and split-half diagnostics, and provenance.

The estimator is NOT modified. ``fit`` is called repeatedly on a growing
prefix of the prompt list with the same checkpoint file; ``fit`` itself skips
prompts that are already in the checkpoint, so each call processes exactly one
new prompt. ``dim_batch`` only trades memory for speed (the estimator is
identical for any ``dim_batch``), so halving it on OOM is safe.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch

from jspace.env import ETA, free_memory, is_oom, mem_str, software_versions

logger = logging.getLogger("jspace")

JLENS_REPO = "https://github.com/anthropics/jacobian-lens"
JLENS_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"


def import_jlens():
    """Import the official package or raise with install instructions."""
    try:
        import jlens  # noqa: F401

        return jlens
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            f"jlens not installed. Run: pip install --no-deps git+{JLENS_REPO}@{JLENS_COMMIT}") from exc


def wrap_model(model, tok):
    """Official HuggingFace adapter. Freezes parameters (grads only w.r.t. activations)."""
    jlens = import_jlens()
    return jlens.from_hf(model, tok)


# --------------------------------------------------------------------------- validation
def validate_adapter(lm, model, tok, prompt: str) -> dict[str, Any]:
    """Check residual capture points, unembedding and gradient flow of the adapter.

    * the adapter's ``layers`` are exactly ``model.model.layers``;
    * ``n_layers`` / ``d_model`` match the config;
    * the recorded output of the last block, passed through ``lm.unembed``,
      reproduces the model's own logits (=> capture point is the residual stream
      *before* the final norm, and ``unembed`` = final norm + lm_head);
    * the hidden state recorded at block ``l`` equals HF's
      ``output_hidden_states[l+1]`` for every layer;
    * gradients of the final residual flow back to layer 0 and are finite.
    """
    jlens = import_jlens()
    res: dict[str, Any] = {}
    assert lm.layers is model.model.layers, "adapter layers are not model.model.layers"
    cfg = model.config
    assert lm.n_layers == cfg.num_hidden_layers == len(model.model.layers)
    assert lm.d_model == cfg.hidden_size
    res["n_layers"], res["d_model"] = lm.n_layers, lm.d_model

    ids = lm.encode(prompt, max_length=64)
    with torch.no_grad(), jlens.ActivationRecorder(lm.layers, at=range(lm.n_layers)) as rec:
        lm.forward(ids)
        acts = {k: v.detach() for k, v in rec.activations.items()}
        hf = model(ids, output_hidden_states=True, use_cache=False)
    lens_final = lm.unembed(acts[lm.n_layers - 1]).float()
    diff = (lens_final - hf.logits.float()).abs().max().item()
    scale = hf.logits.float().abs().max().item()
    res["unembed_max_abs_diff"] = diff
    res["unembed_rel_diff"] = diff / max(scale, 1e-6)
    assert res["unembed_rel_diff"] < 2e-2, f"unembed mismatch {res['unembed_rel_diff']:.3e}"
    # HF hidden_states[0] is the embedding; [l+1] is block l's output, except the
    # last entry which HF stores *after* the final norm.
    hs_diffs = [(acts[l].float() - hf.hidden_states[l + 1].float()).abs().max().item()
                for l in range(lm.n_layers - 1)]
    res["max_hidden_state_diff"] = max(hs_diffs) if hs_diffs else 0.0
    assert res["max_hidden_state_diff"] < 1e-2 * max(1.0, max(a.abs().max().item() for a in acts.values()))

    with torch.enable_grad(), jlens.ActivationRecorder(lm.layers, at=[0, lm.n_layers - 1],
                                                       start_graph_at=0) as rec:
        lm.forward(ids)
        g = torch.autograd.grad(rec.activations[lm.n_layers - 1].float().sum(), rec.activations[0])[0]
    res["grad_norm_layer0"] = float(g.float().norm())
    res["grad_finite"] = bool(torch.isfinite(g).all())
    assert res["grad_finite"] and res["grad_norm_layer0"] > 0, "gradient does not propagate"
    return res


# --------------------------------------------------------------------------- fitting
def memory_estimate_gib(model_info: dict, dim_batch: int, seq_len: int, dtype_bytes: int = 2) -> dict[str, float]:
    """Rough a-priori memory estimate for one fit step (activations of the retained graph)."""
    d, f, L = model_info["hidden_size"], model_info["intermediate_size"], model_info["num_hidden_layers"]
    kv = (model_info.get("num_key_value_heads") or 1) * (model_info.get("head_dim") or d // 16)
    per_tok_layer = (6 * d + 2 * kv + 2 * d + 4 * f) * dtype_bytes  # saved tensors (approx.)
    acts = per_tok_layer * dim_batch * seq_len * L / 2**30
    weights = model_info["n_params"] * dtype_bytes / 2**30
    jac_cpu = (L - 1) * d * d * 4 / 2**30
    return {"weights_gib": weights, "activations_gib": acts, "total_gpu_gib": weights + 2 * acts,
            "jacobian_accumulators_cpu_gib": jac_cpu, "checkpoint_file_gib": jac_cpu}


def fit_lens(lm, prompts: list[str], cfg: dict, *, ckpt_dir: str, device: torch.device,
             progress: bool = True, deadline: float | None = None) -> tuple[Any, list[dict]]:
    """Fit the official Jacobian lens with per-prompt resumable checkpoints.

    Writes ``fit_ckpt.pt`` (official checkpoint format), ``split_half.pt`` (odd/even
    prompt sums, for split-half reliability) and ``fit_log.jsonl`` to ``ckpt_dir``.

    If ``deadline`` (a ``time.time()`` value) would be exceeded by the next
    prompt (based on the median measured prompt time), fitting stops cleanly
    after a checkpoint; ``lens.complete`` is then ``False`` and re-running the
    same call resumes. The prompt set is never silently reduced.

    Returns:
        ``(lens, log_rows)``.
    """
    jlens = import_jlens()
    fcfg = cfg["fit"]
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = os.path.join(ckpt_dir, "fit_ckpt.pt")
    half_path = os.path.join(ckpt_dir, "split_half.pt")
    log_path = os.path.join(ckpt_dir, "fit_log.jsonl")
    meta_path = os.path.join(ckpt_dir, "fit_meta.json")
    meta = {"model_id": cfg["model"]["model_id"], "max_seq_len": fcfg["max_seq_len"],
            "skip_first": fcfg["skip_first"], "prompt_hash": _hash_list(prompts)}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            old = json.load(fh)
        if old != meta:
            # Never silently mix prompts / sequence lengths across runs.
            raise ValueError(f"checkpoint in {ckpt_dir} was made with {old}, now {meta}. "
                             "Delete the checkpoint dir or restore the original config.")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)

    rows: list[dict] = []
    if os.path.exists(log_path):
        with open(log_path) as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    halves = torch.load(half_path, weights_only=True) if os.path.exists(half_path) else None

    state = {"dim_batch": int(fcfg["dim_batch"])}
    prev_mean: dict[int, torch.Tensor] | None = None
    prev_n = 0
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        prev_n = st["n_done"]
        prev_mean = {l: s / max(prev_n, 1) for l, s in st["jacobian_sum"].items()}
        start = st["next_idx"]
        logger.info("resuming lens fit at prompt %d/%d (n_done=%d)", start, len(prompts), prev_n)
        del st
    else:
        start = 0
    if halves is not None and halves.get("next_idx", 0) != start:
        logger.warning("split-half state out of sync with checkpoint; split-half stats reset")
        halves = None

    eta = ETA(len(prompts) - start)
    lens = None
    stopped_early = False
    for k in range(start, len(prompts)):
        if deadline is not None and eta.durations and time.time() + float(np.median(eta.durations[-5:])) > deadline:
            logger.warning("time budget reached after %d/%d prompts; checkpoint saved — re-run to resume", k, len(prompts))
            stopped_early = True
            break
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def _one() -> Any:
            return jlens.fit(lm, prompts[: k + 1], source_layers=fcfg["source_layers"],
                             target_layer=fcfg["target_layer"], dim_batch=state["dim_batch"],
                             max_seq_len=fcfg["max_seq_len"], skip_first=fcfg["skip_first"],
                             checkpoint_path=ckpt, checkpoint_every=None, resume=True)

        while True:
            try:
                lens = _one()
                break
            except BaseException as exc:  # noqa: BLE001
                if not is_oom(exc):
                    raise
                free_memory()
                if state["dim_batch"] <= fcfg["min_dim_batch"]:
                    raise
                state["dim_batch"] = max(fcfg["min_dim_batch"], state["dim_batch"] // 2)
                logger.warning("OOM during fit; retrying prompt %d with dim_batch=%d", k, state["dim_batch"])
        dt = time.perf_counter() - t0
        eta.update(dt)
        n = lens.n_prompts
        mean = lens.jacobians
        row = {"prompt_idx": k, "n_done": n, "seconds": dt, "dim_batch": state["dim_batch"],
               "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None,
               "finite": all(bool(torch.isfinite(J).all()) for J in mean.values())}
        if n > prev_n and prev_mean is not None and prev_n > 0:
            # Per-prompt Jacobian recovered exactly from consecutive running means.
            rel = []
            for l, J in mean.items():
                denom = prev_mean[l].norm().item()
                rel.append((J - prev_mean[l]).norm().item() / max(denom, 1e-12))
            row["max_rel_change"] = float(max(rel))
            row["median_rel_change"] = float(np.median(rel))
        if n > prev_n:
            per_prompt = {l: J * n - (prev_mean[l] * prev_n if prev_mean is not None and prev_n else 0)
                          for l, J in mean.items()}
            row["max_prompt_norm"] = max(P.norm().item() for P in per_prompt.values()) / math.sqrt(lm.d_model)
            if halves is None:
                halves = {"even": {l: torch.zeros_like(J) for l, J in mean.items()},
                          "odd": {l: torch.zeros_like(J) for l, J in mean.items()}, "n_even": 0, "n_odd": 0}
            key = "even" if (n - 1) % 2 == 0 else "odd"
            for l, P in per_prompt.items():
                halves[key][l] += P
            halves["n_" + key] += 1
            del per_prompt
        halves = halves or {}
        halves["next_idx"] = k + 1
        torch.save(halves, half_path + ".tmp")
        os.replace(half_path + ".tmp", half_path)
        prev_mean, prev_n = {l: J.clone() for l, J in mean.items()}, n
        rows.append(row)
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if progress:
            logger.info("fit %d/%d  %.1fs  dim_batch=%d  rel_change=%s  %s  %s", k + 1, len(prompts), dt,
                        state["dim_batch"], f"{row.get('max_rel_change', float('nan')):.2e}",
                        mem_str(device), eta.fmt(k + 1 - start))
    if lens is None:  # nothing new processed: rebuild from checkpoint
        st = torch.load(ckpt, map_location="cpu", weights_only=True)
        lens = jlens.JacobianLens({l: s / st["n_done"] for l, s in st["jacobian_sum"].items()},
                                  n_prompts=st["n_done"], d_model=lm.d_model)
        stopped_early = stopped_early or st["next_idx"] < len(prompts)
    lens.complete = not stopped_early
    return lens, rows


def _hash_list(items: list[str]) -> str:
    import hashlib

    h = hashlib.sha1()
    for s in items:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


# --------------------------------------------------------------------------- diagnostics
@torch.no_grad()
def lens_numerics(lens, ckpt_dir: str | None = None, device: torch.device | None = None) -> list[dict]:
    """Per-layer numerical-stability and structure diagnostics of the fitted ``J_l``.

    Columns: Frobenius norm / sqrt(d), mean diagonal, spectral norm, condition
    number, effective rank (entropy of normalised singular values), finiteness,
    and split-half relative difference (if split-half sums exist).
    """
    dev = device or torch.device("cpu")
    halves = None
    if ckpt_dir and os.path.exists(os.path.join(ckpt_dir, "split_half.pt")):
        halves = torch.load(os.path.join(ckpt_dir, "split_half.pt"), weights_only=True)
        if not halves.get("n_even") or not halves.get("n_odd"):
            halves = None
    rows = []
    for l in lens.source_layers:
        J = lens.jacobians[l].to(dev)
        s = torch.linalg.svdvals(J.float())
        p = s / s.sum()
        row = {"layer": l, "fro_over_sqrt_d": float(J.norm() / math.sqrt(J.shape[0])),
               "diag_mean": float(J.diagonal().mean()), "spectral_norm": float(s[0]),
               "condition_number": float(s[0] / s[-1].clamp_min(1e-12)),
               "effective_rank": float(torch.exp(-(p * torch.log(p.clamp_min(1e-30))).sum())),
               "finite": bool(torch.isfinite(J).all())}
        if halves is not None:
            Je = halves["even"][l].to(dev) / halves["n_even"]
            Jo = halves["odd"][l].to(dev) / halves["n_odd"]
            row["split_half_rel_diff"] = float((Je - Jo).norm() / ((Je.norm() + Jo.norm()) / 2))
            row["split_half_cosine"] = float(torch.nn.functional.cosine_similarity(Je.flatten(), Jo.flatten(), 0))
        rows.append(row)
    return rows


def save_lens_with_config(lens, cfg: dict, model_info: dict, data_prov: dict, fit_rows: list[dict],
                          fit_seconds: float | None = None) -> dict:
    """Save the official lens file and a provenance JSON next to it."""
    dtype = {"float16": torch.float16, "float32": torch.float32}[cfg["fit"]["save_dtype"]]
    lens.save(cfg["paths"]["lens_path"], dtype=dtype)
    meta = {
        "model_id": model_info["model_id"], "model_revision": model_info["revision"],
        "model_commit": model_info.get("commit"), "dataset": data_prov,
        "n_prompts": lens.n_prompts, "sequence_length": cfg["fit"]["max_seq_len"],
        "fitting_parameters": {k: cfg["fit"][k] for k in ("dim_batch", "skip_first", "target_layer",
                                                           "source_layers", "save_dtype")},
        "estimator": "official jlens.fitting.fit (future-token summed cotangent, mean over source positions)",
        "jlens_repo": JLENS_REPO, "jlens_commit": JLENS_COMMIT,
        "dtype_compute": model_info["param_dtypes"], "accumulation_dtype": "float32",
        "software_versions": software_versions(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "fit_seconds_total": fit_seconds if fit_seconds is not None else float(sum(r["seconds"] for r in fit_rows)),
        "peak_gpu_gib": max([r["peak_gib"] or 0 for r in fit_rows], default=None),
    }
    with open(cfg["paths"]["lens_config_path"], "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    return meta


def reload_and_check(cfg: dict, lens) -> dict[str, Any]:
    """Reload the saved lens with the official loader and compare to the in-memory one."""
    jlens = import_jlens()
    re_lens = jlens.JacobianLens.load(cfg["paths"]["lens_path"])
    assert re_lens.source_layers == lens.source_layers and re_lens.d_model == lens.d_model
    max_rel = max(((re_lens.jacobians[l] - lens.jacobians[l]).norm() /
                   lens.jacobians[l].norm().clamp_min(1e-12)).item() for l in lens.source_layers)
    assert max_rel < 5e-3, f"reloaded lens differs (rel {max_rel:.2e}); storage dtype too coarse?"
    return {"reloaded": True, "max_rel_diff_after_reload": max_rel, "n_prompts": re_lens.n_prompts}
