"""Experiment A — discovering the verbalizable space (Jacobian lens vs logit lens)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, result_block
from jspace.metrics import evidence_label, paired_diff_ci
from jspace.readout import auto_band
from jspace.tasks import two_hop_splits
from jspace.tokens import answer_ids, concept_ids

logger = logging.getLogger("jspace")
METHODS = ("jacobian", "logit")


def _per_layer(r, final_top1: torch.Tensor) -> dict[str, np.ndarray]:
    top1 = r.topk_ids[:, :, 0]                                   # [L, T]
    agree = (top1 == final_top1[None]).float().mean(1).numpy()
    persist = np.append((top1[1:] == top1[:-1]).float().mean(1).numpy(), np.nan)
    return {"agree_final": agree, "entropy": r.entropy.mean(1).numpy(), "persistence": persist}


def _cos_offdiag(X: torch.Tensor) -> float:
    Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    S = Xn @ Xn.T
    T = S.shape[0]
    if T < 2:
        return float("nan")
    return float((S.sum() - S.diagonal().sum()) / (T * (T - 1)))


def run(ctx: Ctx, corpus_texts: list[str]) -> dict:
    ecfg = ctx.cfg["experiments"]["A"]
    k, hit_k = ctx.cfg["lens"]["top_k"], ctx.cfg["lens"]["hit_k"]
    L = ctx.reader.n_layers
    items = two_hop_splits(ctx.cfg["seed"])["A"][: ecfg["n_two_hop"]]
    layer_rows, item_rows = [], []
    first = None
    for idx, it in enumerate(items):
        ids = ctx.ids(it.prompt)
        inter = concept_ids(ctx.tok, [it.intermediate])[0]
        ans = answer_ids(ctx.tok, it.prompt, it.answer)
        resid = ctx.reader.residuals(ids)
        rs = {m: ctx.reader.readout(resid=resid, method=m, k=k, track_ids=inter + ans) for m in METHODS}
        final_top1 = rs["jacobian"].topk_ids[-1, :, 0]
        for m, r in rs.items():
            pl = _per_layer(r, final_top1)
            ir = r.best_rank(inter)[:, -1].numpy() if inter else np.full(L, np.nan)
            ar = r.best_rank(ans)[:, -1].numpy() if ans else np.full(L, np.nan)
            cos = [_cos_offdiag(ctx.reader.transport(resid[l].to(ctx.device), l, m)) for l in range(L)]
            for l in range(L):
                layer_rows.append({"source": "two_hop", "item": it.name, "method": m, "layer": l,
                                   "agree_final": pl["agree_final"][l], "entropy": pl["entropy"][l],
                                   "persistence": pl["persistence"][l], "intermediate_rank": ir[l],
                                   "answer_rank": ar[l], "cross_position_cos": cos[l]})
            band_ir = ir[ctx.band]
            item_rows.append({"item": it.name, "method": m, "intermediate": it.intermediate,
                              "intermediate_min_rank_band": float(np.nanmin(band_ir)),
                              f"intermediate_hit{hit_k}_band": float(np.nanmin(band_ir) <= hit_k),
                              f"intermediate_hit{k}_band": float(np.nanmin(band_ir) <= k),
                              "intermediate_layers_in_top20": int(np.nansum(ir[:-1] <= 20)),
                              "answer_min_rank_band": float(np.nanmin(ar[ctx.band])),
                              "model_top1": ctx.decode(final_top1[-1]),
                              "model_correct": bool(ans and int(final_top1[-1]) in ans)})
        if first is None:
            first = (it, ids, rs, inter, ans)
    for t_i, text in enumerate(corpus_texts[: ecfg["n_corpus"]]):
        ids = ctx.ids(text)[:, :48]
        resid = ctx.reader.residuals(ids)
        rs = {m: ctx.reader.readout(resid=resid, method=m, k=k) for m in METHODS}
        final_top1 = rs["jacobian"].topk_ids[-1, :, 0]
        for m, r in rs.items():
            pl = _per_layer(r, final_top1)
            for l in range(L):
                layer_rows.append({"source": "corpus", "item": f"corpus{t_i}", "method": m, "layer": l,
                                   "agree_final": pl["agree_final"][l], "entropy": pl["entropy"][l],
                                   "persistence": pl["persistence"][l],
                                   "cross_position_cos": _cos_offdiag(ctx.reader.transport(resid[l].to(ctx.device), l, m))})
    ldf, idf = pd.DataFrame(layer_rows), pd.DataFrame(item_rows)
    tables = [ctx.save_df(ldf, "expA_layer_metrics.csv"), ctx.save_df(idf, "expA_items.csv")]

    # ---------------------------------------------------------------- band (auto option)
    jl = ldf[(ldf.method == "jacobian") & (ldf.source == "two_hop")]
    hit_curve = jl.groupby("layer")["intermediate_rank"].apply(lambda s: float((s <= k).mean())).reindex(range(L)).values
    auto = auto_band(hit_curve, L)
    band_note = f"paper-fraction band {ctx.band[0]}-{ctx.band[-1]}"
    if ctx.cfg["lens"]["band_mode"] == "auto" and auto:
        ctx.band[:] = auto
        band_note = f"auto band {auto[0]}-{auto[-1]} (from Exp A intermediate hit-rate)"
    ctx.extras["auto_band_suggestion"] = auto

    # ---------------------------------------------------------------- figures
    figs = []
    agg = ldf.groupby(["method", "layer"]).mean(numeric_only=True).reset_index()
    names = {"jacobian": "Jacobian lens", "logit": "Logit lens"}
    for col, ylabel, logy in [("agree_final", "top-1 = final output (fraction)", False),
                              ("entropy", "mean entropy (nats)", False),
                              ("persistence", "top-1 unchanged at next layer", False),
                              ("cross_position_cos", "mean cosine across positions", False)]:
        figs.append(viz.lines_by_layer({names[m]: agg[agg.method == m][col].values for m in METHODS},
                                       f"Exp A: {col.replace('_', ' ')} by layer", ylabel,
                                       ctx.fig(f"expA_{col}.png"), band=ctx.band, logy=logy))
    two = ldf[ldf.source == "two_hop"]
    hit_series = {names[m]: two[two.method == m].groupby("layer")["intermediate_rank"]
                  .apply(lambda s: float((s <= k).mean())).values for m in METHODS}
    figs.append(viz.lines_by_layer(hit_series, f"Exp A: latent intermediate in top-{k} at last position",
                                   "fraction of items", ctx.fig("expA_intermediate_hit.png"), band=ctx.band))
    med = {f"{names[m]} — {what}": two[two.method == m].groupby("layer")[col].median().values
           for m in METHODS for what, col in [("intermediate", "intermediate_rank"), ("answer", "answer_rank")]}
    figs.append(viz.lines_by_layer(med, "Exp A: median rank of intermediate vs answer (last position)",
                                   "rank (log scale)", ctx.fig("expA_rank_trajectories.png"), band=ctx.band, logy=True))
    if first is not None:
        it, ids, rs, inter, ans = first
        P = min(ecfg["max_positions_plot"], ids.shape[1])
        pos = list(range(ids.shape[1] - P, ids.shape[1]))
        xl = [ctx.decode(t) for t in ids[0, pos]]
        for m in METHODS:
            r = rs[m]
            toks = [[ctx.decode(r.topk_ids[l, p, 0]) for p in pos] for l in range(L)]
            vals = r.topk_logprobs[:, pos, 0].numpy()
            figs.append(viz.token_heatmap(toks, vals, xl, list(range(L)),
                                          f"Exp A: {names[m]} top-1 — '{it.name}' (last row = model output)",
                                          ctx.fig(f"expA_heatmap_{m}.png")))

    # ---------------------------------------------------------------- test
    piv = idf.pivot(index="item", columns="method", values=f"intermediate_hit{k}_band")
    eff = paired_diff_ci(piv["jacobian"].tolist(), piv["logit"].tolist(), n_boot=ctx.stats["n_bootstrap"])
    label, why = evidence_label(eff, len(piv), min_n=ctx.stats["min_n_for_claim"], min_effect=0.1)
    q = {"intermediate_hit_rate_band_JL": float(piv["jacobian"].mean()),
         "intermediate_hit_rate_band_LL": float(piv["logit"].mean()),
         "JL_minus_LL": eff, "auto_band_suggestion": auto, "band_used": list(ctx.band),
         "band_note": band_note,
         "model_two_hop_accuracy": float(idf[idf.method == "jacobian"]["model_correct"].mean()),
         "band_top1_equals_output_JL": float(agg[(agg.method == "jacobian") & agg.layer.isin(ctx.band)]["agree_final"].mean()),
         "band_top1_equals_output_LL": float(agg[(agg.method == "logit") & agg.layer.isin(ctx.band)]["agree_final"].mean())}
    obs = [f"Latent intermediate (never in the prompt) reaches lens top-{k} somewhere in the band for "
           f"{q['intermediate_hit_rate_band_JL']:.0%} of items with the Jacobian lens vs "
           f"{q['intermediate_hit_rate_band_LL']:.0%} with the logit lens.",
           f"In the band, the J-lens top-1 equals the model's eventual output token at "
           f"{q['band_top1_equals_output_JL']:.0%} of positions (logit lens: {q['band_top1_equals_output_LL']:.0%}); "
           "the remainder are not next-token predictions.",
           band_note + "."]
    return result_block(
        "A. Verbalizable space (J-lens vs logit lens)",
        "The Jacobian lens exposes coherent intermediate (not-yet-verbalized) concepts in mid layers "
        "more often than the logit lens.",
        "Residuals at every layer/position decoded with J-lens and logit lens; per-layer agreement with "
        "final output, entropy, top-1 persistence, cross-position cosine; latent-intermediate rank on "
        "two-hop prompts (split A).",
        observations=obs, quantitative=q, tests={"JL_minus_LL_intermediate_hit": eff},
        evidence=label, rationale=why, figures=figs, tables=tables,
        limitations=["Token-level readout: a concept counts only via its single-token surface forms.",
                     "Few items; the comparison is about a readout method, not a GWT property.",
                     "Two-hop items were written by hand; model accuracy on them bounds interpretability."])
