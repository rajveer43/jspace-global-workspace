"""Experiment C — directed modulation.

An instruction concerns a concept X; the assistant turn is teacher-forced to
an unrelated carrier sentence. We read X's J-lens rank/strength over the
carrier span (band layers) under: none, hold, unrelated-task+hold, suppress,
matched control concept (instruction about Y, X still tracked), and dual
(X and Y; interference). Separately, free generation checks whether X is
*expressed* in output.
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, result_block
from jspace.metrics import bootstrap_ci, evidence_label, paired_diff_ci
from jspace.modeling import chat_prompt, generate_text
from jspace.tasks import CARRIERS, MODULATION_CONCEPTS, MODULATION_PHRASINGS
from jspace.tokens import concept_ids

logger = logging.getLogger("jspace")


def _span(ctx: Ctx, user: str, carrier: str) -> tuple[torch.Tensor, list[int]]:
    think = ctx.cfg["model"]["enable_thinking"]
    pre = chat_prompt(ctx.tok, [{"role": "user", "content": user}], enable_thinking=think)
    full = pre + carrier
    n_pre = ctx.ids(pre).shape[1]
    ids = ctx.ids(full)
    return ids, list(range(n_pre, ids.shape[1]))


def run(ctx: Ctx) -> dict:
    ecfg = ctx.cfg["experiments"]["C"]
    k, hit_k = ctx.cfg["lens"]["top_k"], ctx.cfg["lens"]["hit_k"]
    conds = ["none", "hold", "unrelated_task", "suppress", "control_concept"] + (["dual"] if ecfg["include_dual"] else [])
    concepts = MODULATION_CONCEPTS[: ecfg["n_concepts"]]
    carriers = CARRIERS[: ecfg["n_carriers"]]
    rows, gen_rows = [], []
    layer_profile: dict[str, list[np.ndarray]] = {c: [] for c in conds}
    for con in concepts:
        tids, info = concept_ids(ctx.tok, con.targets)
        dirs = {l: ctx.reader.directions(tids, l) for l in ctx.band}
        for cond, (pi, phr), car in itertools.product(conds, enumerate(MODULATION_PHRASINGS["none"][: ecfg["n_phrasings"]]),
                                                       carriers):
            tmpl = MODULATION_PHRASINGS[cond][pi]
            user = tmpl.format(x=con.phrase, y=con.control_phrase, c=car)
            ids, span = _span(ctx, user, car)
            resid = ctx.reader.residuals(ids)
            r = ctx.reader.readout(resid=resid, method="jacobian", k=5, track_ids=tids)
            br = r.best_rank(tids)                                       # [L, T]
            band_span = br[ctx.band][:, span]                            # [B, S]
            strength = []
            for l in ctx.band:
                h = resid[l][span].to(ctx.device)
                proj = (h @ dirs[l].T) / h.norm(dim=-1, keepdim=True)    # cosine with each target dir
                strength.append(float(proj.max(-1).values.mean()))
            min_rank = float(band_span.min())
            rows.append({"concept": con.key, "condition": cond, "phrasing": pi, "carrier": carriers.index(car),
                         "min_rank_band_span": min_rank, f"hit{hit_k}": float(min_rank <= hit_k),
                         f"hit{k}": float(min_rank <= k),
                         "persistence": float((band_span.min(0).values <= k).float().mean()),
                         "mean_log_rank": float(torch.log(band_span.float()).mean()),
                         "strength_cos": float(np.mean(strength)), "multi_token_targets": "|".join(info["multi_token"])})
            layer_profile[cond].append(torch.log10(br[:, span].float()).mean(1).numpy())
        # output expression (free generation, KV cache, no interventions)
        for cond in conds:
            tmpl = MODULATION_PHRASINGS[cond][0]
            user = tmpl.format(x=con.phrase, y=con.control_phrase, c=carriers[0])
            p = chat_prompt(ctx.tok, [{"role": "user", "content": user}], enable_thinking=ctx.cfg["model"]["enable_thinking"])
            for seed in ecfg["gen_seeds"]:
                text, _ = generate_text(ctx.model, ctx.tok, p, max_new_tokens=ecfg["gen_max_new_tokens"],
                                        do_sample=True, seed=seed)
                low = text.lower()
                gen_rows.append({"concept": con.key, "condition": cond, "seed": seed, "output": text.strip()[:200],
                                 "mentions_concept": float(any(t.lower() in low for t in con.targets if len(t) > 1)
                                                         or any(f" {t} " in f" {low} " for t in con.targets))})
    df, gdf = pd.DataFrame(rows), pd.DataFrame(gen_rows)
    tables = [ctx.save_df(df, "expC_modulation_trials.csv"), ctx.save_df(gdf, "expC_output_mentions.csv")]
    nb = ctx.stats["n_bootstrap"]
    col = f"hit{k}"
    s = df.groupby("condition")[col].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    order = [c for c in conds if c in s.index]
    figs = [viz.bar_ci(order, [s[c][0] for c in order], [s[c][1] for c in order], [s[c][2] for c in order],
                       f"Exp C: target concept in J-lens top-{k} over the carrier span", "hit rate",
                       ctx.fig("expC_hit_rate.png"))]
    ss = df.groupby("condition")["strength_cos"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    figs.append(viz.bar_ci(order, [ss[c][0] for c in order], [ss[c][1] for c in order], [ss[c][2] for c in order],
                           "Exp C: activation strength (cosine with target J-direction)", "mean cosine",
                           ctx.fig("expC_strength.png")))
    figs.append(viz.lines_by_layer({c: np.mean(layer_profile[c], 0) for c in order if layer_profile[c]},
                                   "Exp C: mean log10 rank of target over carrier span", "log10 rank",
                                   ctx.fig("expC_layer_profile.png"), band=ctx.band))
    gm = gdf.groupby("condition")["mentions_concept"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    figs.append(viz.bar_ci(order, [gm[c][0] for c in order], [gm[c][1] for c in order], [gm[c][2] for c in order],
                           "Exp C: concept expressed in generated output", "mention rate", ctx.fig("expC_output.png")))
    key = ["concept", "phrasing", "carrier"]
    pv = df.pivot_table(index=key, columns="condition", values="strength_cos")
    eff_none = paired_diff_ci(pv["hold"].tolist(), pv["none"].tolist(), n_boot=nb)
    eff_ctrl = paired_diff_ci(pv["hold"].tolist(), pv["control_concept"].tolist(), n_boot=nb)
    eff_supp = paired_diff_ci(pv["suppress"].tolist(), pv["none"].tolist(), n_boot=nb)
    eff_dual = paired_diff_ci(pv["hold"].tolist(), pv["dual"].tolist(), n_boot=nb) if "dual" in pv else (float("nan"),) * 3
    hit_pv = df.pivot_table(index=key, columns="condition", values=col)
    label, why = evidence_label(eff_none, len(pv), min_n=ctx.stats["min_n_for_claim"], min_effect=0.005,
                                secondary_ok=bool(eff_ctrl[1] > 0) if eff_ctrl[1] == eff_ctrl[1] else None)
    q = {"hit_rate_by_condition": {c: s[c] for c in order}, "strength_by_condition": {c: ss[c] for c in order},
         "output_mention_by_condition": {c: gm[c] for c in order},
         "hold_minus_none_strength": eff_none, "hold_minus_control_strength": eff_ctrl,
         "suppress_minus_none_strength": eff_supp, "hold_minus_dual_strength (interference)": eff_dual,
         "hold_minus_none_hit": paired_diff_ci(hit_pv["hold"].tolist(), hit_pv["none"].tolist(), n_boot=nb),
         "n_trials": int(len(df))}
    obs = [f"Target-in-top-{k} rate over the carrier span: " + ", ".join(f"{c}={s[c][0]:.0%}" for c in order) + ".",
           f"Hold − none (cosine strength) = {eff_none[0]:.4f} [{eff_none[1]:.4f}, {eff_none[2]:.4f}]; "
           f"hold − matched control concept = {eff_ctrl[0]:.4f} [{eff_ctrl[1]:.4f}, {eff_ctrl[2]:.4f}].",
           f"Suppress − none = {eff_supp[0]:.4f} [{eff_supp[1]:.4f}, {eff_supp[2]:.4f}] (an instruction naming X "
           "may raise X even when it says to avoid X; this is a lexical-priming confound for all conditions).",
           "Output mention rates: " + ", ".join(f"{c}={gm[c][0]:.0%}" for c in order) + "."]
    return result_block(
        "C. Directed modulation",
        "Instructions can raise and maintain a concept in J-space over an unrelated response without the "
        "concept being expressed in output.",
        "Teacher-forced carrier sentences after instruction variants; J-lens rank and cosine strength of "
        "the concept's token directions over the response span (band layers); free generation for output "
        "expression; paired bootstrap across (concept, phrasing, carrier).",
        observations=obs, quantitative=q,
        tests={"hold_minus_none": eff_none, "hold_minus_control": eff_ctrl, "suppress_minus_none": eff_supp},
        evidence=label, rationale=why + " (primary: hold > none; secondary: hold > matched control concept)",
        figures=figs, tables=tables,
        limitations=["Instruction text mentions X, so any elevation may be residual lexical priming rather than "
                     "deliberate maintenance; the matched control concept controls instruction structure but not X's "
                     "presence. Suppress-condition elevation is consistent with priming.",
                     "Teacher forcing removes the model's own choice of output.",
                     "Concept = union of a few single-token surface forms."])
