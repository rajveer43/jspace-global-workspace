"""Experiment D — internal reasoning.

D1 emergence: does a latent intermediate (absent from the prompt) appear in
J-space before the answer is produced? Compared against a chance baseline of
matched control words.
D2 chain-of-thought lead: during step-by-step generation, does the
intermediate appear in J-space at least one token *before* the position
that emits it?
D3 causal: ablate the intermediate's J-directions across the band (all
positions) and compare with random-direction, matched-norm and unrelated
direction controls; plus top-k J-space ablation and an intermediate swap.
A performance drop indicates causal involvement in computation, nothing more.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, rank_of, result_block
from jspace.interventions import (jspace_topk_ablation, matched_norm_for, project_out, random_unit,
                                  swap_coordinates)
from jspace.metrics import bootstrap_ci, evidence_label, kl_div, paired_diff_ci
from jspace.modeling import chat_prompt, generate_text
from jspace.readout import NonFiniteOutput
from jspace.tasks import (LOGIC_ITEMS, PLANNING_ITEMS, UNRELATED_CONCEPTS, ReasoningItem, arithmetic_items,
                          two_hop_as_reasoning, two_hop_splits)
from jspace.tokens import answer_ids, concept_ids, single_token_ids

logger = logging.getLogger("jspace")
CONTROL_WORDS = ["Canada", "Mexico", "Spain", "piano", "river", "winter", "orange", "doctor", "horse",
                 "silver", "garden", "window", "pencil", "bridge", "castle", "coffee"]


def items_for(ctx: Ctx, key: str = "D", seed_offset: int = 0) -> list[ReasoningItem]:
    e = ctx.cfg["experiments"][key]
    s = ctx.cfg["seed"] + seed_offset
    return (two_hop_as_reasoning(two_hop_splits(ctx.cfg["seed"])[key][: e["n_two_hop"]])
            + arithmetic_items(e["n_arith"], s) + LOGIC_ITEMS[: e["n_logic"]] + PLANNING_ITEMS[: e["n_planning"]])


def _interm_ids(ctx: Ctx, it: ReasoningItem) -> list[int]:
    return concept_ids(ctx.tok, [it.intermediate])[0]


def condition_edits(ctx: Ctx, it: ReasoningItem, inter: list[int], clean_lp: torch.Tensor, seed: int,
                    clean_resid: dict[int, torch.Tensor]) -> dict[str, dict | None]:
    band, d = ctx.band, ctx.reader.d_model
    k = ctx.cfg["experiments"]["D"]["topk_ablation_k"]
    dirs = {l: ctx.reader.directions(inter, l) for l in band}
    g = torch.Generator().manual_seed(seed)
    rnd = {l: random_unit(d, len(inter), g, ctx.device) for l in band}
    unrel_word = UNRELATED_CONCEPTS[seed % len(UNRELATED_CONCEPTS)]
    unrel = concept_ids(ctx.tok, [unrel_word])[0][:len(inter)] or concept_ids(ctx.tok, ["table"])[0]
    udirs = {l: ctx.reader.directions(unrel, l) for l in band}
    protected = clean_lp.topk(10).indices.tolist()
    out: dict[str, dict | None] = {
        "baseline": None,
        "ablate_intermediate_J": {l: project_out(dirs) for l in band},
        "random_direction": {l: project_out(rnd) for l in band},
        "matched_norm": {l: matched_norm_for(dirs, seed) for l in band},
        "unrelated_J_direction": {l: project_out(udirs) for l in band},
        "ablate_intermediate_logitlens": {l: project_out({m: ctx.reader.directions(inter, m, "logit") for m in band})
                                          for l in band},
        "jspace_topk": {l: jspace_topk_ablation(ctx.reader, k, protected, "jspace", seed) for l in band},
        "topk_random_subspace": {l: jspace_topk_ablation(ctx.reader, k, protected, "random_subspace", seed) for l in band},
        "topk_matched_norm": {l: jspace_topk_ablation(ctx.reader, k, protected, "matched_norm", seed) for l in band},
    }
    if it.swap_to:
        sid = concept_ids(ctx.tok, [it.swap_to])[0]
        if sid:
            src = {l: ctx.reader.directions(inter[:1], l)[0] for l in band}
            tgt = {l: ctx.reader.directions(sid[:1], l)[0] for l in band}
            out["swap_intermediate"] = {l: swap_coordinates(src, tgt, 1.0, clean=clean_resid) for l in band}
    return out


def run(ctx: Ctx) -> dict:
    ecfg = ctx.cfg["experiments"]["D"]
    k, hit_k = ctx.cfg["lens"]["top_k"], ctx.cfg["lens"]["hit_k"]
    items = items_for(ctx)
    rng = random.Random(ctx.cfg["seed"])
    emerg, causal, cot = [], [], []
    for n, it in enumerate(items):
        inter = _interm_ids(ctx, it)
        if not inter:
            logger.warning("no token for intermediate %r; skipping", it.intermediate)
            continue
        ids = ctx.ids(it.prompt)
        ans = answer_ids(ctx.tok, it.prompt, it.answer)
        clean = ctx.logprobs(ids)
        base_top = int(clean.argmax())
        # ---------------- D1 emergence
        ctrl_words = [w for w in CONTROL_WORDS if w.lower() not in it.prompt.lower() and w != it.intermediate]
        ctrl = [single_token_ids(ctx.tok, w)[:1] for w in rng.sample(ctrl_words, min(8, len(ctrl_words)))]
        ctrl = [c for c in ctrl if c]
        track = inter + ans + [c[0] for c in ctrl]
        T = ids.shape[1]
        for method in ("jacobian", "logit"):
            r = ctx.reader.readout(ids, method=method, k=5, track_ids=track)
            last = list(range(max(0, T - 3), T))
            ir = r.best_rank(inter, layers=ctx.band, positions=last)
            ar = r.best_rank(ans, layers=ctx.band, positions=[T - 1]) if ans else None
            crs = [float(r.best_rank(c, layers=ctx.band, positions=last).min()) for c in ctrl]
            full_i = r.best_rank(inter)[:, -1]
            full_a = r.best_rank(ans)[:, -1] if ans else None
            first_i = next((l for l in range(ctx.reader.n_layers) if full_i[l] <= k), None)
            first_a = next((l for l in range(ctx.reader.n_layers) if full_a is not None and full_a[l] <= k), None)
            emerg.append({"item": n, "kind": it.kind, "latent": it.latent_intermediate, "method": method,
                          "intermediate": it.intermediate, "inter_min_rank": float(ir.min()),
                          f"inter_hit{k}": float(ir.min() <= k),
                          f"control_hit{k}": float(np.mean([c <= k for c in crs])) if crs else float("nan"),
                          "answer_min_rank": float(ar.min()) if ar is not None else float("nan"),
                          "first_layer_inter": first_i, "first_layer_answer": first_a,
                          "baseline_correct": float(base_top in ans)})
        # ---------------- D3 causal
        clean_resid = ctx.clean_residuals(ids, ctx.band)
        for cname, edits in condition_edits(ctx, it, inter, clean, ctx.cfg["seed"] + n, clean_resid).items():
            try:
                lp = clean if edits is None else ctx.logprobs(ids, edits)
            except NonFiniteOutput:              # never score a broken forward pass
                causal.append({"item": n, "kind": it.kind, "condition": cname, "finite": 0.0,
                               "baseline_correct": float(base_top in ans), "correct": float("nan"),
                               "answer_logprob": float("nan"), "consistent": float("nan"),
                               "kl_from_baseline": float("nan"), "top1": "<non-finite>",
                               "swap_success": float("nan"), "swap_answer_rank": float("nan")})
                continue
            row = {"item": n, "kind": it.kind, "condition": cname, "finite": 1.0, "baseline_correct": float(base_top in ans),
                   "correct": float(int(lp.argmax()) in ans),
                   "answer_logprob": float(torch.logsumexp(lp[ans], 0)) if ans else float("nan"),
                   "consistent": float(int(lp.argmax()) == base_top), "kl_from_baseline": kl_div(clean, lp),
                   "top1": ctx.decode(int(lp.argmax()))}
            if cname == "swap_intermediate":
                sa = answer_ids(ctx.tok, it.prompt, it.swap_answer)
                row["swap_success"] = float(int(lp.argmax()) in sa) if sa else float("nan")
                row["swap_answer_rank"] = rank_of(lp, sa) if sa else float("nan")
            causal.append(row)
    # ---------------- D2 CoT lead time
    latent = [it for it in items if it.latent_intermediate and it.question][: ecfg["n_cot"]]
    for n, it in enumerate(latent):
        inter = _interm_ids(ctx, it)
        p = chat_prompt(ctx.tok, [{"role": "user", "content": it.question + " Think step by step briefly, then give the answer."}],
                        enable_thinking=ctx.cfg["model"]["enable_thinking"])
        n_prompt = ctx.ids(p).shape[1]
        text, full = generate_text(ctx.model, ctx.tok, p, max_new_tokens=ecfg["cot_max_new_tokens"])
        full = full.unsqueeze(0)
        gen_ids = full[0, n_prompt:].tolist()
        emit = next((n_prompt + i for i, t in enumerate(gen_ids)
                     if t in inter or it.intermediate.lower() in ctx.decode(t).lower().strip() and len(ctx.decode(t).strip()) > 1), None)
        r = ctx.reader.readout(full, method="jacobian", k=5, track_ids=inter)
        br = r.best_rank(inter, layers=ctx.band).min(0).values             # per position
        upto = (emit - 1) if emit is not None else full.shape[1]
        first_hit = next((p_ for p_ in range(n_prompt - 1, upto) if br[p_] <= hit_k), None)
        cot.append({"item": it.kind + str(n), "intermediate": it.intermediate, "generated": text.strip()[:300],
                    "emitted_at": emit, "first_jspace_hit": first_hit,
                    "lead_tokens": (emit - 1 - first_hit) if (emit is not None and first_hit is not None) else None,
                    "early_hit": float(emit is not None and first_hit is not None and emit - 1 - first_hit >= 1)})
    edf, cdf, tdf = pd.DataFrame(emerg), pd.DataFrame(causal), pd.DataFrame(cot)
    tables = [ctx.save_df(edf, "expD_emergence.csv"), ctx.save_df(cdf, "expD_interventions.csv"),
              ctx.save_df(tdf, "expD_cot_lead.csv")]
    return summarize(ctx, edf, cdf, tdf, tables)


def summarize(ctx: Ctx, edf, cdf, tdf, tables) -> dict:
    k = ctx.cfg["lens"]["top_k"]
    nb = ctx.stats["n_bootstrap"]
    figs = []
    lat = edf[edf.latent & (edf.method == "jacobian")]
    lat_ll = edf[edf.latent & (edf.method == "logit")]
    d1 = paired_diff_ci(lat[f"inter_hit{k}"].tolist(), lat[f"control_hit{k}"].tolist(), n_boot=nb)
    cond_order = ["baseline", "ablate_intermediate_J", "ablate_intermediate_logitlens", "random_direction",
                  "matched_norm", "unrelated_J_direction", "jspace_topk", "topk_random_subspace", "topk_matched_norm"]
    cond_order = [c for c in cond_order if c in set(cdf.condition)]
    s = cdf.groupby("condition")["answer_logprob"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    figs.append(viz.bar_ci(cond_order, [s[c][0] for c in cond_order], [s[c][1] for c in cond_order],
                           [s[c][2] for c in cond_order], "Exp D: answer log-prob under band interventions",
                           "mean log P(answer)", ctx.fig("expD_answer_logprob.png")))
    ok = cdf[cdf.baseline_correct == 1]
    acc = ok.groupby("condition")["correct"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    figs.append(viz.bar_ci([c for c in cond_order if c in acc.index], [acc[c][0] for c in cond_order if c in acc.index],
                           [acc[c][1] for c in cond_order if c in acc.index], [acc[c][2] for c in cond_order if c in acc.index],
                           "Exp D: accuracy on baseline-correct items", "accuracy", ctx.fig("expD_accuracy.png")))
    pv = cdf.pivot_table(index="item", columns="condition", values="answer_logprob")
    eff = paired_diff_ci(pv["matched_norm"].tolist(), pv["ablate_intermediate_J"].tolist(), n_boot=nb)
    eff_rand = paired_diff_ci(pv["random_direction"].tolist(), pv["ablate_intermediate_J"].tolist(), n_boot=nb)
    eff_topk = paired_diff_ci(pv["topk_matched_norm"].tolist(), pv["jspace_topk"].tolist(), n_boot=nb)
    sw = cdf[cdf.condition == "swap_intermediate"]
    label, why = evidence_label(eff, len(pv), min_n=ctx.stats["min_n_for_claim"], min_effect=0.1,
                                secondary_ok=bool(d1[1] > 0) if d1[1] == d1[1] else None)
    q = {"D1_latent_inter_hit_rate_JL": float(lat[f"inter_hit{k}"].mean()) if len(lat) else float("nan"),
         "D1_latent_inter_hit_rate_LL": float(lat_ll[f"inter_hit{k}"].mean()) if len(lat_ll) else float("nan"),
         "D1_control_word_hit_rate": float(lat[f"control_hit{k}"].mean()) if len(lat) else float("nan"),
         "D1_inter_minus_control": d1,
         "D1_median_first_layer_inter": float(lat["first_layer_inter"].dropna().median()) if len(lat) else float("nan"),
         "D1_median_first_layer_answer": float(lat["first_layer_answer"].dropna().median()) if len(lat) else float("nan"),
         "D2_n": int(len(tdf)), "D2_early_hit_rate": float(tdf["early_hit"].mean()) if len(tdf) else float("nan"),
         "D2_emitted_rate": float(tdf["emitted_at"].notna().mean()) if len(tdf) else float("nan"),
         "D3_logprob_by_condition": {c: s[c] for c in cond_order},
         "D3_accuracy_on_baseline_correct": {c: acc[c] for c in cond_order if c in acc.index},
         "D3_matchednorm_minus_Jablation": eff, "D3_random_minus_Jablation": eff_rand,
         "D3_topk_matched_minus_topk_J": eff_topk,
         "D3_swap_success": float(sw["swap_success"].mean()) if len(sw) else float("nan"),
         "D3_nonfinite_trials_by_condition": {c: int(n) for c, n in (cdf["finite"] == 0).groupby(cdf["condition"]).sum().items() if n},
         "baseline_accuracy": float(cdf[cdf.condition == "baseline"]["correct"].mean())}
    obs = [f"Latent intermediates hit J-lens top-{k} in the band (last 3 prompt positions) on "
           f"{q['D1_latent_inter_hit_rate_JL']:.0%} of items vs {q['D1_control_word_hit_rate']:.0%} for matched control words "
           f"(logit lens: {q['D1_latent_inter_hit_rate_LL']:.0%}).",
           f"Ablating the intermediate's J-directions changes log P(answer) by "
           f"{s['ablate_intermediate_J'][0] - s['baseline'][0]:+.3f} vs {s['matched_norm'][0] - s['baseline'][0]:+.3f} for the "
           f"matched-norm control; difference {eff[0]:.3f} [{eff[1]:.3f}, {eff[2]:.3f}].",
           f"Swapping the intermediate (alpha=1, clamped) produced the swapped-entity answer on {q['D3_swap_success']:.0%} of "
           f"{int(sw['swap_success'].notna().sum())} valid swap items ({int(sw['finite'].eq(0).sum())} non-finite excluded).",
           f"CoT: intermediate in J-space >=1 token before emission in {q['D2_early_hit_rate']:.0%} of {q['D2_n']} runs."]
    return result_block(
        "D. Internal reasoning",
        "Intermediate reasoning steps are represented in J-space before they are verbalised, and those "
        "representations are causally involved in producing the answer.",
        "Lens readouts on multi-hop / arithmetic / logic / planning prompts; CoT lead-time analysis; band "
        "interventions (intermediate J-direction ablation vs random, matched-norm, unrelated, logit-lens; "
        "top-k J-space ablation vs random subspace and matched norm; swaps).",
        observations=obs, quantitative=q,
        tests={"matched_norm_minus_J_ablation": eff, "random_minus_J_ablation": eff_rand,
               "inter_hit_minus_control": d1, "topk_matched_minus_topk_J": eff_topk},
        evidence=label, rationale=why + " (primary: J ablation hurts more than matched-norm; secondary: latent hit > control)",
        figures=figs, tables=tables,
        limitations=["Causal effect != consciousness; it shows only computational involvement.",
                     "Ablating token directions also removes any information aligned with them for unrelated reasons.",
                     "Logic/planning intermediates appear in the prompt, so only two-hop/arithmetic test latency.",
                     "The 1.7B model's baseline accuracy limits the number of informative items."])
