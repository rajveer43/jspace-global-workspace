"""Experiment E — flexible generalization.

E1 (paper-style swap): in "The capital of {B} is the city of", swap B's J-lens
coordinates with A's across the band (all prompt positions). Success: the
model now gives A's answer. Controls: random matched-norm direction, an
unrelated concept's J-direction, and the logit-lens analogue.

E2 (representation transplant): capture A's J-space component (span of the
top-k J-lens vectors at A's token in a *different* source context), and
write it into the target prompt at B's token positions, replacing B's J-space
component. The same transplanted vector is used for every downstream
function (capital / language / continent / currency): generalization means it
supports several different computations. Controls: transplant into a random
subspace of the same dimension, transplant from an unrelated concept, a
random vector of matched norm, and full-residual replacement (upper bound:
ordinary residual-stream information flow).
"""

from __future__ import annotations

import itertools
import zlib
import logging

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, result_block
from jspace.interventions import orthonormal, random_unit, replace_component, replace_full, swap_coordinates
from jspace.metrics import bootstrap_ci, evidence_label, paired_diff_ci
from jspace.readout import NonFiniteOutput
from jspace.tasks import FLEX_ARGS, FLEX_FUNCS, FLEX_SOURCE_CONTEXT, UNRELATED_CONCEPTS
from jspace.tokens import answer_ids, concept_ids

logger = logging.getLogger("jspace")


def _arg_positions(ctx: Ctx, prompt: str, arg: str) -> list[int]:
    """Token positions covering the first occurrence of ``arg`` in ``prompt``."""
    start = prompt.index(arg)
    pre = ctx.tok(prompt[:start].rstrip(), return_tensors="pt").input_ids.shape[1] if start else 0
    upto = ctx.tok(prompt[: start + len(arg)], return_tensors="pt").input_ids.shape[1]
    return list(range(pre, upto)) or [upto - 1]


def _jspace_basis(ctx: Ctx, h: torch.Tensor, layer: int, k: int) -> torch.Tensor:
    ids = ctx.reader.topk_lens_ids(h[None], layer, k)[0].tolist()
    return orthonormal(ctx.reader.directions(ids, layer))


def run(ctx: Ctx) -> dict:
    ecfg = ctx.cfg["experiments"]["E"]
    band = ctx.band
    args = FLEX_ARGS[: ecfg["n_args"]]
    kq = ecfg["transplant_k"]
    rows = []
    # ---------------- source captures (one per arg, reused across functions)
    src_cap: dict[str, dict] = {}
    for a in args + UNRELATED_CONCEPTS[:1]:
        sp = FLEX_SOURCE_CONTEXT.format(arg=a)
        ids = ctx.ids(sp)
        pos = _arg_positions(ctx, sp, a)[-1]
        res = ctx.reader.residuals(ids, band)
        src_cap[a] = {l: res[i, pos].to(ctx.device) for i, l in enumerate(band)}
    unrel = UNRELATED_CONCEPTS[0]
    for fname, f in FLEX_FUNCS.items():
        for A, B in itertools.permutations(args, 2):
            prompt = f["template"].format(arg=B)
            ids = ctx.ids(prompt)
            ans_A = answer_ids(ctx.tok, prompt, f["answers"][A])
            ans_B = answer_ids(ctx.tok, prompt, f["answers"][B])
            if not ans_A or not ans_B or set(ans_A) & set(ans_B):
                continue
            base = ctx.logprobs(ids)
            base_ok = int(base.argmax()) in ans_B
            # check model knows A's answer too (baseline grading)
            pA = f["template"].format(arg=A)
            okA = int(ctx.logprobs(ctx.ids(pA)).argmax()) in answer_ids(ctx.tok, pA, f["answers"][A])
            idA, idB = concept_ids(ctx.tok, [A])[0], concept_ids(ctx.tok, [B])[0]
            idU = concept_ids(ctx.tok, [unrel])[0]
            if not (idA and idB and idU):
                continue
            g = torch.Generator().manual_seed(zlib.crc32(f"{A}|{B}|{fname}".encode()))
            dB = {l: ctx.reader.directions(idB[:1], l)[0] for l in band}
            dA = {l: ctx.reader.directions(idA[:1], l)[0] for l in band}
            dU = {l: ctx.reader.directions(idU[:1], l)[0] for l in band}
            dR = {l: random_unit(ctx.reader.d_model, 1, g, ctx.device)[0] for l in band}
            resT = ctx.reader.residuals(ids, band)
            clean = {l: resT[i] for i, l in enumerate(band)}         # unedited residuals, for clamped swaps
            lB = {m: ctx.reader.directions(idB[:1], m, "logit")[0] for m in band}
            lA = {m: ctx.reader.directions(idA[:1], m, "logit")[0] for m in band}
            conds: dict[str, tuple[dict | None, list[int] | None]] = {"baseline": (None, None)}
            for alpha in ecfg["swap_alphas"]:
                conds[f"swap_J_a{alpha}"] = ({l: swap_coordinates(dB, dA, alpha, clean=clean) for l in band}, None)
                conds[f"swap_random_a{alpha}"] = ({l: swap_coordinates(dB, dR, alpha, clean=clean) for l in band}, None)
                conds[f"swap_unrelated_a{alpha}"] = ({l: swap_coordinates(dB, dU, alpha, clean=clean) for l in band}, None)
                conds[f"swap_logitlens_a{alpha}"] = ({l: swap_coordinates(lB, lA, alpha, clean=clean) for l in band}, None)
            # E2 transplant at B's positions
            posB = _arg_positions(ctx, prompt, B)
            Q, Qr, cA, cU, cR = {}, {}, {}, {}, {}
            for i, l in enumerate(band):
                hT = resT[i, posB[-1]].to(ctx.device)
                q = orthonormal(torch.cat([_jspace_basis(ctx, src_cap[A][l], l, kq).T,
                                           _jspace_basis(ctx, hT, l, kq).T]))
                Q[l] = q
                Qr[l] = orthonormal(random_unit(ctx.reader.d_model, q.shape[1], g, ctx.device))
                cA[l] = src_cap[A][l] @ q
                cU[l] = src_cap[unrel][l] @ q
                rv = random_unit(q.shape[1], 1, g, ctx.device)[0]
                cR[l] = rv * cA[l].norm()
            conds["transplant_J"] = ({l: replace_component(Q, cA) for l in band}, posB)
            conds["transplant_random_subspace"] = ({l: replace_component(Qr, {m: src_cap[A][m] @ Qr[m] for m in band})
                                                    for l in band}, posB)
            conds["transplant_unrelated_source"] = ({l: replace_component(Q, cU) for l in band}, posB)
            conds["transplant_matched_random"] = ({l: replace_component(Q, cR) for l in band}, posB)
            conds["replace_full_residual"] = ({l: replace_full(src_cap[A]) for l in band}, posB)
            for cname, (edits, pos) in conds.items():
                head = {"function": fname, "A": A, "B": B, "condition": cname, "baseline_B_correct": float(base_ok),
                        "model_knows_A": float(okA)}
                try:
                    lp = base if edits is None else ctx.logprobs(ids, edits, pos)
                except NonFiniteOutput:          # never score a broken forward pass
                    rows.append({**head, "finite": 0.0, "success_A_answer": float("nan"),
                                 "keeps_B_answer": float("nan"), "top1": "<non-finite>",
                                 "logp_A_answer": float("nan")})
                    continue
                top = int(lp.argmax())
                rows.append({**head, "finite": 1.0, "success_A_answer": float(top in ans_A),
                             "keeps_B_answer": float(top in ans_B), "top1": ctx.decode(top),
                             "logp_A_answer": float(torch.logsumexp(lp[ans_A], 0))})
    df = pd.DataFrame(rows)
    tables = [ctx.save_df(df, "expE_generalization.csv")]
    nb = ctx.stats["n_bootstrap"]
    if df.empty:
        return result_block("E. Flexible generalization", "", "", evidence="Inconclusive",
                            rationale="no valid trials (tokenization)", tables=tables)
    graded = df[(df.baseline_B_correct == 1) & (df.model_knows_A == 1)] if ecfg.get("grade_baseline", True) else df
    s = graded.groupby("condition")["success_A_answer"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    a = ecfg.get("swap_headline_alpha", 1.0)
    if a not in ecfg["swap_alphas"]:
        a = max(ecfg["swap_alphas"])
    nonfinite = {c: int(n) for c, n in (df["finite"] == 0).groupby(df["condition"]).sum().items() if n}
    order = [c for c in ["baseline", f"swap_J_a{a}", f"swap_logitlens_a{a}", f"swap_random_a{a}", f"swap_unrelated_a{a}",
                         "transplant_J", "transplant_random_subspace", "transplant_unrelated_source",
                         "transplant_matched_random", "replace_full_residual"] if c in s.index]
    figs = [viz.bar_ci(order, [s[c][0] for c in order], [s[c][1] for c in order], [s[c][2] for c in order],
                       "Exp E: target task now answers for the transplanted/swapped entity",
                       "success rate (baseline-graded trials)", ctx.fig("expE_success.png"))]
    pv = graded.pivot_table(index=["function", "A", "B"], columns="condition", values="success_A_answer")
    eff_swap = paired_diff_ci(pv.get(f"swap_J_a{a}", pd.Series(dtype=float)).tolist(),
                              pv.get(f"swap_random_a{a}", pd.Series(dtype=float)).tolist(), n_boot=nb)
    eff_tr = paired_diff_ci(pv.get("transplant_J", pd.Series(dtype=float)).tolist(),
                            pv.get("transplant_random_subspace", pd.Series(dtype=float)).tolist(), n_boot=nb)
    # generalization breadth: for each (A,B) pair, number of functions where transplant_J succeeded
    tj = graded[graded.condition == "transplant_J"].groupby(["A", "B"])["success_A_answer"].agg(["sum", "count"])
    breadth = float((tj["sum"] >= 2).mean()) if len(tj) else float("nan")
    by_func = graded[graded.condition == "transplant_J"].groupby("function")["success_A_answer"].mean().to_dict()
    label, why = evidence_label(eff_tr, len(pv), min_n=ctx.stats["min_n_for_claim"], min_effect=0.15,
                                secondary_ok=bool(eff_swap[1] > 0) if eff_swap[1] == eff_swap[1] else None)
    n_bad_head = sum(n for c, n in nonfinite.items() if c.endswith(f"_a{a}"))
    n_head = int(df[df.condition.str.endswith(f"_a{a}")].shape[0])
    if n_bad_head > 0.2 * max(n_head, 1):
        label, why = "Inconclusive", (f"{n_bad_head} of {n_head} swap trials at alpha={a} produced non-finite "
                                      "output and were excluded")
    q = {"n_graded_trials": int(len(pv)), "nonfinite_trials_by_condition": nonfinite,
         "success_by_condition": {c: s[c] for c in order},
         "swapJ_minus_swapRandom": eff_swap, "transplantJ_minus_randomSubspace": eff_tr,
         "transplant_J_success_by_function": by_func,
         "fraction_pairs_generalizing_to_>=2_functions": breadth}
    obs = [f"Coordinate swap B->A (alpha={a}) yields A's answer on {s.get(f'swap_J_a{a}', (float('nan'),))[0]:.0%} of graded "
           f"trials vs {s.get(f'swap_random_a{a}', (float('nan'),))[0]:.0%} for a random direction.",
           f"Transplanting A's J-space component (from a different context) into B's position yields A's answer on "
           f"{s.get('transplant_J', (float('nan'),))[0]:.0%} vs {s.get('transplant_random_subspace', (float('nan'),))[0]:.0%} "
           f"for a random subspace and {s.get('replace_full_residual', (float('nan'),))[0]:.0%} for full-residual replacement.",
           f"Per-function transplant success: {', '.join(f'{k}={v:.0%}' for k, v in by_func.items())}; "
           f"{breadth:.0%} of (A,B) pairs succeed on >=2 functions."]
    return result_block(
        "E. Flexible generalization",
        "A single J-space representation of an entity can be reused by different downstream computations "
        "(capital, language, continent, currency).",
        "Paper-style J-lens coordinate swaps and cross-context transplants of the J-space component at the "
        "entity position, with random-subspace, unrelated-source, matched-random and full-residual controls. "
        "Trials graded only when the model answers both entities correctly at baseline.",
        observations=obs, quantitative=q, tests={"transplantJ_minus_random": eff_tr, "swapJ_minus_random": eff_swap},
        evidence=label, rationale=why + " (primary: transplant_J > random subspace; secondary: swap_J > random swap)",
        figures=figs, tables=tables,
        limitations=["Decoding the transplanted entity is not success; only the downstream answer is scored.",
                     "If full-residual replacement works as well as J-space transplant, the effect is explained by "
                     "ordinary residual information flow rather than a special subspace.",
                     "Arguments and answers are single first tokens; shared first tokens are excluded."])
