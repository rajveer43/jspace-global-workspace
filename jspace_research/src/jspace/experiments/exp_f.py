"""Experiment F — selectivity (F1) and broadcasting (F2).

F1: dynamic top-k J-space ablation across the band at every position, vs a
random k-dim subspace and a matched-norm random removal, on task suites:
multi-step reasoning (two-hop + two-step arithmetic), single-step arithmetic,
logical deduction, routine text (held-out WikiText next-token accuracy),
grammar (agreement minimal pairs) and simple factual completion. The clean
top-10 output tokens are protected from ablation. Selectivity = the
J-specific excess drop (J − matched-norm) is larger for reasoning than for
routine/grammar/simple-fact suites.

F2: inject a fixed-norm perturbation along a direction at one (layer,
position) and measure downstream changes in every later attention head
(exact per-head decomposition of ``o_proj``), MLP and residual, at *later*
positions (cross-position spread requires attention), plus the final-position
KL. Direction types: J-lens direction of a same-category alternative concept,
J-lens direction of an unrelated concept, logit-lens direction, isotropic
random, natural (empirical residual difference) and the top principal
component of residuals (a high-variance alternative explanation). All have
identical norm.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, result_block
from jspace.hooks import ComponentRecorder, intervene
from jspace.interventions import add_direction, jspace_topk_ablation, random_unit
from jspace.metrics import bootstrap_ci, evidence_label, kl_div, paired_diff_ci, participation_ratio
from jspace.tasks import (BROADCAST_PAIRS, BROADCAST_TEMPLATES, LOGIC_ITEMS, SIMPLE_FACTS, UNRELATED_CONCEPTS,
                          arithmetic_items, grammar_pairs, single_step_arith, two_hop_splits)
from jspace.tokens import answer_ids, concept_ids

logger = logging.getLogger("jspace")
REASONING = {"multi_step_reasoning"}
ROUTINE = {"routine_text", "grammar", "simple_factual"}


def _suites(ctx: Ctx, routine_texts: list[str]) -> dict[str, list[dict]]:
    n = ctx.cfg["experiments"]["F"]["n_per_task"]
    s = ctx.cfg["seed"] + 777
    two = two_hop_splits(ctx.cfg["seed"])["F"]
    multi = [{"prompt": t.prompt, "answers": t.answer} for t in two] + \
            [{"prompt": it.prompt, "answers": it.answer} for it in arithmetic_items(n, s)]
    return {
        "multi_step_reasoning": multi[:n],
        "arithmetic": [{"prompt": p, "answers": a} for p, a in single_step_arith(n, s)],
        "logical_deduction": [{"prompt": it.prompt, "answers": it.answer} for it in LOGIC_ITEMS[::-1][:n]],
        "simple_factual": [{"prompt": p, "answers": a} for p, a in SIMPLE_FACTS[:n]],
        "grammar": [{"prompt": g["prompt"], "good": g["good"], "bad": g["bad"]} for g in grammar_pairs(n, s)],
        "routine_text": [{"text": t} for t in routine_texts[: ctx.cfg["experiments"]["F"]["n_routine"]]],
    }


def _score(ctx: Ctx, suite: str, item: dict, edits_factory, protected_override=None) -> tuple[float, float]:
    """Return (score, extra) for one item under edits produced by ``edits_factory(protected)``."""
    if suite == "routine_text":
        ids = ctx.ids(item["text"])[:, :64]
        with torch.no_grad():
            clean = ctx.model(ids, use_cache=False).logits[0].float()
        prot = clean.argmax(-1).unique().tolist()
        edits = edits_factory(prot)
        with torch.no_grad():
            if edits:
                with intervene(ctx.lm.layers, edits):
                    lg = ctx.model(ids, use_cache=False).logits[0].float()
            else:
                lg = clean
        tgt = ids[0, 1:]
        acc = float((lg[:-1].argmax(-1) == tgt).float().mean())
        nll = float(torch.nn.functional.cross_entropy(lg[:-1], tgt))
        return acc, nll
    ids = ctx.ids(item["prompt"])
    clean = ctx.logprobs(ids)
    edits = edits_factory(clean.topk(10).indices.tolist())
    lp = clean if not edits else ctx.logprobs(ids, edits)
    if suite == "grammar":
        g = answer_ids(ctx.tok, item["prompt"], [item["good"]])
        b = answer_ids(ctx.tok, item["prompt"], [item["bad"]])
        return float(lp[g].max() > lp[b].max()) if g and b else float("nan"), float(lp[g].max() - lp[b].max()) if g and b else float("nan")
    a = answer_ids(ctx.tok, item["prompt"], item["answers"])
    if not a:
        return float("nan"), float("nan")
    return float(int(lp.argmax()) in a), float(torch.logsumexp(lp[a], 0))


def run_f1(ctx: Ctx, routine_texts: list[str]) -> pd.DataFrame:
    k = ctx.cfg["experiments"]["F"]["topk_ablation_k"]
    band = ctx.band
    light = band[: max(1, len(band) // 3)]
    seed = ctx.cfg["seed"]
    conds = {
        "baseline": lambda prot: None,
        "jspace_topk": lambda prot: {l: jspace_topk_ablation(ctx.reader, k, prot, "jspace", seed) for l in band},
        "jspace_topk_light": lambda prot: {l: jspace_topk_ablation(ctx.reader, k, prot, "jspace", seed) for l in light},
        "random_subspace": lambda prot: {l: jspace_topk_ablation(ctx.reader, k, prot, "random_subspace", seed) for l in band},
        "matched_norm": lambda prot: {l: jspace_topk_ablation(ctx.reader, k, prot, "matched_norm", seed) for l in band},
    }
    rows = []
    for suite, items in _suites(ctx, routine_texts).items():
        for i, it in enumerate(items):
            for cname, fac in conds.items():
                sc, extra = _score(ctx, suite, it, fac)
                rows.append({"suite": suite, "item": i, "condition": cname, "score": sc, "extra": extra})
    return pd.DataFrame(rows)


def _unpaired_diff(a: list[float], b: list[float], n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    a = np.array([x for x in a if x == x]); b = np.array([x for x in b if x == x])
    if len(a) < 2 or len(b) < 2:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return float(a.mean() - b.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------- F2
def _natural_pool(ctx: Ctx, texts: list[str], layer: int) -> torch.Tensor:
    vecs = []
    for t in texts[:6]:
        ids = ctx.ids(t)[:, :64]
        r = ctx.reader.residuals(ids, [layer])[0]
        vecs.append(r[16:] if r.shape[0] > 20 else r)
    return torch.cat(vecs).to(ctx.device)


def run_f2(ctx: Ctx, routine_texts: list[str]) -> pd.DataFrame:
    ecfg = ctx.cfg["experiments"]["F"]
    l0 = ctx.band[0]
    L = ctx.reader.n_layers
    later_layers = list(range(l0 + 1, L))
    pool = _natural_pool(ctx, routine_texts or [t for t in BROADCAST_TEMPLATES], l0)
    centered = pool - pool.mean(0)
    pc1 = torch.linalg.svd(centered, full_matrices=False).Vh[0]
    rng = random.Random(ctx.cfg["seed"])
    g = torch.Generator().manual_seed(ctx.cfg["seed"])
    rows = []
    trials = [(t, p) for t in BROADCAST_TEMPLATES for p in BROADCAST_PAIRS][: ecfg["n_broadcast"]]
    for ti, (tmpl, (W, alt)) in enumerate(trials):
        prompt = tmpl.format(W=W)
        ids = ctx.ids(prompt)
        pre = ctx.ids(prompt[: prompt.index(W) + len(W)]).shape[1]
        p0 = pre - 1
        T = ids.shape[1]
        if p0 >= T - 1:
            continue
        idalt = concept_ids(ctx.tok, [alt])[0][:1]
        idun = concept_ids(ctx.tok, [UNRELATED_CONCEPTS[ti % len(UNRELATED_CONCEPTS)]])[0][:1]
        i1, i2 = rng.randrange(len(pool)), rng.randrange(len(pool))
        nat = pool[i1] - pool[i2]
        dirs = {"candidate_J": ctx.reader.directions(idalt, l0)[0],
                "unrelated_J": ctx.reader.directions(idun, l0)[0],
                "logit_lens": ctx.reader.directions(idalt, l0, "logit")[0],
                "random_isotropic": random_unit(ctx.reader.d_model, 1, g, ctx.device)[0],
                "natural_matched": nat / nat.norm(),
                "pca_top": pc1 / pc1.norm()}
        with ComponentRecorder(ctx.model, later_layers) as clean_rec:
            clean_lp = ctx.logprobs(ids)
        for dname, v in dirs.items():
            edit = {l0: add_direction({l0: v}, ecfg["perturb_scale"])}
            with ComponentRecorder(ctx.model, later_layers) as rec:
                lp = ctx.logprobs(ids, edit, positions=[p0])
            later = slice(p0 + 1, T)
            head_eff, mlp_eff, res_eff = [], [], []
            for l in later_layers:
                dh = (rec.heads[l][:, later] - clean_rec.heads[l][:, later]).norm(dim=-1).sum(-1)
                ch = clean_rec.heads[l][:, later].norm(dim=-1).sum(-1).clamp_min(1e-6)
                head_eff += (dh / ch).tolist()
                dm = (rec.mlp[l][later] - clean_rec.mlp[l][later]).norm(dim=-1).sum()
                mlp_eff.append(float(dm / clean_rec.mlp[l][later].norm(dim=-1).sum().clamp_min(1e-6)))
                dr = (rec.resid[l][later] - clean_rec.resid[l][later]).norm(dim=-1).sum()
                res_eff.append(float(dr / clean_rec.resid[l][later].norm(dim=-1).sum().clamp_min(1e-6)))
            rows.append({"trial": ti, "direction": dname, "layer0": l0, "pos0": p0,
                         "head_effects": head_eff, "mlp_effects": mlp_eff, "resid_effects": res_eff,
                         "mean_head_effect": float(np.mean(head_eff)), "mean_mlp_effect": float(np.mean(mlp_eff)),
                         "final_resid_effect_later_pos": res_eff[-1] if res_eff else float("nan"),
                         "head_participation_ratio": participation_ratio(head_eff),
                         "kl_final": kl_div(clean_lp, lp)})
    df = pd.DataFrame(rows)
    if len(df):
        tau = float(np.quantile(np.concatenate(df[df.direction == "random_isotropic"]["head_effects"].tolist()), 0.95))
        tau_m = float(np.quantile(np.concatenate(df[df.direction == "random_isotropic"]["mlp_effects"].tolist()), 0.95))
        df["head_breadth"] = df["head_effects"].apply(lambda x: float(np.mean(np.array(x) > tau)))
        df["mlp_breadth"] = df["mlp_effects"].apply(lambda x: float(np.mean(np.array(x) > tau_m)))
        df["tau_head_random95"] = tau
    return df


def run(ctx: Ctx, routine_texts: list[str]) -> dict:
    nb = ctx.stats["n_bootstrap"]
    f1 = run_f1(ctx, routine_texts)
    f2 = run_f2(ctx, routine_texts)
    tables = [ctx.save_df(f1, "expF1_selectivity.csv"),
              ctx.save_df(f2.drop(columns=["head_effects", "mlp_effects", "resid_effects"], errors="ignore"),
                          "expF2_broadcast.csv")]
    if len(f2):
        long = f2[["trial", "direction", "head_effects"]].explode("head_effects")
        tables.append(ctx.save_df(long, "expF2_head_effects_long.csv"))
    figs = []
    # ---------------- F1
    pv = f1.pivot_table(index=["suite", "item"], columns="condition", values="score").reset_index()
    for c in ["jspace_topk", "jspace_topk_light", "random_subspace", "matched_norm"]:
        pv["drop_" + c] = pv["baseline"] - pv[c]
    pv["excess_J"] = pv["drop_jspace_topk"] - pv["drop_matched_norm"]
    suites = list(dict.fromkeys(pv.suite))
    cols = [("drop_jspace_topk", "J-space top-k"), ("drop_random_subspace", "random subspace"),
            ("drop_matched_norm", "matched norm")]
    E = np.full((len(suites), 3), np.nan); LO = E.copy(); HI = E.copy()
    for i, su in enumerate(suites):
        for j, (c, _) in enumerate(cols):
            E[i, j], LO[i, j], HI[i, j] = bootstrap_ci(pv[pv.suite == su][c].tolist(), n_boot=nb)
    figs.append(viz.grouped_bar_ci(suites, [nm for _, nm in cols], E, LO, HI,
                                   "Exp F1: performance drop under band ablation", "baseline − ablated score",
                                   ctx.fig("expF1_drops.png")))
    reas = pv[pv.suite.isin(REASONING)]["excess_J"].tolist()
    rout = pv[pv.suite.isin(ROUTINE)]["excess_J"].tolist()
    sel = _unpaired_diff(reas, rout, nb, ctx.cfg["seed"])
    jvm = paired_diff_ci(pv["drop_jspace_topk"].tolist(), pv["drop_matched_norm"].tolist(), n_boot=nb)
    # ---------------- F2
    q2: dict = {}
    if len(f2):
        order = ["candidate_J", "unrelated_J", "logit_lens", "pca_top", "natural_matched", "random_isotropic"]
        for metric, ttl in [("head_breadth", "fraction of later heads above random-95% threshold"),
                            ("kl_final", "KL at final position"),
                            ("final_resid_effect_later_pos", "relative residual change, later positions, last layer")]:
            s = f2.groupby("direction")[metric].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
            o = [d for d in order if d in s.index]
            figs.append(viz.bar_ci(o, [s[d][0] for d in o], [s[d][1] for d in o], [s[d][2] for d in o],
                                   f"Exp F2: {ttl}", metric, ctx.fig(f"expF2_{metric}.png")))
            q2[metric] = {d: s[d] for d in o}
        prof = {d: np.mean(np.stack(f2[f2.direction == d]["resid_effects"].tolist()), 0) for d in order
                if d in set(f2.direction)}
        figs.append(viz.lines_by_layer(prof, "Exp F2: residual change at later positions by layer",
                                       "relative change", ctx.fig("expF2_resid_profile.png"),
                                       xs=list(range(ctx.band[0] + 1, ctx.reader.n_layers)), band=ctx.band))
        bp = f2.pivot_table(index="trial", columns="direction", values="head_breadth")
        q2["candidateJ_minus_random_breadth"] = paired_diff_ci(bp["candidate_J"].tolist(), bp["random_isotropic"].tolist(), n_boot=nb)
        q2["candidateJ_minus_natural_breadth"] = paired_diff_ci(bp["candidate_J"].tolist(), bp["natural_matched"].tolist(), n_boot=nb)
        q2["candidateJ_minus_pca_breadth"] = paired_diff_ci(bp["candidate_J"].tolist(), bp["pca_top"].tolist(), n_boot=nb)
        q2["unrelatedJ_minus_random_breadth"] = paired_diff_ci(bp["unrelated_J"].tolist(), bp["random_isotropic"].tolist(), n_boot=nb)
    sel_label, sel_why = evidence_label(sel, min(len(reas), len(rout)), min_n=ctx.stats["min_n_for_claim"] // 2,
                                        min_effect=0.1, secondary_ok=bool(jvm[1] > 0) if jvm[1] == jvm[1] else None)
    bc = q2.get("candidateJ_minus_natural_breadth", (float("nan"),) * 3)
    br_label, br_why = evidence_label(bc, int(f2.trial.nunique()) if len(f2) else 0,
                                      min_n=ctx.stats["min_n_for_claim"], min_effect=0.05,
                                      secondary_ok=(bool(q2["candidateJ_minus_random_breadth"][1] > 0)
                                                    if len(f2) and q2["candidateJ_minus_random_breadth"][1] == q2["candidateJ_minus_random_breadth"][1] else None))
    drop_tbl = pv.groupby("suite")[["drop_jspace_topk", "drop_jspace_topk_light", "drop_random_subspace",
                                    "drop_matched_norm"]].mean().round(3).to_dict(orient="index")
    q = {"F1_mean_drop_by_suite": drop_tbl, "F1_selectivity_reasoning_minus_routine_excessJ": sel,
         "F1_J_minus_matched_norm_drop_all": jvm, "F1_baseline_by_suite": pv.groupby("suite")["baseline"].mean().round(3).to_dict(),
         "F2": q2, "F1_label": sel_label, "F1_rationale": sel_why, "F2_label": br_label, "F2_rationale": br_why}
    obs = [f"J-specific excess drop (J − matched-norm) is {sel[0]:+.3f} [{sel[1]:+.3f}, {sel[2]:+.3f}] larger for "
           "multi-step reasoning than for routine text / grammar / simple facts.",
           "Mean drops by suite: " + "; ".join(f"{s}: J={v['drop_jspace_topk']:+.2f}, rand={v['drop_random_subspace']:+.2f}, "
                                                f"matched={v['drop_matched_norm']:+.2f}" for s, v in drop_tbl.items()) + "."]
    if len(f2):
        obs.append(f"Broadcast breadth (later heads exceeding the random-direction 95th percentile): "
                   + ", ".join(f"{d}={v[0]:.2f}" for d, v in q2["head_breadth"].items()) +
                   ". Comparison with pca_top / natural directions tests whether J directions are special or simply "
                   "high-gain/high-variance directions.")
    res = result_block(
        "F. Selectivity and broadcasting",
        "F1: J-space ablation disproportionately impairs complex reasoning relative to routine processing. "
        "F2: J-space directions have broader downstream influence (more heads/MLPs/positions) than matched controls.",
        "F1: dynamic top-k J-space ablation over band vs random subspace / matched-norm removal across six suites. "
        "F2: single-site equal-norm perturbations along six direction types; per-head/MLP/residual effects at later "
        "positions and final-position KL.",
        observations=obs, quantitative=q,
        tests={"F1_selectivity": sel, "F1_J_vs_matched": jvm, "F2_candJ_vs_natural": bc},
        evidence=sel_label, rationale=f"F1: {sel_why}; F2: {br_label} — {br_why}", figures=figs, tables=tables,
        limitations=["Routine-text accuracy is averaged over many tokens, so it is less noisy than single-answer suites.",
                     "Heads/MLPs are not cognitive modules; 'broadcast' here means measurable downstream influence.",
                     "Attention-mediated spread to later positions is expected for any perturbation; only the "
                     "comparison with matched directions is informative.",
                     "Protecting clean top-10 output tokens is a heuristic to avoid directly suppressing answers."])
    res["evidence_F1"], res["evidence_F2"] = sel_label, br_label
    return res
