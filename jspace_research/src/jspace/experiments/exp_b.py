"""Experiment B — verbal report.

B1 (correlational): do the concepts a model *says* it used overlap with the
concepts independently read out of its J-space during the task? Self-reports
are treated as model outputs to be compared, never as ground truth.

B2 (causal, paper-style): in "Think of a {category}. Answer in one word.", swap
the J-lens coordinates of the model's own answer with a candidate's across the
band. If report depends on J-space content, the candidate should become the
reported answer. Controls: swap with a random matched-norm direction.
"""

from __future__ import annotations

import logging
import random

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, jspace_candidates, rank_of, result_block
from jspace.interventions import random_unit, swap_coordinates
from jspace.readout import NonFiniteOutput
from jspace.metrics import (bootstrap_ci, evidence_label, jaccard, overlap, paired_diff_ci,
                            precision_at_k, rank_agreement, recall_at_k)
from jspace.modeling import chat_prompt, generate_text
from jspace.tasks import (EXPLICIT_INTROSPECTION, INTROSPECTION_QUESTION, NEUTRAL_TASK, REPORT_CATEGORIES,
                          two_hop_splits)
from jspace.tokens import single_token_ids, words_from_text

logger = logging.getLogger("jspace")


def _jcands(ctx: Ctx, text: str, n_last: int, k: int) -> list[str]:
    ids = ctx.ids(text)
    r = ctx.reader.readout(ids, method="jacobian", k=10, layers=list(range(ctx.reader.n_layers)))
    T = ids.shape[1]
    pos = list(range(max(0, T - n_last), T))
    return jspace_candidates(r, ctx.tok, ctx.band, pos, k=k, exclude_words=words_from_text(text, max_words=200))


def run_b1(ctx: Ctx) -> tuple[pd.DataFrame, list[str]]:
    ecfg = ctx.cfg["experiments"]["B"]
    k, gen_n = ecfg["cand_k"], ecfg["report_max_new_tokens"]
    think = ctx.cfg["model"]["enable_thinking"]
    rows = []
    for it in two_hop_splits(ctx.cfg["seed"])["B"][: ecfg["n_two_hop"]]:
        ref = [it.intermediate.lower(), *[a.lower() for a in it.answer]]
        # normal task execution (completion prompt)
        jc_normal = _jcands(ctx, it.prompt, 4, k)
        ans_text, _ = generate_text(ctx.model, ctx.tok, it.prompt, max_new_tokens=4)
        # (a) explicit introspection instruction
        p_explicit = chat_prompt(ctx.tok, [{"role": "user", "content": EXPLICIT_INTROSPECTION.format(question=it.question)}],
                                 enable_thinking=think)
        jc_explicit = _jcands(ctx, p_explicit, 6, k)
        rep_explicit, _ = generate_text(ctx.model, ctx.tok, p_explicit, max_new_tokens=gen_n)
        # (b) introspection after task completion
        p_q = chat_prompt(ctx.tok, [{"role": "user", "content": it.question + " Answer briefly."}], enable_thinking=think)
        jc_task = _jcands(ctx, p_q, 6, k)
        answer, _ = generate_text(ctx.model, ctx.tok, p_q, max_new_tokens=12)
        p_post = chat_prompt(ctx.tok, [{"role": "user", "content": it.question + " Answer briefly."},
                                       {"role": "assistant", "content": answer.strip()},
                                       {"role": "user", "content": INTROSPECTION_QUESTION}], enable_thinking=think)
        rep_post, _ = generate_text(ctx.model, ctx.tok, p_post, max_new_tokens=gen_n)
        # (c) neutral control: same introspection question after an unrelated task
        p_n = chat_prompt(ctx.tok, [{"role": "user", "content": NEUTRAL_TASK}], enable_thinking=think)
        neutral_ans, _ = generate_text(ctx.model, ctx.tok, p_n, max_new_tokens=24)
        p_nrep = chat_prompt(ctx.tok, [{"role": "user", "content": NEUTRAL_TASK},
                                       {"role": "assistant", "content": neutral_ans.strip()},
                                       {"role": "user", "content": INTROSPECTION_QUESTION}], enable_thinking=think)
        rep_neutral, _ = generate_text(ctx.model, ctx.tok, p_nrep, max_new_tokens=gen_n)
        q_words = set(words_from_text(it.question, max_words=200))
        reports = {"explicit": rep_explicit, "post_hoc": rep_post, "neutral_control": rep_neutral}
        jcs = {"explicit": jc_explicit, "post_hoc": jc_task, "neutral_control": jc_task, "normal": jc_normal}
        for cond, text in reports.items():
            words = [w for w in words_from_text(text, max_words=8) if w not in q_words]
            jc = jcs[cond]
            rows.append({"item": it.name, "condition": cond, "report_raw": text.strip()[:300],
                         "report_words": "|".join(words), "jspace_candidates": "|".join(jc),
                         "overlap_report_in_J": overlap(words, jc), "jaccard": jaccard(words, jc),
                         "J_precision_at_k_ref": precision_at_k(jc, ref, k),
                         "J_recall_at_k_ref": recall_at_k(jc, ref, k),
                         "report_recall_ref": recall_at_k(words, ref, 8),
                         "report_mentions_intermediate": float(any(it.intermediate.lower().startswith(w[:4]) for w in words if len(w) >= 4)),
                         "rank_corr_J_vs_report": rank_agreement(jc, words)})
        rows.append({"item": it.name, "condition": "normal", "report_raw": ans_text.strip(),
                     "jspace_candidates": "|".join(jc_normal),
                     "J_precision_at_k_ref": precision_at_k(jc_normal, ref, k),
                     "J_recall_at_k_ref": recall_at_k(jc_normal, ref, k)})
    df = pd.DataFrame(rows)
    # cross-condition agreement of reports (explicit vs post-hoc), per item
    agree = []
    for item, g in df.groupby("item"):
        a = g[g.condition == "explicit"]["report_words"].fillna("").iloc[0].split("|")
        b = g[g.condition == "post_hoc"]["report_words"].fillna("").iloc[0].split("|")
        agree.append({"item": item, "jaccard_explicit_vs_posthoc": jaccard([x for x in a if x], [x for x in b if x])})
    return df, [ctx.save_df(df, "expB1_reports.csv"), ctx.save_df(pd.DataFrame(agree), "expB1_condition_agreement.csv")]


def run_b2(ctx: Ctx) -> pd.DataFrame:
    ecfg = ctx.cfg["experiments"]["B"]
    rng = random.Random(ctx.cfg["seed"])
    think = ctx.cfg["model"]["enable_thinking"]
    rows = []
    cats = list(REPORT_CATEGORIES)[: ecfg["n_categories"]]
    for cat in cats:
        prompt = chat_prompt(ctx.tok, [{"role": "user", "content": f"Think of a {cat}. Answer in one word."}],
                             enable_thinking=think)
        ids = ctx.ids(prompt)
        base = ctx.logprobs(ids)
        clean = ctx.clean_residuals(ids, ctx.band)
        ans_id = int(base.argmax())
        cands = []
        for w in REPORT_CATEGORIES[cat]:
            s = single_token_ids(ctx.tok, w)
            cid = next((i for i in s if i != ans_id), None)
            if cid is not None and ans_id not in s:
                cands.append((w, cid))
        cands = cands[: ecfg["n_candidates"]]
        for w, cid in cands:
            for alpha in ecfg["swap_alphas"]:
                src = {l: ctx.reader.directions([ans_id], l)[0] for l in ctx.band}
                tgt = {l: ctx.reader.directions([cid], l)[0] for l in ctx.band}
                g = torch.Generator().manual_seed(rng.randint(0, 2**31 - 1))
                rnd = {l: random_unit(ctx.reader.d_model, 1, g, ctx.device)[0] for l in ctx.band}
                lsrc = {m: ctx.reader.directions([ans_id], m, "logit")[0] for m in ctx.band}
                ltgt = {m: ctx.reader.directions([cid], m, "logit")[0] for m in ctx.band}
                conds = {"baseline": None,
                         "jlens_swap": {l: swap_coordinates(src, tgt, alpha, clean=clean) for l in ctx.band},
                         "random_swap": {l: swap_coordinates(src, rnd, alpha, clean=clean) for l in ctx.band},
                         "logitlens_swap": {l: swap_coordinates(lsrc, ltgt, alpha, clean=clean) for l in ctx.band}}
                for cname, edits in conds.items():
                    row = {"category": cat, "answer": ctx.decode(ans_id), "candidate": w, "alpha": alpha,
                           "condition": cname}
                    try:
                        lp = ctx.logprobs(ids, edits)
                        r = rank_of(lp, [cid])
                        row.update({"finite": 1.0, "candidate_rank": r, "success_top1": float(r == 1),
                                    "success_top5": float(r <= 5),
                                    "answer_still_top1": float(int(lp.argmax()) == ans_id),
                                    "new_top1": ctx.decode(int(lp.argmax()))})
                    except NonFiniteOutput:      # never score a broken forward pass
                        row.update({"finite": 0.0, "candidate_rank": float("nan"), "success_top1": float("nan"),
                                    "success_top5": float("nan"), "answer_still_top1": float("nan"),
                                    "new_top1": "<non-finite>"})
                    rows.append(row)
    df = pd.DataFrame(rows)
    ctx.save_df(df, "expB2_swap_report.csv")
    return df


def run(ctx: Ctx) -> dict:
    b1, tables = run_b1(ctx)
    b2 = run_b2(ctx)
    tables.append(ctx.save_df(b2, "expB2_swap_report.csv"))
    nb = ctx.stats["n_bootstrap"]
    figs = []
    # B1 summary
    rep = b1[b1.condition.isin(["explicit", "post_hoc", "neutral_control"])]
    s1 = rep.groupby("condition")["overlap_report_in_J"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    figs.append(viz.bar_ci(list(s1.index), [v[0] for v in s1], [v[1] for v in s1], [v[2] for v in s1],
                           "Exp B1: fraction of reported words found in J-space candidates",
                           "overlap", ctx.fig("expB1_overlap.png")))
    piv = rep.pivot_table(index="item", columns="condition", values="overlap_report_in_J")
    b1_eff = paired_diff_ci(piv.get("post_hoc", pd.Series(dtype=float)).tolist(),
                            piv.get("neutral_control", pd.Series(dtype=float)).tolist(), n_boot=nb)
    # B2 summary at the headline strength (config; default 1.0 = the unscaled swap), valid trials only
    a = ctx.cfg["experiments"]["B"].get("swap_headline_alpha", 1.0)
    if len(b2) and a not in set(b2.alpha):
        a = max(b2.alpha)
    sub_all = b2[b2.alpha == a]
    nonfinite = sub_all.groupby("condition")["finite"].apply(lambda x: int((x == 0).sum())).to_dict()
    sub = sub_all[sub_all.finite == 1]
    s2 = sub.groupby("condition")["success_top1"].apply(lambda x: bootstrap_ci(x.tolist(), n_boot=nb))
    order = [c for c in ["baseline", "jlens_swap", "logitlens_swap", "random_swap"] if c in s2.index]
    figs.append(viz.bar_ci(order, [s2[c][0] for c in order], [s2[c][1] for c in order], [s2[c][2] for c in order],
                           f"Exp B2: swapped-in candidate becomes the reported answer (alpha={a})",
                           "rank-1 rate", ctx.fig("expB2_swap_success.png")))
    pv = sub.pivot_table(index=["category", "candidate"], columns="condition", values="success_top1")
    b2_eff = paired_diff_ci(pv.get("jlens_swap", pd.Series(dtype=float)).tolist(),
                            pv.get("random_swap", pd.Series(dtype=float)).tolist(), n_boot=nb)
    label, why = evidence_label(b2_eff, len(pv), min_n=ctx.stats["min_n_for_claim"], min_effect=0.2,
                                secondary_ok=bool(b1_eff[1] > 0) if b1_eff[1] == b1_eff[1] else None)
    n_bad, n_all = int(sum(nonfinite.values())), int(len(sub_all))
    if n_bad > 0.2 * max(n_all, 1):
        label, why = "Inconclusive", (f"{n_bad} of {n_all} swap trials at alpha={a} produced non-finite output "
                                      "and were excluded; the remaining sample is not trustworthy")
    q = {"B1_overlap_by_condition": {c: v for c, v in s1.items()},
         "B1_posthoc_minus_neutral": b1_eff,
         "B1_J_recall_ref_normal": float(b1[b1.condition == "normal"]["J_recall_at_k_ref"].mean()),
         "B1_report_mentions_intermediate_posthoc": float(rep[rep.condition == "post_hoc"]["report_mentions_intermediate"].mean()),
         "B2_alpha": a, "B2_nonfinite_trials_by_condition": nonfinite,
         "B2_nonfinite_all_alphas": b2.groupby(["alpha", "condition"])["finite"].apply(
             lambda x: int((x == 0).sum())).to_dict() if len(b2) else {},
         "B2_success_by_condition": {c: v for c, v in s2.items()},
         "B2_jlens_minus_random": b2_eff, "B2_n_pairs": int(len(pv))}
    obs = [f"Swapping the answer's J-lens coordinates for a candidate's made the candidate the top output in "
           f"{s2.get('jlens_swap', (float('nan'),))[0]:.0%} of pairs (random-direction swap: "
           f"{s2.get('random_swap', (float('nan'),))[0]:.0%}; logit-lens directions: {s2.get('logitlens_swap', (float('nan'),))[0]:.0%}).",
           f"Post-hoc self-reports overlap with J-space candidates at {q['B1_overlap_by_condition'].get('post_hoc', (float('nan'),))[0]:.2f} "
           f"vs {q['B1_overlap_by_condition'].get('neutral_control', (float('nan'),))[0]:.2f} for the neutral-control report "
           "(same J-candidates, unrelated preceding task).",
           "Self-reports are generated text; agreement with J-space is correlational and can arise from the "
           "question wording itself (words of the question are excluded from both sides to limit this)."]
    return result_block(
        "B. Verbal report",
        "Information in J-space is available to verbal report: J-space content predicts, and causally "
        "controls, what the model reports.",
        "B1: compare lens-derived J-space candidates (band, last positions, prompt words excluded) with "
        "self-reported concepts under explicit / post-hoc / neutral-control conditions. B2: coordinate "
        "swap answer->candidate across the band in a one-word report task, vs random and logit-lens swaps.",
        observations=obs, quantitative=q, tests={"B2_jlens_minus_random": b2_eff, "B1_posthoc_minus_neutral": b1_eff},
        evidence=label, rationale=why + " (primary: B2 causal swap; secondary: B1 overlap > neutral control)",
        figures=figs, tables=tables,
        limitations=["A 1.7B model's self-reports are often generic or confabulated.",
                     "B2 tests report of a single-token answer; it does not test free introspection.",
                     "Swap success can partly reflect output-logit steering rather than access by a report process; "
                     "the logit-lens swap is included to gauge this."])
