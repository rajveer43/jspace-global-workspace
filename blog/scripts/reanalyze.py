"""Re-analysis of the J-space pilot run from its saved CSV tables (no model needed).

Regenerates every number in the blog post that is not in the automatic report,
writes it to ``reanalysis.json``, and draws the additional figures into the Hugo
page bundle. It also copies the original run figures that the post uses.

Usage:  python3 blog/scripts/reanalyze.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "jspace_research" / "results"
TABLES = RESULTS / "tables"
BUNDLE = ROOT / "blog" / "content" / "posts" / "jspace-global-workspace-qwen3"
FIGS = BUNDLE / "figures"
OUT = ROOT / "blog" / "scripts" / "reanalysis.json"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
N_BOOT, SEED = 20_000, 0

COPIED = [
    "expA_heatmap_jacobian.png", "expA_rank_trajectories.png", "expC_hit_rate.png",
    "expD_answer_logprob.png", "expF1_drops.png", "expF2_kl_final.png",
    "mech_component_writes.png", "mech_cka.png",
]


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / name)


def boot(x) -> list[float]:
    """Mean and 95% percentile bootstrap interval, ``[estimate, lo, hi]``."""
    a = np.asarray(x, dtype=float)
    a = a[~np.isnan(a)]
    rng = np.random.default_rng(SEED)
    means = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(v), 4) for v in (a.mean(), lo, hi)]


def graded_e() -> pd.DataFrame:
    e = table("expE_generalization.csv")
    return e[(e.baseline_B_correct == 1) & (e.model_knows_A == 1)]


# --------------------------------------------------------------------------- validity
def swap_validity() -> list[dict]:
    """Share of swap trials whose output was non-finite (NaN logits -> top token '!')."""
    b = table("expB2_swap_report.csv")
    d = table("expD_interventions.csv")
    e = table("expE_generalization.csv")
    rows = []

    def add(label: str, df: pd.DataFrame, logp: str | None = None) -> None:
        bad = df[logp].isna() if logp else df["new_top1"].astype(str).eq("!")
        rows.append({"run": label, "n": int(len(df)), "nonfinite": int(bad.sum())})

    for alpha in (1.0, 2.0):
        for cond, name in [("jlens_swap", "J-lens"), ("logitlens_swap", "logit-lens"), ("random_swap", "random")]:
            add(f"B, {name}, α={alpha:g}", b[(b.alpha == alpha) & (b.condition == cond)])
    add("D, J-lens, α=2", d[d.condition == "swap_intermediate"], "answer_logprob")
    for alpha in ("1.0", "2.0"):
        for cond, name in [("J", "J-lens"), ("logitlens", "logit-lens"), ("random", "random")]:
            add(f"E, {name}, α={float(alpha):g}", e[e.condition == f"swap_{cond}_a{alpha}"], "logp_A_answer")
    return rows


# --------------------------------------------------------------------------- per experiment
def exp_b_alpha1() -> dict:
    b = table("expB2_swap_report.csv")
    b = b[b.alpha == 1.0]
    key = ["category", "candidate"]
    top1 = b.pivot_table(index=key, columns="condition", values="success_top1")
    rank = b.pivot_table(index=key, columns="condition", values="candidate_rank")
    out = {
        "success_top1": b.groupby("condition").success_top1.mean().round(4).to_dict(),
        "success_top5": b.groupby("condition").success_top5.mean().round(4).to_dict(),
        "median_candidate_rank": rank.median().to_dict(),
        "jlens_minus_random_top1": boot(top1.jlens_swap - top1.random_swap),
    }
    for other in ("baseline", "random_swap", "logitlens_swap"):
        diff = np.log10(rank[other]) - np.log10(rank.jlens_swap)
        out[f"log10_rank_{other}_minus_jlens"] = boot(diff)
        out[f"pairs_where_jlens_ranks_better_than_{other}"] = int((diff > 0).sum())
    return out


def exp_c() -> dict:
    c = table("expC_modulation_trials.csv")
    pairs = [("hold", "none"), ("hold", "control_concept"), ("hold", "suppress"), ("suppress", "none"),
             ("control_concept", "none"), ("unrelated_task", "none"), ("unrelated_task", "suppress")]
    out: dict = {}
    for metric in ("strength_cos", "hit20"):
        per_concept = c.pivot_table(index="concept", columns="condition", values=metric)
        out[metric] = {
            f"{a}-{b}": {"ci_over_concepts": boot(per_concept[a] - per_concept[b]),
                         "concepts_positive": int((per_concept[a] - per_concept[b] > 1e-12).sum())}
            for a, b in pairs
        }
    g = table("expC_output_mentions.csv")
    echo = g.output.str.contains("in mind while you write", na=False)
    out["output_mentions_by_condition"] = g.groupby("condition").mentions_concept.sum().astype(int).to_dict()
    out["mentions_that_are_instruction_echo"] = g[echo].groupby("condition").mentions_concept.sum().astype(int).to_dict()
    return out


def exp_d() -> dict:
    d = table("expD_interventions.csv")
    p = d.pivot_table(index=["item", "kind"], columns="condition", values="answer_logprob").reset_index()
    conds = ["ablate_intermediate_J", "ablate_intermediate_logitlens", "matched_norm"]
    out = {
        "delta_logp_by_kind": {k: {c: round(float((g[c] - g.baseline).mean()), 3) for c in conds}
                               for k, g in p.groupby("kind")},
        "matched_minus_J": boot(p.matched_norm - p.ablate_intermediate_J),
        "logitlens_minus_J": boot(p.ablate_intermediate_logitlens - p.ablate_intermediate_J),
        "matched_minus_J_by_kind": {k: boot(g.matched_norm - g.ablate_intermediate_J) for k, g in p.groupby("kind")},
        "logitlens_minus_J_by_kind": {k: boot(g.ablate_intermediate_logitlens - g.ablate_intermediate_J)
                                      for k, g in p.groupby("kind")},
    }
    em = table("expD_emergence.csv")
    out["latent_hit_by_kind"] = (em[em.latent].groupby(["kind", "method"]).inter_hit20.mean().round(3)
                                 .unstack().to_dict(orient="index"))
    return out


def exp_e() -> dict:
    g = graded_e()
    key = ["function", "A", "B"]
    s = g.pivot_table(index=key, columns="condition", values="success_A_answer")
    lp = g.pivot_table(index=key, columns="condition", values="logp_A_answer")
    cols = ["transplant_J", "replace_full_residual", "transplant_random_subspace",
            "transplant_unrelated_source", "transplant_matched_random"]
    out = {
        "graded_trials": int(len(s)),
        "by_function": g[g.condition.isin(cols)].pivot_table(index="function", columns="condition",
                                                             values="success_A_answer").round(3).to_dict(orient="index"),
        "graded_per_function": g[g.condition == "baseline"].groupby("function").size().to_dict(),
        "full_minus_transplantJ": boot(s.replace_full_residual - s.transplant_J),
        "alpha1_success": {c: round(float(s[c].mean()), 4)
                           for c in ("swap_J_a1.0", "swap_logitlens_a1.0", "swap_random_a1.0", "swap_unrelated_a1.0")},
        "alpha1_mean_logp_A": {c: round(float(g[g.condition == c].logp_A_answer.mean()), 2)
                               for c in ("baseline", "swap_J_a1.0", "swap_logitlens_a1.0",
                                         "swap_random_a1.0", "swap_unrelated_a1.0")},
        "alpha1_J_minus_random_success": boot(s["swap_J_a1.0"] - s["swap_random_a1.0"]),
        "alpha1_J_minus_logitlens_success": boot(s["swap_J_a1.0"] - s["swap_logitlens_a1.0"]),
        "alpha1_J_minus_logitlens_logp": boot(lp["swap_J_a1.0"] - lp["swap_logitlens_a1.0"]),
    }
    return out


def exp_f() -> dict:
    f1 = table("expF1_selectivity.csv")
    routine = f1[f1.suite == "routine_text"].pivot_table(index="item", columns="condition", values="extra")
    f2 = table("expF2_broadcast.csv")
    out = {
        "routine_text_nll": routine.mean().round(2).to_dict(),
        "routine_nll_J_minus_matched": boot(routine.jspace_topk - routine.matched_norm),
        "F2_means": f2.groupby("direction")[["head_breadth", "kl_final", "final_resid_effect_later_pos"]]
                      .mean().round(4).to_dict(orient="index"),
    }
    for metric in ("head_breadth", "kl_final", "final_resid_effect_later_pos"):
        p = f2.pivot_table(index="trial", columns="direction", values=metric)
        out[f"F2_{metric}_candidateJ_minus"] = {
            o: boot(p.candidate_J - p[o]) for o in ("natural_matched", "unrelated_J", "random_isotropic")}
    return out


# --------------------------------------------------------------------------- figures
def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9a9a9a")
    ax.tick_params(colors="#555555")
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(FIGS / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_validity(rows: list[dict]) -> None:
    labels = [r["run"] for r in rows]
    share = [r["nonfinite"] / r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(rows))
    ax.barh(y, share, color=BLUE, height=0.65)
    for i, r in enumerate(rows):
        ax.text(share[i] + 0.015, i, f"{r['nonfinite']}/{r['n']}", va="center", fontsize=9, color="#222222")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("share of swap trials with non-finite (NaN) output")
    ax.set_title("Which coordinate-swap runs produced valid numbers", loc="left")
    ax.grid(axis="x", color="#e6e6e6")
    style(ax)
    save(fig, "re_swap_validity.png")


def fig_b_alpha1() -> None:
    b = table("expB2_swap_report.csv")
    b = b[b.alpha == 1.0]
    order = [("baseline", "no edit"), ("random_swap", "random direction"),
             ("logitlens_swap", "logit-lens swap"), ("jlens_swap", "J-lens swap")]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (c, _) in enumerate(order):
        r = b[b.condition == c].candidate_rank.to_numpy()
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(r)), r, s=42, color=BLUE, alpha=0.75,
                   edgecolor="white", linewidth=0.8)
        med = np.median(r)
        ax.hlines(med, i - 0.28, i + 0.28, color="#191919", linewidth=2)
        ax.text(i + 0.31, med, f"{med:g}", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.invert_yaxis()
    ax.set_xticks(range(len(order)), [n for _, n in order])
    ax.set_ylabel("rank of the swapped-in candidate (1 = top)")
    ax.set_title("Experiment B at α=1: 20 answer/candidate pairs, line = median", loc="left")
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    save(fig, "re_expB_alpha1_rank.png")


def fig_c_contrasts() -> None:
    c = table("expC_modulation_trials.csv")
    p = c.pivot_table(index="concept", columns="condition", values="strength_cos")
    pairs = [("hold", "none", "hold − no instruction"),
             ("control_concept", "none", "hold a DIFFERENT concept − none"),
             ("suppress", "none", "“do not think about X” − none"),
             ("hold", "control_concept", "hold X − hold a different concept"),
             ("hold", "suppress", "hold X − “do not think about X”"),
             ("unrelated_task", "suppress", "keep X during task − “do not think about X”")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (a, b, _) in enumerate(pairs):
        d = (p[a] - p[b]).to_numpy()
        est, lo, hi = boot(d)
        ax.scatter(d, np.full(len(d), i), s=34, color=BLUE, alpha=0.45, edgecolor="white", linewidth=0.8)
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="D", color="#191919", capsize=4, markersize=6)
    ax.axvline(0, color="#777777", linewidth=1)
    ax.set_yticks(range(len(pairs)), [n for *_, n in pairs])
    ax.invert_yaxis()
    ax.set_xlabel("difference in mean cosine with X's J-lens directions")
    ax.set_title("Experiment C contrasts: dots = 6 concepts, diamond = mean, 95% CI", loc="left")
    ax.grid(axis="x", color="#e6e6e6")
    style(ax)
    save(fig, "re_expC_contrasts.png")


def fig_d_by_kind() -> None:
    d = table("expD_interventions.csv")
    p = d.pivot_table(index=["item", "kind"], columns="condition", values="answer_logprob").reset_index()
    kinds = ["two_hop", "arithmetic", "logic", "planning"]
    names = ["two-hop (n=8)", "arithmetic (n=12)", "logic (n=4)", "planning (n=4)"]
    series = [("ablate_intermediate_J", "ablate intermediate, J-lens", BLUE),
              ("ablate_intermediate_logitlens", "ablate intermediate, logit-lens", ORANGE),
              ("matched_norm", "matched-norm random removal", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.26
    for j, (c, label, color) in enumerate(series):
        vals = [float((p[p.kind == k][c] - p[p.kind == k].baseline).mean()) for k in kinds]
        x = np.arange(len(kinds)) + (j - 1) * w
        ax.bar(x, vals, width=w - 0.025, color=color, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi, v - 0.06 if v < -0.2 else 0.12, f"{v:+.2f}", ha="center",
                    va="top" if v < -0.2 else "bottom", fontsize=8)
    ax.axhline(0, color="#777777", linewidth=1)
    ax.set_xticks(range(len(kinds)), names)
    ax.set_ylim(-2.75, 0.55)
    ax.set_ylabel("change in log P(correct answer)")
    ax.set_title("Experiment D by task type", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    save(fig, "re_expD_by_kind.png")


def fig_e_transplant() -> None:
    g = graded_e()
    funcs = ["capital", "language", "currency", "continent"]
    series = [("replace_full_residual", "replace the whole residual", ORANGE),
              ("transplant_J", "transplant J-space part only", BLUE),
              ("transplant_unrelated_source", "J-space part from an unrelated word", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.26
    for j, (c, label, color) in enumerate(series):
        vals = [float(g[(g.function == f) & (g.condition == c)].success_A_answer.mean()) for f in funcs]
        x = np.arange(len(funcs)) + (j - 1) * w
        ax.bar(x, vals, width=w - 0.025, color=color, label=label)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=8)
    n = g[g.condition == "baseline"].groupby("function").size()
    ax.set_xticks(range(len(funcs)), [f"{f} (n={n[f]})" for f in funcs])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of trials answering for entity A")
    ax.set_title("Experiment E: transplanting entity A into a prompt about B", loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    save(fig, "re_expE_transplant.png")


def fig_lens_split_half() -> None:
    n = table("lens_numerics.csv")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axvspan(9.5, 25.5, color="#f0f0f0", zorder=0)
    ax.text(9.8, 1.24, "band used for every intervention (layers 10–25)", fontsize=8, color="#555555")
    ax.plot(n.layer, n.split_half_rel_diff, color=BLUE, linewidth=2, marker="o", markersize=4)
    for layer in (0, 10, 15, 20, 25):
        v = float(n.loc[n.layer == layer, "split_half_rel_diff"].iloc[0])
        ax.annotate(f"{v:.2f}", (layer, v), textcoords="offset points", xytext=(4, 7), fontsize=8)
    ax.set_ylim(0, 1.34)
    ax.set_xlabel("source layer")
    ax.set_ylabel("relative difference of J between halves")
    ax.set_title("Lens stability: odd-numbered vs even-numbered fitting prompts", loc="left")
    ax.grid(axis="y", color="#e6e6e6")
    style(ax)
    save(fig, "re_lens_split_half.png")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    validity = swap_validity()
    report = {"swap_validity": validity, "B_alpha1": exp_b_alpha1(), "C": exp_c(), "D": exp_d(),
              "E": exp_e(), "F": exp_f()}
    OUT.write_text(json.dumps(report, indent=2))
    fig_validity(validity)
    fig_b_alpha1()
    fig_c_contrasts()
    fig_d_by_kind()
    fig_e_transplant()
    fig_lens_split_half()
    for name in COPIED:
        shutil.copy2(RESULTS / "figures" / name, FIGS / name)
    print(f"wrote {OUT} and {len(list(FIGS.glob('*.png')))} figures to {FIGS}")


if __name__ == "__main__":
    main()
