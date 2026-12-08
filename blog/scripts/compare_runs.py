"""Compare the pilot run and the full run from their saved CSV tables (no model needed).

Writes ``compare.json`` and three figures into the Hugo page bundle.
Requires ``reanalyze.py`` (same folder) for the shared statistics helpers.

Usage:  python3 blog/scripts/compare_runs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import reanalyze as R

ROOT = R.ROOT
RUNS = {
    "pilot": ROOT / "jspace_research" / "results",
    "full": ROOT / "jspace_results_20261207_175820" / "results",
}
OUT = ROOT / "blog" / "scripts" / "compare.json"
BLUE, ORANGE = R.BLUE, R.ORANGE


def use(run: str) -> None:
    """Point the shared helpers at one run's tables."""
    R.TABLES = RUNS[run] / "tables"


def result_json(run: str, name: str) -> dict:
    return json.loads((RUNS[run] / f"result_{name}.json").read_text())


def e_transplant_stats() -> dict:
    g = R.graded_e()
    s = g.pivot_table(index=["function", "A", "B"], columns="condition", values="success_A_answer")
    non_cont = s.reset_index().query("function != 'continent'")
    cont = s.reset_index().query("function == 'continent'")
    return {
        "n_graded": int(len(s)),
        "transplantJ_minus_random_subspace": R.boot(s.transplant_J - s.transplant_random_subspace),
        "mean_success": s[["transplant_J", "replace_full_residual", "transplant_random_subspace",
                           "transplant_unrelated_source", "transplant_matched_random"]].mean().round(4).to_dict(),
        "three_functions_transplantJ": [int(non_cont.transplant_J.sum()), int(len(non_cont))],
        "three_functions_full": [int(non_cont.replace_full_residual.sum()), int(len(non_cont))],
        "continent_transplantJ": [int(cont.transplant_J.sum()), int(len(cont))],
        "continent_full": [int(cont.replace_full_residual.sum()), int(len(cont))],
        "alpha1_J_minus_unrelated_success": R.boot(s["swap_J_a1.0"] - s["swap_unrelated_a1.0"]),
        "alpha1_swap_counts": {c: int(s[c].sum()) for c in
                               ("swap_J_a1.0", "swap_logitlens_a1.0", "swap_random_a1.0", "swap_unrelated_a1.0")},
    }


def early_layer_artifact() -> dict:
    a = R.table("expA_layer_metrics.csv")
    t = a[(a.source == "two_hop") & (a.method == "jacobian")]
    hit = t.groupby("layer").intermediate_rank.apply(lambda s: float((s <= 20).mean()))
    nan_layers = sorted(int(x) for x in a[a.entropy.isna()].layer.unique())
    return {"hit_by_layer": hit.round(3).to_dict(), "nan_entropy_layers": nan_layers,
            "rank_is_1_layers": sorted(int(l) for l, g in t.groupby("layer") if (g.intermediate_rank == 1).all())}


def collect(run: str) -> dict:
    use(run)
    meta = json.loads((RUNS[run] / "run_metadata.json").read_text())
    lens = json.loads((RUNS[run] / "jacobian_lens_config.json").read_text())
    n = R.table("lens_numerics.csv")
    band = n[(n.layer >= 10) & (n.layer <= 25)]
    return {
        "run_mode": meta["run_mode"], "total_minutes": round(meta["total_minutes"], 1),
        "minutes_by_stage": {k: round(v["seconds"] / 60, 1) for k, v in meta["timings"].items() if "seconds" in v},
        "lens": {"n_prompts": lens["n_prompts"], "seq_len": lens["sequence_length"],
                 "fit_minutes": round(lens["fit_seconds_total"] / 60, 1), "peak_gib": round(lens["peak_gpu_gib"], 1),
                 "save_dtype": lens["fitting_parameters"]["save_dtype"],
                 "band_median_split_half_rel_diff": round(float(band.split_half_rel_diff.median()), 3),
                 "band_median_split_half_cosine": round(float(band.split_half_cosine.median()), 4),
                 "split_half_by_layer": n.set_index("layer").split_half_rel_diff.round(3).to_dict()},
        "swap_validity": R.swap_validity(), "B_alpha1": R.exp_b_alpha1(), "C": R.exp_c(), "D": R.exp_d(),
        "E": {**R.exp_e(), **e_transplant_stats()}, "F": R.exp_f(), "early_layers": early_layer_artifact(),
        "pipeline": {k: result_json(run, k)["quantitative"] for k in "ABCDEF"},
    }


# --------------------------------------------------------------------------- figures
def fig_lens(data: dict) -> None:
    fig, ax = R.plt.subplots(figsize=(8, 3.8))
    ax.axvspan(9.5, 25.5, color="#f0f0f0", zorder=0)
    for run, color, label in (("pilot", ORANGE, "pilot: 16 prompts × 64 tokens"),
                              ("full", BLUE, "full: 100 prompts × 128 tokens")):
        s = data[run]["lens"]["split_half_by_layer"]
        ax.plot([int(k) for k in s], list(s.values()), color=color, linewidth=2, marker="o", markersize=3.5, label=label)
    ax.set_xlabel("source layer")
    ax.set_ylabel("relative difference of J between halves")
    ax.set_title("Lens stability, pilot vs full (lower is more stable; shaded = intervention band)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", color="#e6e6e6")
    R.style(ax)
    R.save(fig, "cmp_lens_stability.png")


def fig_early(data: dict) -> None:
    fig, ax = R.plt.subplots(figsize=(8, 3.8))
    ax.axvspan(-0.5, 4.5, color="#fde3d6", zorder=0)
    ax.text(-0.2, 1.03, "full run: NaN lens output, every rank = 1", fontsize=8, color="#8a3a12")
    for run, color in (("pilot", ORANGE), ("full", BLUE)):
        s = data[run]["early_layers"]["hit_by_layer"]
        ax.plot([int(k) for k in s], list(s.values()), color=color, linewidth=2, marker="o", markersize=3.5, label=run)
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlabel("layer")
    ax.set_ylabel("share of 7 items with intermediate in top 20")
    ax.set_title("Experiment A, Jacobian lens: hidden step in top 20 at the last position", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.grid(axis="y", color="#e6e6e6")
    R.style(ax)
    R.save(fig, "cmp_early_layers.png")


def forest_rows(data: dict) -> list[tuple[str, dict[str, list[float]]]]:
    def pick(f) -> dict[str, list[float]]:
        return {run: f(data[run]) for run in RUNS}

    return [
        ("C: hold − no instruction (cosine)", pick(lambda d: d["C"]["strength_cos"]["hold-none"]["ci_over_concepts"])),
        ("C: hold − “do not think about X” (cosine)", pick(lambda d: d["C"]["strength_cos"]["hold-suppress"]["ci_over_concepts"])),
        ("D: matched-norm − J-lens ablation (Δ log P)", pick(lambda d: d["D"]["matched_minus_J"])),
        ("D: logit-lens − J-lens ablation (Δ log P)", pick(lambda d: d["D"]["logitlens_minus_J"])),
        ("E: transplant J − random subspace (success)", pick(lambda d: d["E"]["transplantJ_minus_random_subspace"])),
        ("E: α=1 J swap − logit swap (Δ log P of A)", pick(lambda d: d["E"]["alpha1_J_minus_logitlens_logp"])),
        ("B: α=1 random − J swap (log10 rank)", pick(lambda d: d["B_alpha1"]["log10_rank_random_swap_minus_jlens"])),
        ("F1: reasoning − routine excess drop", pick(lambda d: d["pipeline"]["F"]["F1_selectivity_reasoning_minus_routine_excessJ"])),
        ("F2: J − natural direction, head breadth", pick(lambda d: d["F"]["F2_head_breadth_candidateJ_minus"]["natural_matched"])),
        ("F2: J − natural direction, final KL", pick(lambda d: d["F"]["F2_kl_final_candidateJ_minus"]["natural_matched"])),
    ]


def fig_forest(data: dict) -> None:
    rows = forest_rows(data)
    fig, axes = R.plt.subplots(len(rows), 1, figsize=(8, 1.0 * len(rows) + 0.6))
    for ax, (label, vals) in zip(axes, rows):
        lo = min(v[1] for v in vals.values())
        hi = max(v[2] for v in vals.values())
        pad = 0.15 * (hi - lo) + 1e-9
        for y, (run, color) in enumerate((("pilot", ORANGE), ("full", BLUE))):
            est, l, h = vals[run]
            ax.errorbar(est, y, xerr=[[est - l], [h - est]], fmt="o", color=color, capsize=3, markersize=5)
        ax.axvline(0, color="#777777", linewidth=1)
        ax.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
        ax.set_ylim(-0.7, 1.7)
        ax.set_yticks([])
        ax.set_title(label, loc="left", fontsize=8.5, pad=2)
        ax.tick_params(labelsize=8)
        R.style(ax)
    axes[0].plot([], [], "o", color=ORANGE, label="pilot")
    axes[0].plot([], [], "o", color=BLUE, label="full")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.9))
    fig.tight_layout()
    R.save(fig, "cmp_effects.png")


def main() -> None:
    R.FIGS.mkdir(parents=True, exist_ok=True)
    data = {run: collect(run) for run in RUNS}
    OUT.write_text(json.dumps(data, indent=2, default=str))
    fig_lens(data)
    fig_early(data)
    fig_forest(data)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
