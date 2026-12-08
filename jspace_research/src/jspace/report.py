"""Automatic research report (Markdown) from saved experiment records."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

DISCLAIMER = (
    "**Scope.** This is an empirical interpretability study, not a consciousness-detection experiment. "
    "It distinguishes four things: (1) *functional accessibility* — information in a subspace can be used by "
    "many downstream computations; (2) *verbal reportability* — that information can control what the model "
    "says; (3) *causal computational involvement* — intervening on it changes behaviour; and (4) *subjective "
    "experience*. Results bearing on (1)–(3) do **not** establish (4). Nothing in this report should be read as "
    "evidence that the model is conscious, sentient, or has experiences."
)

ALTERNATIVES = [
    ("Optimization-induced structure", "Directions that survive transport to the final layer may simply be the ones "
     "training made easy to unembed; workspace-like effects could be a by-product of next-token training."),
    ("Shared token directions", "Verbalizability may track directions shared with the unembedding (logit-lens "
     "directions are included as a control in B2, D3, E1 and F2)."),
    ("Estimator bias", "The averaged-Jacobian estimator may favour coherent, position-stable features (see the "
     "mathematical analysis by Ostrow et al., arXiv:2610.31955), in which case some 'coherence' would "
     "reflect the lens rather than the model. Not tested here."),
    ("Instruction tuning", "Qwen3-1.7B is post-trained; reportability may differ in Qwen3-1.7B-Base (future comparison)."),
    ("Ordinary residual flow", "Full-residual replacement (E2) and natural/PCA directions (F2) test whether effects "
     "need a special subspace or follow from ordinary residual-stream information flow."),
]

GWT_ROWS = [
    ("Verbal report", "Concept/report agreement + causal report swap", "B"),
    ("Directed modulation", "Controlled activation under instructions", "C"),
    ("Internal reasoning", "Causal intervention on intermediates", "D"),
    ("Flexible generalization", "Representation transplantation", "E"),
    ("Selectivity", "Selective suppression (reasoning vs routine)", "F1"),
    ("Broadcasting", "Downstream causal influence vs matched directions", "F2"),
]


def _fmt(v: Any) -> str:
    if isinstance(v, (list, tuple)) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v):
        return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    return str(v)


def build_report(cfg: dict, model_info: dict, hardware: dict, lens_meta: dict, numerics: list[dict],
                 results: dict[str, dict], extras: dict | None = None) -> str:
    extras = extras or {}
    rel = lambda p: os.path.relpath(p, cfg["paths"]["results_dir"])  # noqa: E731
    out: list[str] = []
    w = out.append
    w("# J-space and Global-Workspace-like properties in an open-weight LM — automatic report\n")
    w(f"_Generated {datetime.now(timezone.utc).isoformat()} · RUN_MODE = `{cfg['run_mode']}`_\n")
    w(DISCLAIMER + "\n")
    if cfg["model"]["model_id"].startswith("__"):
        w("> **WARNING: tiny random test model.** These numbers only exercise the code path and carry no "
          "scientific meaning.\n")
    if cfg["run_mode"] != "full":
        w(f"> Run mode `{cfg['run_mode']}` uses small samples; most labels are expected to be *Inconclusive*.\n")
    w("## A. Model information\n")
    for k in ("model_id", "revision", "commit", "architecture", "model_type", "n_params", "param_dtypes",
              "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
              "num_key_value_heads", "vocab_size", "tie_word_embeddings", "device"):
        w(f"- **{k}**: {model_info.get(k)}")
    w(f"- **hardware**: {json.dumps(hardware.get('gpus', []))}")
    if "numerics" in hardware:
        w(f"- **FP16 numerics check**: {_fmt(hardware['numerics'])}")
    w("")
    w("## B. Jacobian Lens information\n")
    w("Fitted with Anthropic's official `jlens` package (estimator unchanged: one forward pass on the prompt "
      "replicated `dim_batch` times, ⌈d/dim_batch⌉ backward passes with one-hot cotangents at every valid target "
      "position; mean over source positions after skipping the first `skip_first` positions).\n")
    for k in ("n_prompts", "sequence_length", "fitting_parameters", "dataset", "fit_seconds_total", "peak_gpu_gib",
              "jlens_commit", "timestamp_utc"):
        v = lens_meta.get(k)
        if k == "dataset" and isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items() if kk != "hashes"}
        w(f"- **{k}**: {_fmt(v) if not isinstance(v, (str, int)) else v}")
    if numerics:
        fin = all(r["finite"] for r in numerics)
        sh = [r.get("split_half_rel_diff") for r in numerics if r.get("split_half_rel_diff") is not None]
        w(f"- **all J_l finite**: {fin}")
        w(f"- **condition number range**: {min(r['condition_number'] for r in numerics):.3g} – "
          f"{max(r['condition_number'] for r in numerics):.3g}")
        if sh:
            w(f"- **split-half relative difference (odd vs even prompts)**: median {sorted(sh)[len(sh)//2]:.3f}, "
              f"max {max(sh):.3f} (lower = more converged)")
    if "fit_convergence" in extras:
        w(f"- **convergence (max relative change of running mean, last prompts)**: {extras['fit_convergence']}")
    health = extras.get("lens_health") or {}
    w(f"- **non-finite J_l entries (layer: count)**: {health.get('bad_layers') or 'none'}")
    w(f"- **non-finite lens read-outs seen by the experiments (layer: positions)**: "
      f"{health.get('nonfinite_seen') or 'none'}")
    nf = {f"{k}.{q}": r["quantitative"][q] for k, r in results.items() for q in r.get("quantitative", {})
          if "nonfinite" in q and r["quantitative"][q]}
    w(f"- **non-finite intervention trials excluded from statistics**: {nf or 'none'}")
    w(f"- **workspace band used**: layers {extras.get('band', '?')} ({cfg['lens']['band_mode']}); "
      f"auto-band suggestion from Exp A: {extras.get('auto_band')}\n")
    w("## C. Experimental findings\n")
    for key, r in results.items():
        w(f"### {r['name']}\n")
        w(f"**Hypothesis.** {r['hypothesis']}\n")
        w(f"**Method.** {r['method']}\n")
        w("**Observations.**\n")
        for o in r.get("observations", []):
            w(f"- {o}")
        w("\n**Quantitative results.**\n")
        for k, v in r.get("quantitative", {}).items():
            w(f"- `{k}`: {_fmt(v)}")
        w(f"\n**Evidence label.** {r.get('evidence')} — {r.get('rationale')}\n")
        if r.get("figures"):
            w("**Figures.** " + ", ".join(f"[{os.path.basename(f)}]({rel(f)})" for f in r["figures"]) + "\n")
        if r.get("tables"):
            w("**Tables.** " + ", ".join(f"`{os.path.basename(t)}`" for t in r["tables"]) + "\n")
        w("**Limitations.**\n")
        for lim in r.get("limitations", []):
            w(f"- {lim}")
        w("")
    w("## D. Global Workspace evaluation\n")
    w("Labels follow pre-specified rules (`jspace.metrics.evidence_label`): *Supported* requires the bootstrap CI "
      "of the primary effect vs its control to exclude 0, a minimum effect size, a minimum sample size and the "
      "secondary criterion; *Inconclusive* is used whenever n is below the threshold. Visual impressions never "
      "change a label.\n")
    w("| GWT property | Operational test | Result | Evidence strength |")
    w("|---|---|---|---|")
    for prop, test, key in GWT_ROWS:
        src = results.get("F") if key.startswith("F") else results.get(key)
        if src is None:
            w(f"| {prop} | {test} | not run | Inconclusive |")
            continue
        if key == "F1":
            lab, res = src.get("evidence_F1"), _fmt(src["tests"].get("F1_selectivity"))
        elif key == "F2":
            lab, res = src.get("evidence_F2"), _fmt(src["tests"].get("F2_candJ_vs_natural"))
        else:
            t = next(iter(src.get("tests", {}).items()), ("", ""))
            lab, res = src.get("evidence"), f"{t[0]}: {_fmt(t[1])}"
        w(f"| {prop} | {test} | {res} | {lab} |")
    w("\n## E. Alternative explanations considered\n")
    for name, text in ALTERNATIVES:
        w(f"- **{name}.** {text}")
    w("\n## F. Conclusion boundaries\n")
    w("Even where properties are labelled *Supported*, they show that a lens-defined subspace is functionally "
      "accessible, reportable and causally involved in computation in this model. These are functional, "
      "third-person properties; they do not establish subjective experience. Negative and inconclusive results "
      "are reported as found.\n")
    w("## References\n")
    w("- Anthropic (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* "
      "https://transformer-circuits.pub/2026/workspace/index.html")
    w("- Official Jacobian lens code: https://github.com/anthropics/jacobian-lens")
    w("- Ostrow, Qian, Liu, Fiete. *A Mathematical Theory of the Jacobian Lens.* https://arxiv.org/abs/2610.31955")
    w("- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B")
    text = "\n".join(out)
    with open(cfg["paths"]["report_path"], "w", encoding="utf-8") as fh:
        fh.write(text)
    return text
