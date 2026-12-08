# Mapping the verbalizable space of Qwen3-1.7B: J-space and Global-Workspace-like properties

**Research question.** Do open-weight language models develop internal *verbalizable* representations with the
functional properties of a Global Workspace, as described by Global Workspace Theory (GWT)?

This project applies the **Jacobian lens** (J-lens) from Anthropic's *Verbalizable Representations Form a Global
Workspace in Language Models* (2026) to `Qwen/Qwen3-1.7B`. It uses Anthropic's **official `jlens` implementation**
and runs six pre-registered-style experiments with controls. It is an empirical interpretability study, **not a
consciousness test**: functional accessibility, verbal reportability and causal involvement in computation do not
establish subjective experience, and the code never concludes otherwise.

## Scientific background (short)

* **GWT**: many specialised processors share a limited-capacity workspace. Content in the workspace is broadcast and
  becomes available for report, reasoning and flexible reuse. GWT is a theory of *access*, not of phenomenal
  experience.
* **Jacobian lens**: `lens_l(h) = W_U · RMSNorm(J_l h)` with `J_l = E[∂h_final/∂h_l]`, averaged over a pretraining-like
  corpus. The official estimator sums cotangents over all valid future target positions and averages over source
  positions after skipping the first 16 positions. The logit lens is the special case `J_l = I`.
* **J-space**: the span of sparse combinations of J-lens vectors `v_t^l = J_lᵀ(γ ⊙ w_t)`. It is a *candidate* set of
  verbalizable representations.

The notebook's introduction (section 1) gives the full explanation, including access vs phenomenal consciousness,
report vs representation, why Jacobians are averaged over contexts, and the limits of token-level readouts.

## Repository layout

```
kaggle_jspace_research.ipynb   main notebook (self-contained: embeds src/ and tests/ via %%writefile)
README.md  requirements.txt  config.json
src/jspace/
  config.py        defaults + RUN_MODE presets (smoke_test / pilot / full)
  env.py           seeds, GPU + memory reporting, OOM detection, ETA, versions
  modeling.py      model loading, quantization/arch verification, FP16-vs-FP32 numerics check, chat/generation
  lens_fit.py      official jlens adapter validation, resumable per-prompt fitting, OOM back-off, diagnostics, save/reload
  readout.py       J-lens / logit-lens readouts, J-lens directions, workspace band
  hooks.py         intervention hooks + component recorder (exact per-head decomposition)
  interventions.py projections, swaps, transplants, dynamic top-k J-space ablation, random / matched-norm controls
  data.py          WikiText corpora: filtering, dedup, token-length filter, seeded sampling, provenance, fallback
  tasks.py         controlled task sets with disjoint splits (A/B/D/F)
  metrics.py       precision/recall@K, overlap, rank correlation, CKA, KL, bootstrap CIs, evidence labels
  viz.py           matplotlib figures (PNG)
  report.py        automatic Markdown research report + GWT table
  experiments/     exp_a … exp_f, mech (optional mechanistic analysis)
tests/             20 unit tests (tiny random Qwen3 on CPU)
tools/build_notebook.py   regenerates the notebook from src/ and tests/
results/  checkpoints/    populated at runtime
```

## Running on Kaggle

1. Kaggle → **Create → New Notebook → File → Import Notebook** → upload `kaggle_jspace_research.ipynb`.
2. Right panel → **Session options**: Accelerator **GPU T4 x2**, **Internet ON**. Persistence "Files only" is recommended.
3. In the configuration cell set `RUN_MODE = "smoke_test"` for the first run, then **Run All**. The smoke run takes
   about 10 minutes. It verifies the model, adapter, gradients, a tiny lens fit, application and one visualization.
4. Switch to `RUN_MODE = "pilot"`. For an unattended run use **Save Version → Save & Run All (Commit)**. Outputs
   (lens, CSVs, figures, report) go to `/kaggle/working` and are kept as the version's output.
5. `RUN_MODE = "full"` (100 prompts × 128 tokens) usually fits in one session. If the fit reaches `max_fit_hours`
   (default 9 h), it stops cleanly with a checkpoint. To resume: add the previous version's output as an input
   (**Add Input → Your Work**), set `OVERRIDES["fit"]["resume_from_dir"] = "/kaggle/input/<name>/checkpoints"`,
   and run again.

Only `cuda:0` is used for the study. The two T4s are separate 16 GB devices, not one memory pool. If present,
`cuda:1` hosts a temporary FP32 copy of the model for the FP16 numerics check.

Local / other environments: `pip install -r requirements.txt` (on Kaggle, do not reinstall torch), then open the
notebook. `pytest tests` runs the unit tests on CPU.

## Model details

`Qwen/Qwen3-1.7B` (Apache-2.0): decoder-only, 28 layers, d_model 2048, 16 query / 8 KV heads (head_dim 128), vocab
151,936, tied embeddings, released in bf16. It is loaded from the original safetensors in **FP16** (T4 has no bf16
tensor cores). Jacobians are accumulated in **FP32** on CPU, and the official lens file is stored in FP16.

The notebook fails if it detects any `quantization_config`, any quantized Linear module, any non-FP16 parameter, the
wrong architecture or layer/width, or a parameter count outside 1.5–2.2 B. It records the resolved commit sha and
checks logit finiteness, FP16 headroom and FP32 agreement. Gradient checkpointing is not used. The official estimator
retains one forward graph for many backward passes, and at ≤128 tokens it fits in memory.

## Experiments

| | question | key measurement | main controls |
|---|---|---|---|
| A | How do verbalizable representations evolve across layers? Is the J-lens more coherent than the logit lens? | layer×position top-k, entropy, persistence, cross-position cosine, latent-intermediate rank | logit lens; actual output; next-token vs intermediate content |
| B | Verbal report | B1: J-candidates vs self-reports (explicit / post-hoc / neutral). B2: answer→candidate J-coordinate swap | neutral-task report; random-direction and logit-lens swaps |
| C | Directed modulation | concept rank/strength over a teacher-forced unrelated response; output mention rate | no instruction; suppress; matched control concept; dual-task interference |
| D | Internal reasoning | latent intermediates before the answer; CoT lead time; band ablation and swaps | matched control words; random, **matched-norm**, unrelated and logit-lens directions; random subspace |
| E | Flexible generalization | J-coordinate swap; cross-context transplant of the J-space component, tested on 4 functions | random subspace, unrelated source, matched random vector, full-residual replacement |
| F | Selectivity and broadcasting | F1: ablation drops across 6 suites. F2: per-head/MLP/residual effects of equal-norm perturbations | random subspace; matched norm; isotropic, natural and PCA-top directions; unrelated J; logit lens |

Every experiment saves item-level CSVs (not just aggregates), PNG figures and a JSON result record. The report labels
each GWT property as *Supported / Partially supported / Not supported / Inconclusive* using fixed rules
(`metrics.evidence_label`): a bootstrap CI vs control that excludes 0, a minimum effect size, a minimum n (default 20)
and a secondary criterion. With pilot-sized samples many rows will be *Inconclusive* by design.

## What was validated, and what still needs a real T4

Validated offline (CPU, with a tiny random-weight `Qwen3ForCausalLM` using the same module layout):

* All 20 unit tests pass. They include an **exact check of the official estimator against
  `torch.autograd.functional.jacobian`** (relative error < 1e-5), resume-equals-single-call fitting, `dim_batch`
  invariance, the J-lens readout vs the official `JacobianLens.apply`, our unembed vs the official one, the
  direction/logit identity, the per-head decomposition, hook cleanup, projection / matched-norm / swap / transplant
  algebra, and metrics and evidence labels.
* The whole notebook executes top-to-bottom with all experiments enabled (on the tiny model and the fallback corpus).

**Not yet run on a T4.** Hugging Face was not reachable from the build environment, so these need the real run:

* downloading Qwen3-1.7B and WikiText, FP16 numerics on real weights, and the FP32 reference on `cuda:1`;
* real fit throughput, memory, `dim_batch` choice and the OOM back-off;
* tokenization edge cases of the Qwen BPE: answer-token extraction, digits and multi-token entities (checked
  defensively in code; inspect `multi_token_targets` and baseline accuracies);
* the Qwen3 chat template with `enable_thinking=False`;
* the runtime of Exp F1's per-position ablation on 64-token routine passages.

## Known limitations

* Token-level verbalizability is a proxy: multi-token concepts are visible only through a first sub-token, and
  polysemy and aliases can create false hits.
* Self-reports from a 1.7B model are often generic or confabulated. They are compared with measurements, never
  treated as ground truth.
* Instructions in Exp C name the concept, so lexical priming is a confound (the suppress and matched-control
  conditions help diagnose it).
* `Qwen3-1.7B` is post-trained. Comparing with `Qwen3-1.7B-Base` (set `model.model_id`) is a natural extension.
* The workspace band is set a priori from the paper's fractional band (0.38–0.92 of depth). The `auto` option derives
  it from Exp A's held-out split.
* Alternative explanations are discussed in the report: optimization-induced structure, shared unembedding
  directions, the J-lens estimator's bias toward coherent features (Ostrow et al.), instruction tuning, and ordinary
  residual-stream information flow.

## References

* Anthropic (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* https://transformer-circuits.pub/2026/workspace/index.html
* Official code: https://github.com/anthropics/jacobian-lens (commit `581d398`)
* Ostrow, Qian, Liu, Fiete (2026). *A Mathematical Theory of the Jacobian Lens.* https://arxiv.org/abs/2610.31955
* Qwen3-1.7B: https://huggingface.co/Qwen/Qwen3-1.7B · WikiText-103: https://huggingface.co/datasets/Salesforce/wikitext
