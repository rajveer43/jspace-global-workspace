# J-space and Global-Workspace-like properties in an open-weight LM — automatic report

_Generated 2026-12-05T05:31:05.124257+00:00 · RUN_MODE = `pilot`_

**Scope.** This is an empirical interpretability study, not a consciousness-detection experiment. It distinguishes four things: (1) *functional accessibility* — information in a subspace can be used by many downstream computations; (2) *verbal reportability* — that information can control what the model says; (3) *causal computational involvement* — intervening on it changes behaviour; and (4) *subjective experience*. Results bearing on (1)–(3) do **not** establish (4). Nothing in this report should be read as evidence that the model is conscious, sentient, or has experiences.

> Run mode `pilot` uses small samples; most labels are expected to be *Inconclusive*.

## A. Model information

- **model_id**: Qwen/Qwen3-1.7B
- **revision**: main
- **commit**: 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
- **architecture**: Qwen3ForCausalLM
- **model_type**: qwen3
- **n_params**: 1720574976
- **param_dtypes**: ['torch.float16']
- **num_hidden_layers**: 28
- **hidden_size**: 2048
- **intermediate_size**: 6144
- **num_attention_heads**: 16
- **num_key_value_heads**: 8
- **vocab_size**: 151936
- **tie_word_embeddings**: True
- **device**: cuda:0
- **hardware**: [{"index": 0, "name": "Tesla T4", "capability": "7.5", "total_gib": 14.56, "free_gib": 8.9, "allocated_gib": 3.64, "peak_allocated_gib": 3.69}, {"index": 1, "name": "Tesla T4", "capability": "7.5", "total_gib": 14.56, "free_gib": 14.41, "allocated_gib": 0.01, "peak_allocated_gib": 6.43}]
- **FP16 numerics check**: finite: True; max_abs_residual: 1.359e+04; fp16_headroom: 4.819; fp32_ref_device: cuda:1; top1_agreement: 1; max_logit_abs_diff: 0.0468

## B. Jacobian Lens information

Fitted with Anthropic's official `jlens` package (estimator unchanged: one forward pass on the prompt replicated `dim_batch` times, ⌈d/dim_batch⌉ backward passes with one-hot cotangents at every valid target position; mean over source positions after skipping the first `skip_first` positions).

- **n_prompts**: 16
- **sequence_length**: 64
- **fitting_parameters**: dim_batch: 8; skip_first: 16; target_layer: None; source_layers: None; save_dtype: float16
- **dataset**: source: Salesforce/wikitext/wikitext-103-raw-v1; split: train; seed: 1234; n_requested: 16; min_chars: 600; min_tokens: 64; dedup: sha1(normalised text); fallback: False; scanned: 436; rejected_filter: 372; duplicates: 0; too_short_tokens: 0; excluded: 0; pool_size: 64; n_selected: 16
- **fit_seconds_total**: 539
- **peak_gpu_gib**: 4.568
- **jlens_commit**: 581d398613e5602a5af361e1c34d3a92ea82ba8e
- **timestamp_utc**: 2026-12-05T04:30:48.391876+00:00
- **all J_l finite**: True
- **condition number range**: 1.39e+03 – 2.69e+07
- **split-half relative difference (odd vs even prompts)**: median 0.517, max 1.209 (lower = more converged)
- **convergence (max relative change of running mean, last prompts)**: [0.2233, 0.1728, 0.1053]
- **workspace band used**: layers [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] (paper_fraction); auto-band suggestion from Exp A: [20, 21, 22, 23, 24, 25, 26]

## C. Experimental findings

### A. Verbalizable space (J-lens vs logit lens)

**Hypothesis.** The Jacobian lens exposes coherent intermediate (not-yet-verbalized) concepts in mid layers more often than the logit lens.

**Method.** Residuals at every layer/position decoded with J-lens and logit lens; per-layer agreement with final output, entropy, top-1 persistence, cross-position cosine; latent-intermediate rank on two-hop prompts (split A).

**Observations.**

- Latent intermediate (never in the prompt) reaches lens top-20 somewhere in the band for 71% of items with the Jacobian lens vs 43% with the logit lens.
- In the band, the J-lens top-1 equals the model's eventual output token at 7% of positions (logit lens: 15%); the remainder are not next-token predictions.
- paper-fraction band 10-25.

**Quantitative results.**

- `intermediate_hit_rate_band_JL`: 0.7143
- `intermediate_hit_rate_band_LL`: 0.4286
- `JL_minus_LL`: 0.286 [0.000, 0.714]
- `auto_band_suggestion`: [20, 21, 22, 23, 24, 25, 26]
- `band_used`: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
- `band_note`: paper-fraction band 10-25
- `model_two_hop_accuracy`: 0.7143
- `band_top1_equals_output_JL`: 0.07238
- `band_top1_equals_output_LL`: 0.155

**Evidence label.** Inconclusive — n=7 (< 20) or undefined CI; estimate=0.286

**Figures.** [expA_agree_final.png](figures/expA_agree_final.png), [expA_entropy.png](figures/expA_entropy.png), [expA_persistence.png](figures/expA_persistence.png), [expA_cross_position_cos.png](figures/expA_cross_position_cos.png), [expA_intermediate_hit.png](figures/expA_intermediate_hit.png), [expA_rank_trajectories.png](figures/expA_rank_trajectories.png), [expA_heatmap_jacobian.png](figures/expA_heatmap_jacobian.png), [expA_heatmap_logit.png](figures/expA_heatmap_logit.png)

**Tables.** `expA_layer_metrics.csv`, `expA_items.csv`

**Limitations.**

- Token-level readout: a concept counts only via its single-token surface forms.
- Few items; the comparison is about a readout method, not a GWT property.
- Two-hop items were written by hand; model accuracy on them bounds interpretability.

### B. Verbal report

**Hypothesis.** Information in J-space is available to verbal report: J-space content predicts, and causally controls, what the model reports.

**Method.** B1: compare lens-derived J-space candidates (band, last positions, prompt words excluded) with self-reported concepts under explicit / post-hoc / neutral-control conditions. B2: coordinate swap answer->candidate across the band in a one-word report task, vs random and logit-lens swaps.

**Observations.**

- Swapping the answer's J-lens coordinates for a candidate's made the candidate the top output in 100% of pairs (random-direction swap: 0%; logit-lens directions: 100%).
- Post-hoc self-reports overlap with J-space candidates at 0.36 vs 0.00 for the neutral-control report (same J-candidates, unrelated preceding task).
- Self-reports are generated text; agreement with J-space is correlational and can arise from the question wording itself (words of the question are excluded from both sides to limit this).

**Quantitative results.**

- `B1_overlap_by_condition`: explicit: 0.000 [0.000, 0.000]; neutral_control: 0.000 [0.000, 0.000]; post_hoc: 0.357 [0.143, 0.573]
- `B1_posthoc_minus_neutral`: 0.357 [0.143, 0.643]
- `B1_J_recall_ref_normal`: 0.4286
- `B1_report_mentions_intermediate_posthoc`: 0.4286
- `B2_alpha`: 2
- `B2_success_by_condition`: baseline: 0.000 [0.000, 0.000]; jlens_swap: 1.000 [1.000, 1.000]; logitlens_swap: 1.000 [1.000, 1.000]; random_swap: 0.000 [0.000, 0.000]
- `B2_jlens_minus_random`: 1.000 [1.000, 1.000]
- `B2_n_pairs`: 20

**Evidence label.** Supported — effect 1.000 [1.000, 1.000] > 0, >= 0.2, secondary criterion met (primary: B2 causal swap; secondary: B1 overlap > neutral control)

**Figures.** [expB1_overlap.png](figures/expB1_overlap.png), [expB2_swap_success.png](figures/expB2_swap_success.png)

**Tables.** `expB1_reports.csv`, `expB1_condition_agreement.csv`, `expB2_swap_report.csv`

**Limitations.**

- A 1.7B model's self-reports are often generic or confabulated.
- B2 tests report of a single-token answer; it does not test free introspection.
- Swap success can partly reflect output-logit steering rather than access by a report process; the logit-lens swap is included to gauge this.

### C. Directed modulation

**Hypothesis.** Instructions can raise and maintain a concept in J-space over an unrelated response without the concept being expressed in output.

**Method.** Teacher-forced carrier sentences after instruction variants; J-lens rank and cosine strength of the concept's token directions over the response span (band layers); free generation for output expression; paired bootstrap across (concept, phrasing, carrier).

**Observations.**

- Target-in-top-20 rate over the carrier span: none=3%, hold=58%, unrelated_task=11%, suppress=28%, control_concept=14%, dual=67%.
- Hold − none (cosine strength) = 0.0209 [0.0178, 0.0241]; hold − matched control concept = 0.0074 [0.0043, 0.0112].
- Suppress − none = 0.0108 [0.0084, 0.0132] (an instruction naming X may raise X even when it says to avoid X; this is a lexical-priming confound for all conditions).
- Output mention rates: none=0%, hold=33%, unrelated_task=0%, suppress=0%, control_concept=0%, dual=33%.

**Quantitative results.**

- `hit_rate_by_condition`: none: 0.028 [0.000, 0.083]; hold: 0.583 [0.417, 0.750]; unrelated_task: 0.111 [0.028, 0.222]; suppress: 0.278 [0.139, 0.417]; control_concept: 0.139 [0.028, 0.278]; dual: 0.667 [0.500, 0.833]
- `strength_by_condition`: none: -0.012 [-0.015, -0.010]; hold: 0.009 [0.005, 0.012]; unrelated_task: -0.001 [-0.005, 0.003]; suppress: -0.002 [-0.004, 0.001]; control_concept: 0.001 [-0.002, 0.005]; dual: 0.008 [0.004, 0.011]
- `output_mention_by_condition`: none: 0.000 [0.000, 0.000]; hold: 0.333 [0.083, 0.583]; unrelated_task: 0.000 [0.000, 0.000]; suppress: 0.000 [0.000, 0.000]; control_concept: 0.000 [0.000, 0.000]; dual: 0.333 [0.083, 0.583]
- `hold_minus_none_strength`: 0.021 [0.018, 0.024]
- `hold_minus_control_strength`: 0.007 [0.004, 0.011]
- `suppress_minus_none_strength`: 0.011 [0.008, 0.013]
- `hold_minus_dual_strength (interference)`: 0.001 [-0.002, 0.004]
- `hold_minus_none_hit`: 0.556 [0.389, 0.722]
- `n_trials`: 216

**Evidence label.** Supported — effect 0.021 [0.018, 0.024] > 0, >= 0.005, secondary criterion met (primary: hold > none; secondary: hold > matched control concept)

**Figures.** [expC_hit_rate.png](figures/expC_hit_rate.png), [expC_strength.png](figures/expC_strength.png), [expC_layer_profile.png](figures/expC_layer_profile.png), [expC_output.png](figures/expC_output.png)

**Tables.** `expC_modulation_trials.csv`, `expC_output_mentions.csv`

**Limitations.**

- Instruction text mentions X, so any elevation may be residual lexical priming rather than deliberate maintenance; the matched control concept controls instruction structure but not X's presence. Suppress-condition elevation is consistent with priming.
- Teacher forcing removes the model's own choice of output.
- Concept = union of a few single-token surface forms.

### D. Internal reasoning

**Hypothesis.** Intermediate reasoning steps are represented in J-space before they are verbalised, and those representations are causally involved in producing the answer.

**Method.** Lens readouts on multi-hop / arithmetic / logic / planning prompts; CoT lead-time analysis; band interventions (intermediate J-direction ablation vs random, matched-norm, unrelated, logit-lens; top-k J-space ablation vs random subspace and matched norm; swaps).

**Observations.**

- Latent intermediates hit J-lens top-20 in the band (last 3 prompt positions) on 80% of items vs 2% for matched control words (logit lens: 85%).
- Ablating the intermediate's J-directions changes log P(answer) by -1.118 vs -0.162 for the matched-norm control; difference 0.956 [0.396, 1.585].
- Swapping the intermediate (alpha=2) produced the swapped-entity answer on 0% of swap items.
- CoT: intermediate in J-space >=1 token before emission in 83% of 6 runs.

**Quantitative results.**

- `D1_latent_inter_hit_rate_JL`: 0.8
- `D1_latent_inter_hit_rate_LL`: 0.85
- `D1_control_word_hit_rate`: 0.025
- `D1_inter_minus_control`: 0.775 [0.581, 0.938]
- `D1_median_first_layer_inter`: 22
- `D1_median_first_layer_answer`: 23
- `D2_n`: 6
- `D2_early_hit_rate`: 0.8333
- `D2_emitted_rate`: 0.8333
- `D3_logprob_by_condition`: baseline: -0.833 [-1.218, -0.488]; ablate_intermediate_J: -1.951 [-2.910, -1.136]; ablate_intermediate_logitlens: -1.576 [-2.313, -0.934]; random_direction: -0.941 [-1.386, -0.545]; matched_norm: -0.995 [-1.431, -0.590]; unrelated_J_direction: -0.991 [-1.499, -0.565]; jspace_topk: -2.656 [-4.273, -1.294]; topk_random_subspace: -1.053 [-1.646, -0.536]; topk_matched_norm: -1.107 [-1.522, -0.724]
- `D3_accuracy_on_baseline_correct`: baseline: 1.000 [1.000, 1.000]; ablate_intermediate_J: 0.714 [0.524, 0.905]; ablate_intermediate_logitlens: 0.810 [0.619, 0.952]; random_direction: 1.000 [1.000, 1.000]; matched_norm: 0.857 [0.714, 1.000]; unrelated_J_direction: 0.905 [0.762, 1.000]; jspace_topk: 0.810 [0.619, 0.952]; topk_random_subspace: 0.857 [0.714, 1.000]; topk_matched_norm: 0.857 [0.714, 1.000]
- `D3_matchednorm_minus_Jablation`: 0.956 [0.396, 1.585]
- `D3_random_minus_Jablation`: 1.010 [0.492, 1.600]
- `D3_topk_matched_minus_topk_J`: 1.549 [0.297, 3.073]
- `D3_swap_success`: 0
- `baseline_accuracy`: 0.75

**Evidence label.** Supported — effect 0.956 [0.396, 1.585] > 0, >= 0.1, secondary criterion met (primary: J ablation hurts more than matched-norm; secondary: latent hit > control)

**Figures.** [expD_answer_logprob.png](figures/expD_answer_logprob.png), [expD_accuracy.png](figures/expD_accuracy.png)

**Tables.** `expD_emergence.csv`, `expD_interventions.csv`, `expD_cot_lead.csv`

**Limitations.**

- Causal effect != consciousness; it shows only computational involvement.
- Ablating token directions also removes any information aligned with them for unrelated reasons.
- Logic/planning intermediates appear in the prompt, so only two-hop/arithmetic test latency.
- The 1.7B model's baseline accuracy limits the number of informative items.

### E. Flexible generalization

**Hypothesis.** A single J-space representation of an entity can be reused by different downstream computations (capital, language, continent, currency).

**Method.** Paper-style J-lens coordinate swaps and cross-context transplants of the J-space component at the entity position, with random-subspace, unrelated-source, matched-random and full-residual controls. Trials graded only when the model answers both entities correctly at baseline.

**Observations.**

- Coordinate swap B->A (alpha=2.0) yields A's answer on 0% of graded trials vs 4% for a random direction.
- Transplanting A's J-space component (from a different context) into B's position yields A's answer on 66% vs 0% for a random subspace and 87% for full-residual replacement.
- Per-function transplant success: capital=100%, continent=0%, currency=100%, language=95%; 40% of (A,B) pairs succeed on >=2 functions.

**Quantitative results.**

- `n_graded_trials`: 68
- `success_by_condition`: baseline: 0.000 [0.000, 0.000]; swap_J_a2.0: 0.000 [0.000, 0.000]; swap_logitlens_a2.0: 0.000 [0.000, 0.000]; swap_random_a2.0: 0.044 [0.000, 0.103]; swap_unrelated_a2.0: 0.000 [0.000, 0.000]; transplant_J: 0.662 [0.544, 0.779]; transplant_random_subspace: 0.000 [0.000, 0.000]; transplant_unrelated_source: 0.044 [0.000, 0.103]; transplant_matched_random: 0.015 [0.000, 0.044]; replace_full_residual: 0.868 [0.779, 0.941]
- `swapJ_minus_swapRandom`: -0.044 [-0.103, 0.000]
- `transplantJ_minus_randomSubspace`: 0.662 [0.544, 0.765]
- `transplant_J_success_by_function`: capital: 1; continent: 0; currency: 1; language: 0.95
- `fraction_pairs_generalizing_to_>=2_functions`: 0.4

**Evidence label.** Partially supported — effect 0.662 [0.544, 0.765] > 0 but secondary criterion not met (primary: transplant_J > random subspace; secondary: swap_J > random swap)

**Figures.** [expE_success.png](figures/expE_success.png)

**Tables.** `expE_generalization.csv`

**Limitations.**

- Decoding the transplanted entity is not success; only the downstream answer is scored.
- If full-residual replacement works as well as J-space transplant, the effect is explained by ordinary residual information flow rather than a special subspace.
- Arguments and answers are single first tokens; shared first tokens are excluded.

### F. Selectivity and broadcasting

**Hypothesis.** F1: J-space ablation disproportionately impairs complex reasoning relative to routine processing. F2: J-space directions have broader downstream influence (more heads/MLPs/positions) than matched controls.

**Method.** F1: dynamic top-k J-space ablation over band vs random subspace / matched-norm removal across six suites. F2: single-site equal-norm perturbations along six direction types; per-head/MLP/residual effects at later positions and final-position KL.

**Observations.**

- J-specific excess drop (J − matched-norm) is +0.105 [-0.126, +0.299] larger for multi-step reasoning than for routine text / grammar / simple facts.
- Mean drops by suite: arithmetic: J=+0.00, rand=+0.50, matched=+0.17; grammar: J=+0.08, rand=+0.08, matched=+0.08; logical_deduction: J=+0.00, rand=+0.10, matched=+0.30; multi_step_reasoning: J=+0.00, rand=+0.00, matched=+0.08; routine_text: J=+0.08, rand=+0.06, matched=+0.02; simple_factual: J=+0.08, rand=+0.08, matched=+0.58.
- Broadcast breadth (later heads exceeding the random-direction 95th percentile): candidate_J=0.09, unrelated_J=0.10, logit_lens=0.05, pca_top=0.03, natural_matched=0.11, random_isotropic=0.05. Comparison with pca_top / natural directions tests whether J directions are special or simply high-gain/high-variance directions.

**Quantitative results.**

- `F1_mean_drop_by_suite`: arithmetic: drop_jspace_topk: 0; drop_jspace_topk_light: 0; drop_random_subspace: 0.5; drop_matched_norm: 0.167; grammar: drop_jspace_topk: 0.083; drop_jspace_topk_light: 0.083; drop_random_subspace: 0.083; drop_matched_norm: 0.083; logical_deduction: drop_jspace_topk: 0; drop_jspace_topk_light: 0; drop_random_subspace: 0.1; drop_matched_norm: 0.3; multi_step_reasoning: drop_jspace_topk: 0; drop_jspace_topk_light: 0.083; drop_random_subspace: 0; drop_matched_norm: 0.083; routine_text: drop_jspace_topk: 0.082; drop_jspace_topk_light: 0.042; drop_random_subspace: 0.058; drop_matched_norm: 0.024; simple_factual: drop_jspace_topk: 0.083; drop_jspace_topk_light: -0.083; drop_random_subspace: 0.083; drop_matched_norm: 0.583
- `F1_selectivity_reasoning_minus_routine_excessJ`: 0.105 [-0.126, 0.299]
- `F1_J_minus_matched_norm_drop_all`: -0.182 [-0.279, -0.089]
- `F1_baseline_by_suite`: arithmetic: 1; grammar: 1; logical_deduction: 1; multi_step_reasoning: 0.5; routine_text: 0.421; simple_factual: 0.917
- `F2`: head_breadth: candidate_J: 0.091 [0.066, 0.119]; unrelated_J: 0.105 [0.074, 0.137]; logit_lens: 0.051 [0.030, 0.074]; pca_top: 0.028 [0.023, 0.036]; natural_matched: 0.110 [0.084, 0.133]; random_isotropic: 0.050 [0.031, 0.071]; kl_final: candidate_J: 0.035 [0.020, 0.055]; unrelated_J: 0.026 [0.016, 0.036]; logit_lens: 0.013 [0.005, 0.021]; pca_top: 0.008 [0.003, 0.013]; natural_matched: 0.016 [0.009, 0.023]; random_isotropic: 0.013 [0.007, 0.018]; final_resid_effect_later_pos: candidate_J: 0.113 [0.094, 0.134]; unrelated_J: 0.130 [0.111, 0.153]; logit_lens: 0.077 [0.059, 0.094]; pca_top: 0.050 [0.045, 0.055]; natural_matched: 0.086 [0.070, 0.103]; random_isotropic: 0.073 [0.056, 0.093]; candidateJ_minus_random_breadth: 0.040 [0.014, 0.068]; candidateJ_minus_natural_breadth: -0.019 [-0.042, 0.006]; candidateJ_minus_pca_breadth: 0.062 [0.038, 0.090]; unrelatedJ_minus_random_breadth: 0.055 [0.030, 0.084]
- `F1_label`: Not supported
- `F1_rationale`: effect 0.105 [-0.126, 0.299] includes or is below 0
- `F2_label`: Inconclusive
- `F2_rationale`: n=8 (< 20) or undefined CI; estimate=-0.019

**Evidence label.** Not supported — F1: effect 0.105 [-0.126, 0.299] includes or is below 0; F2: Inconclusive — n=8 (< 20) or undefined CI; estimate=-0.019

**Figures.** [expF1_drops.png](figures/expF1_drops.png), [expF2_head_breadth.png](figures/expF2_head_breadth.png), [expF2_kl_final.png](figures/expF2_kl_final.png), [expF2_final_resid_effect_later_pos.png](figures/expF2_final_resid_effect_later_pos.png), [expF2_resid_profile.png](figures/expF2_resid_profile.png)

**Tables.** `expF1_selectivity.csv`, `expF2_broadcast.csv`, `expF2_head_effects_long.csv`

**Limitations.**

- Routine-text accuracy is averaged over many tokens, so it is less noisy than single-answer suites.
- Heads/MLPs are not cognitive modules; 'broadcast' here means measurable downstream influence.
- Attention-mediated spread to later positions is expected for any perturbation; only the comparison with matched directions is informative.
- Protecting clean top-10 output tokens is a heuristic to avoid directly suppressing answers.

### Mechanistic analysis (optional)

**Hypothesis.** There is an intermediate band of layers with distinctive representational structure.

**Method.** Linear CKA between layers on held-out text; per-layer J_l spectra; attention vs MLP writes onto the intermediate's J-direction.

**Observations.**

- Mean CKA within band = 0.76; within early layers = 0.83.

**Quantitative results.**

- `cka_within_band`: 0.7582
- `cka_within_early`: 0.8323

**Evidence label.** Descriptive — descriptive analysis; no hypothesis test

**Figures.** [mech_cka.png](figures/mech_cka.png), [mech_component_writes.png](figures/mech_component_writes.png), [mech_J_structure.png](figures/mech_J_structure.png)

**Tables.** `mech_cka.csv`, `mech_component_writes.csv`, `mech_lens_numerics.csv`

**Limitations.**

- CKA block structure is suggestive only; the band is set a priori (paper fraction) unless auto.

## D. Global Workspace evaluation

Labels follow pre-specified rules (`jspace.metrics.evidence_label`): *Supported* requires the bootstrap CI of the primary effect vs its control to exclude 0, a minimum effect size, a minimum sample size and the secondary criterion; *Inconclusive* is used whenever n is below the threshold. Visual impressions never change a label.

| GWT property | Operational test | Result | Evidence strength |
|---|---|---|---|
| Verbal report | Concept/report agreement + causal report swap | B2_jlens_minus_random: 1.000 [1.000, 1.000] | Supported |
| Directed modulation | Controlled activation under instructions | hold_minus_none: 0.021 [0.018, 0.024] | Supported |
| Internal reasoning | Causal intervention on intermediates | matched_norm_minus_J_ablation: 0.956 [0.396, 1.585] | Supported |
| Flexible generalization | Representation transplantation | transplantJ_minus_random: 0.662 [0.544, 0.765] | Partially supported |
| Selectivity | Selective suppression (reasoning vs routine) | 0.105 [-0.126, 0.299] | Not supported |
| Broadcasting | Downstream causal influence vs matched directions | -0.019 [-0.042, 0.006] | Inconclusive |

## E. Alternative explanations considered

- **Optimization-induced structure.** Directions that survive transport to the final layer may simply be the ones training made easy to unembed; workspace-like effects could be a by-product of next-token training.
- **Shared token directions.** Verbalizability may track directions shared with the unembedding (logit-lens directions are included as a control in B2, D3, E1 and F2).
- **Estimator bias.** The averaged-Jacobian estimator is known to favour coherent, position-stable features (Ostrow et al., arXiv:2610.31955), so 'coherence' partly reflects the lens rather than the model.
- **Instruction tuning.** Qwen3-1.7B is post-trained; reportability may differ in Qwen3-1.7B-Base (future comparison).
- **Ordinary residual flow.** Full-residual replacement (E2) and natural/PCA directions (F2) test whether effects need a special subspace or follow from ordinary residual-stream information flow.

## F. Conclusion boundaries

Even where properties are labelled *Supported*, they show that a lens-defined subspace is functionally accessible, reportable and causally involved in computation in this model. These are functional, third-person properties; they do not establish subjective experience. Negative and inconclusive results are reported as found.

## References

- Anthropic (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* https://transformer-circuits.pub/2026/workspace/index.html
- Official Jacobian lens code: https://github.com/anthropics/jacobian-lens
- Ostrow, Qian, Liu, Fiete. *A Mathematical Theory of the Jacobian Lens.* https://arxiv.org/abs/2610.31955
- Qwen3-1.7B model card: https://huggingface.co/Qwen/Qwen3-1.7B