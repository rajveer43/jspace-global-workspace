# J-space and Global-Workspace-like properties in an open-weight LM — automatic report

_Generated 2026-12-07T17:58:05.470637+00:00 · RUN_MODE = `full`_

**Scope.** This is an empirical interpretability study, not a consciousness-detection experiment. It distinguishes four things: (1) *functional accessibility* — information in a subspace can be used by many downstream computations; (2) *verbal reportability* — that information can control what the model says; (3) *causal computational involvement* — intervening on it changes behaviour; and (4) *subjective experience*. Results bearing on (1)–(3) do **not** establish (4). Nothing in this report should be read as evidence that the model is conscious, sentient, or has experiences.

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
- **hardware**: [{"index": 0, "name": "Tesla T4", "capability": "7.5", "total_gib": 14.56, "free_gib": 10.5, "allocated_gib": 3.64, "peak_allocated_gib": 3.69}, {"index": 1, "name": "Tesla T4", "capability": "7.5", "total_gib": 14.56, "free_gib": 14.39, "allocated_gib": 0.02, "peak_allocated_gib": 10.21}]
- **FP16 numerics check**: finite: True; max_abs_residual: 1.359e+04; fp16_headroom: 4.819; fp32_ref_device: cuda:1; top1_agreement: 1; max_logit_abs_diff: 0.0468

## B. Jacobian Lens information

Fitted with Anthropic's official `jlens` package (estimator unchanged: one forward pass on the prompt replicated `dim_batch` times, ⌈d/dim_batch⌉ backward passes with one-hot cotangents at every valid target position; mean over source positions after skipping the first `skip_first` positions).

- **n_prompts**: 100
- **sequence_length**: 128
- **fitting_parameters**: dim_batch: 8; skip_first: 16; target_layer: None; source_layers: None; save_dtype: float32
- **dataset**: source: Salesforce/wikitext/wikitext-103-raw-v1; split: train; seed: 1234; n_requested: 100; min_chars: 600; min_tokens: 128; dedup: sha1(normalised text); fallback: False; scanned: 1831; rejected_filter: 1415; duplicates: 0; too_short_tokens: 16; excluded: 0; pool_size: 400; n_selected: 100
- **fit_seconds_total**: 2.656e+04
- **peak_gpu_gib**: 10.21
- **jlens_commit**: 581d398613e5602a5af361e1c34d3a92ea82ba8e
- **timestamp_utc**: 2026-12-07T17:48:21.975936+00:00
- **all J_l finite**: True
- **condition number range**: 1.83e+03 – 8.88e+06
- **split-half relative difference (odd vs even prompts)**: median 0.168, max 0.568 (lower = more converged)
- **convergence (max relative change of running mean, last prompts)**: [0.0262, 0.0283, 0.0256]
- **workspace band used**: layers [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25] (paper_fraction); auto-band suggestion from Exp A: [0, 1, 2, 3, 4]

## C. Experimental findings

### A. Verbalizable space (J-lens vs logit lens)

**Hypothesis.** The Jacobian lens exposes coherent intermediate (not-yet-verbalized) concepts in mid layers more often than the logit lens.

**Method.** Residuals at every layer/position decoded with J-lens and logit lens; per-layer agreement with final output, entropy, top-1 persistence, cross-position cosine; latent-intermediate rank on two-hop prompts (split A).

**Observations.**

- Latent intermediate (never in the prompt) reaches lens top-20 somewhere in the band for 71% of items with the Jacobian lens vs 43% with the logit lens.
- In the band, the J-lens top-1 equals the model's eventual output token at 8% of positions (logit lens: 17%); the remainder are not next-token predictions.
- paper-fraction band 10-25.

**Quantitative results.**

- `intermediate_hit_rate_band_JL`: 0.7143
- `intermediate_hit_rate_band_LL`: 0.4286
- `JL_minus_LL`: 0.286 [0.000, 0.714]
- `auto_band_suggestion`: [0, 1, 2, 3, 4]
- `band_used`: [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
- `band_note`: paper-fraction band 10-25
- `model_two_hop_accuracy`: 0.7143
- `band_top1_equals_output_JL`: 0.07681
- `band_top1_equals_output_LL`: 0.1661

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

- `B1_overlap_by_condition`: explicit: 0.048 [0.000, 0.143]; neutral_control: 0.000 [0.000, 0.000]; post_hoc: 0.357 [0.143, 0.643]
- `B1_posthoc_minus_neutral`: 0.357 [0.143, 0.643]
- `B1_J_recall_ref_normal`: 0.4286
- `B1_report_mentions_intermediate_posthoc`: 0.4286
- `B2_alpha`: 4
- `B2_success_by_condition`: baseline: 0.000 [0.000, 0.000]; jlens_swap: 1.000 [1.000, 1.000]; logitlens_swap: 1.000 [1.000, 1.000]; random_swap: 0.000 [0.000, 0.000]
- `B2_jlens_minus_random`: 1.000 [1.000, 1.000]
- `B2_n_pairs`: 71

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

- Target-in-top-20 rate over the carrier span: none=3%, hold=61%, unrelated_task=11%, suppress=18%, control_concept=16%, dual=73%.
- Hold − none (cosine strength) = 0.0195 [0.0177, 0.0213]; hold − matched control concept = 0.0083 [0.0066, 0.0101].
- Suppress − none = 0.0085 [0.0074, 0.0098] (an instruction naming X may raise X even when it says to avoid X; this is a lexical-priming confound for all conditions).
- Output mention rates: none=0%, hold=33%, unrelated_task=0%, suppress=0%, control_concept=0%, dual=22%.

**Quantitative results.**

- `hit_rate_by_condition`: none: 0.028 [0.000, 0.065]; hold: 0.611 [0.519, 0.704]; unrelated_task: 0.111 [0.056, 0.176]; suppress: 0.176 [0.111, 0.250]; control_concept: 0.157 [0.093, 0.222]; dual: 0.731 [0.648, 0.815]
- `strength_by_condition`: none: -0.013 [-0.015, -0.012]; hold: 0.006 [0.004, 0.008]; unrelated_task: -0.004 [-0.006, -0.002]; suppress: -0.005 [-0.006, -0.004]; control_concept: -0.002 [-0.004, -0.000]; dual: 0.006 [0.004, 0.009]
- `output_mention_by_condition`: none: 0.000 [0.000, 0.000]; hold: 0.333 [0.111, 0.556]; unrelated_task: 0.000 [0.000, 0.000]; suppress: 0.000 [0.000, 0.000]; control_concept: 0.000 [0.000, 0.000]; dual: 0.222 [0.056, 0.444]
- `hold_minus_none_strength`: 0.020 [0.018, 0.021]
- `hold_minus_control_strength`: 0.008 [0.007, 0.010]
- `suppress_minus_none_strength`: 0.009 [0.007, 0.010]
- `hold_minus_dual_strength (interference)`: -0.000 [-0.002, 0.001]
- `hold_minus_none_hit`: 0.583 [0.491, 0.676]
- `n_trials`: 648

**Evidence label.** Supported — effect 0.020 [0.018, 0.021] > 0, >= 0.005, secondary criterion met (primary: hold > none; secondary: hold > matched control concept)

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

- Latent intermediates hit J-lens top-20 in the band (last 3 prompt positions) on 90% of items vs 1% for matched control words (logit lens: 90%).
- Ablating the intermediate's J-directions changes log P(answer) by -1.311 vs -0.131 for the matched-norm control; difference 1.180 [0.761, 1.612].
- Swapping the intermediate (alpha=2) produced the swapped-entity answer on 0% of swap items.
- CoT: intermediate in J-space >=1 token before emission in 88% of 16 runs.

**Quantitative results.**

- `D1_latent_inter_hit_rate_JL`: 0.8958
- `D1_latent_inter_hit_rate_LL`: 0.8958
- `D1_control_word_hit_rate`: 0.007812
- `D1_inter_minus_control`: 0.888 [0.797, 0.969]
- `D1_median_first_layer_inter`: 0
- `D1_median_first_layer_answer`: 0
- `D2_n`: 16
- `D2_early_hit_rate`: 0.875
- `D2_emitted_rate`: 0.9375
- `D3_logprob_by_condition`: baseline: -1.137 [-1.421, -0.862]; ablate_intermediate_J: -2.448 [-3.089, -1.825]; ablate_intermediate_logitlens: -1.513 [-1.910, -1.150]; random_direction: -1.183 [-1.497, -0.871]; matched_norm: -1.269 [-1.568, -0.968]; unrelated_J_direction: -1.390 [-1.756, -1.034]; jspace_topk: -5.466 [-7.045, -3.949]; topk_random_subspace: -1.439 [-1.891, -1.021]; topk_matched_norm: -1.314 [-1.600, -1.031]
- `D3_accuracy_on_baseline_correct`: baseline: 1.000 [1.000, 1.000]; ablate_intermediate_J: 0.725 [0.575, 0.850]; ablate_intermediate_logitlens: 0.800 [0.675, 0.925]; random_direction: 0.975 [0.925, 1.000]; matched_norm: 0.875 [0.775, 0.975]; unrelated_J_direction: 0.850 [0.725, 0.950]; jspace_topk: 0.700 [0.550, 0.825]; topk_random_subspace: 0.750 [0.625, 0.875]; topk_matched_norm: 0.850 [0.725, 0.950]
- `D3_matchednorm_minus_Jablation`: 1.180 [0.761, 1.612]
- `D3_random_minus_Jablation`: 1.265 [0.871, 1.687]
- `D3_topk_matched_minus_topk_J`: 4.152 [2.772, 5.583]
- `D3_swap_success`: 0
- `baseline_accuracy`: 0.6452

**Evidence label.** Supported — effect 1.180 [0.761, 1.612] > 0, >= 0.1, secondary criterion met (primary: J ablation hurts more than matched-norm; secondary: latent hit > control)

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

- Coordinate swap B->A (alpha=4.0) yields A's answer on 0% of graded trials vs 1% for a random direction.
- Transplanting A's J-space component (from a different context) into B's position yields A's answer on 70% vs 1% for a random subspace and 87% for full-residual replacement.
- Per-function transplant success: capital=87%, continent=0%, currency=97%, language=98%; 54% of (A,B) pairs succeed on >=2 functions.

**Quantitative results.**

- `n_graded_trials`: 146
- `success_by_condition`: baseline: 0.000 [0.000, 0.000]; swap_J_a4.0: 0.000 [0.000, 0.000]; swap_logitlens_a4.0: 0.000 [0.000, 0.000]; swap_random_a4.0: 0.007 [0.000, 0.021]; swap_unrelated_a4.0: 0.000 [0.000, 0.000]; transplant_J: 0.699 [0.623, 0.767]; transplant_random_subspace: 0.014 [0.000, 0.034]; transplant_unrelated_source: 0.096 [0.055, 0.144]; transplant_matched_random: 0.068 [0.027, 0.116]; replace_full_residual: 0.870 [0.815, 0.925]
- `swapJ_minus_swapRandom`: -0.007 [-0.021, 0.000]
- `transplantJ_minus_randomSubspace`: 0.685 [0.603, 0.760]
- `transplant_J_success_by_function`: capital: 0.8667; continent: 0; currency: 0.9722; language: 0.9762
- `fraction_pairs_generalizing_to_>=2_functions`: 0.5357

**Evidence label.** Partially supported — effect 0.685 [0.603, 0.760] > 0 but secondary criterion not met (primary: transplant_J > random subspace; secondary: swap_J > random swap)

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

- J-specific excess drop (J − matched-norm) is +0.051 [-0.078, +0.177] larger for multi-step reasoning than for routine text / grammar / simple facts.
- Mean drops by suite: arithmetic: J=+0.10, rand=+0.53, matched=+0.23; grammar: J=+0.10, rand=+0.03, matched=+0.10; logical_deduction: J=+0.00, rand=+0.10, matched=+0.30; multi_step_reasoning: J=+0.17, rand=+0.00, matched=+0.17; routine_text: J=+0.07, rand=+0.03, matched=+0.02; simple_factual: J=+0.27, rand=+0.13, matched=+0.43.
- Broadcast breadth (later heads exceeding the random-direction 95th percentile): candidate_J=0.07, unrelated_J=0.08, logit_lens=0.05, pca_top=0.04, natural_matched=0.10, random_isotropic=0.05. Comparison with pca_top / natural directions tests whether J directions are special or simply high-gain/high-variance directions.

**Quantitative results.**

- `F1_mean_drop_by_suite`: arithmetic: drop_jspace_topk: 0.1; drop_jspace_topk_light: 0.033; drop_random_subspace: 0.533; drop_matched_norm: 0.233; grammar: drop_jspace_topk: 0.1; drop_jspace_topk_light: 0.133; drop_random_subspace: 0.033; drop_matched_norm: 0.1; logical_deduction: drop_jspace_topk: 0; drop_jspace_topk_light: 0.1; drop_random_subspace: 0.1; drop_matched_norm: 0.3; multi_step_reasoning: drop_jspace_topk: 0.167; drop_jspace_topk_light: 0.167; drop_random_subspace: 0; drop_matched_norm: 0.167; routine_text: drop_jspace_topk: 0.067; drop_jspace_topk_light: 0.034; drop_random_subspace: 0.025; drop_matched_norm: 0.021; simple_factual: drop_jspace_topk: 0.267; drop_jspace_topk_light: 0.067; drop_random_subspace: 0.133; drop_matched_norm: 0.433
- `F1_selectivity_reasoning_minus_routine_excessJ`: 0.051 [-0.078, 0.177]
- `F1_J_minus_matched_norm_drop_all`: -0.074 [-0.136, -0.013]
- `F1_baseline_by_suite`: arithmetic: 1; grammar: 1; logical_deduction: 1; multi_step_reasoning: 0.4; routine_text: 0.365; simple_factual: 0.9
- `F2`: head_breadth: candidate_J: 0.070 [0.045, 0.099]; unrelated_J: 0.079 [0.055, 0.106]; logit_lens: 0.048 [0.032, 0.065]; pca_top: 0.038 [0.024, 0.054]; natural_matched: 0.103 [0.070, 0.139]; random_isotropic: 0.050 [0.033, 0.068]; kl_final: candidate_J: 0.024 [0.016, 0.032]; unrelated_J: 0.030 [0.021, 0.040]; logit_lens: 0.013 [0.007, 0.019]; pca_top: 0.012 [0.006, 0.019]; natural_matched: 0.020 [0.013, 0.027]; random_isotropic: 0.018 [0.011, 0.025]; final_resid_effect_later_pos: candidate_J: 0.091 [0.079, 0.103]; unrelated_J: 0.107 [0.096, 0.118]; logit_lens: 0.054 [0.044, 0.064]; pca_top: 0.040 [0.035, 0.046]; natural_matched: 0.071 [0.059, 0.084]; random_isotropic: 0.055 [0.046, 0.065]; candidateJ_minus_random_breadth: 0.020 [0.002, 0.040]; candidateJ_minus_natural_breadth: -0.033 [-0.059, -0.009]; candidateJ_minus_pca_breadth: 0.032 [0.006, 0.060]; unrelatedJ_minus_random_breadth: 0.029 [0.014, 0.046]
- `F1_label`: Not supported
- `F1_rationale`: effect 0.051 [-0.078, 0.177] includes or is below 0
- `F2_label`: Not supported
- `F2_rationale`: effect -0.033 [-0.059, -0.009] includes or is below 0

**Evidence label.** Not supported — F1: effect 0.051 [-0.078, 0.177] includes or is below 0; F2: Not supported — effect -0.033 [-0.059, -0.009] includes or is below 0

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

- Mean CKA within band = 0.74; within early layers = 0.81.

**Quantitative results.**

- `cka_within_band`: 0.7443
- `cka_within_early`: 0.8083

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
| Directed modulation | Controlled activation under instructions | hold_minus_none: 0.020 [0.018, 0.021] | Supported |
| Internal reasoning | Causal intervention on intermediates | matched_norm_minus_J_ablation: 1.180 [0.761, 1.612] | Supported |
| Flexible generalization | Representation transplantation | transplantJ_minus_random: 0.685 [0.603, 0.760] | Partially supported |
| Selectivity | Selective suppression (reasoning vs routine) | 0.051 [-0.078, 0.177] | Not supported |
| Broadcasting | Downstream causal influence vs matched directions | -0.033 [-0.059, -0.009] | Not supported |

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