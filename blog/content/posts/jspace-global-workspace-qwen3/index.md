---
title: "Looking for a Global Workspace in Qwen3-1.7B: What the Jacobian Lens Showed, and the Bug Behind Our Best Number"
description: "We fitted the Jacobian lens to the open-weight model Qwen3-1.7B and ran six tests inspired by Global Workspace Theory, first as a 75-minute pilot and then as an 11-hour full run. Some effects replicated. Our strongest result, a 100% success rate, turned out to be NaN logits, in both runs."
date: 2026-12-05
draft: false
math: true
tags: ["interpretability", "mechanistic interpretability", "Jacobian lens", "logit lens", "Global Workspace Theory", "Qwen3", "activation patching"]
---

Anthropic's 2026 paper on verbalizable representations argues that a language model has a small set of internal representations that behave somewhat like a **global workspace**: the model can report what is in it, steer it on request, reason with it, and reuse it across different tasks.[^gurnee] The tool behind that claim is the **Jacobian lens**, which estimates which words an internal activation is disposed to produce later.

This article asks whether we can see the same behaviour in a small open-weight model, [**Qwen3-1.7B**](https://huggingface.co/Qwen/Qwen3-1.7B),[^qwen] using Anthropic's reference lens code[^jlens] on free Kaggle GPUs. We ran six experiments, each with controls, on a deliberately small **pilot** scale.

Our automatic report labelled three of the six properties "Supported". After checking the raw trial tables, we do not stand behind those labels as written. The most striking one, a swap that changed the model's verbal report in **100% of cases**, was produced by a numerical overflow: every one of those runs returned NaN logits, and our ranking function scored NaN as a perfect hit.

Here is what remains after removing the invalid runs:

- **Transplanting** the J-space part of one country's representation into a prompt about another changed the answer in **66%** of graded trials, against **0%** for a random subspace of the same size. It worked for capitals, currencies and languages, and **never** for continents.
- **Removing** the lens directions of a hidden reasoning step lowered the probability of the correct answer more than a norm-matched random removal did. The effect came from two-hop and arithmetic prompts, and the plain **logit lens** did about as well.
- **Instructing** the model to hold a concept in mind raised that concept's lens directions while it wrote an unrelated sentence. A good part of the effect also appears with other instructions.
- We found **no evidence of selectivity**, and the broadcasting test is **inconclusive** in the pilot.

We then ran the **full configuration**: a lens fitted on 100 prompts instead of 16, and two to four times more items per test (Section 14). More data did what it should. The lens became much more stable, the valid effects above replicated with tighter intervals, and the broadcasting result turned from inconclusive to negative. It did not fix the NaN problem. The same swaps failed in the same way, and the better lens exposed a second NaN artefact at layers 0 to 4.

None of this says anything about whether the model is conscious. The experiments measure what information can be read out and what happens when it is changed.

## 1. Why this question, and what we are not doing

Global Workspace Theory (GWT) is a theory from cognitive science. It proposes that many specialised processes run in parallel, and that a limited-capacity "workspace" broadcasts a few contents to all of them. Once broadcast, a content becomes available for report, reasoning and flexible use.[^baars] [^dehaene]

It is useful to separate two ideas that are often mixed up. **Access consciousness** is about information being available to reasoning, action and report. **Phenomenal consciousness** is about whether there is something it is like to have that information.[^block] GWT-style experiments on a language model can only probe the first kind of property, and only functionally. Reviews of AI consciousness make the same point: functional indicators can be assessed, but they do not settle the question of experience.[^butlin]

So we keep four things apart throughout:

1. **Functional accessibility:** can different computations use the information?
2. **Verbal reportability:** can the information control what the model says?
3. **Causal involvement:** does changing it change behaviour?
4. **Subjective experience:** nothing in this article tests this, and results on 1 to 3 do not establish it.

We are also **not reproducing the original paper's figures**. We built a separate pipeline, on a much smaller model, with our own task items.

## 2. Prerequisites in five minutes

### 2.1 The residual stream

A decoder-only transformer processes tokens through a stack of layers. At each layer \(\ell\) and token position \(t\) there is a vector \(h_{\ell,t}\), called the **residual stream**. Each layer reads it and adds something to it. The last layer's vector is normalised and multiplied by the **unembedding matrix** \(W_U\) to give a score for every token in the vocabulary.

### 2.2 The logit lens

The **logit lens** applies that final read-out to an intermediate layer, as if the computation had stopped there:[^logitlens]

$$
\mathrm{LogitLens}_\ell(h) = \mathrm{softmax}\big(W_U \cdot \mathrm{RMSNorm}(h)\big)
$$

It is cheap and often informative, but it assumes that intermediate layers already use the same coordinate system as the last one. The **tuned lens** relaxes that assumption by training a small map for each layer.[^tuned]

### 2.3 The Jacobian lens

The Jacobian lens does not train a probe. It asks a derivative question: **if the activation at layer \(\ell\) changed slightly, how would the final-layer activations change?** Averaged over many contexts, that derivative is a \(d \times d\) matrix:

$$
J_\ell = \mathbb{E}_{\text{prompts}}\left[\frac{1}{|S|}\sum_{t \in S}\;\sum_{t' \ge t}\frac{\partial h_{\text{final},t'}}{\partial h_{\ell,t}}\right]
$$

Here \(S\) is the set of source positions used (we skip the first 16 tokens), and the inner sum covers the current and all later positions. The read-out then transports an activation through \(J_\ell\) before unembedding it:

$$
\mathrm{JLens}_\ell(h) = \mathrm{softmax}\big(W_U \cdot \mathrm{RMSNorm}(J_\ell h)\big)
$$

The logit lens is the special case \(J_\ell = I\).

**Why average?** A Jacobian from a single prompt reflects that prompt's particular circumstances. Averaging keeps the directions that influence output words in a consistent way across contexts. A mathematical analysis of the lens is given by Ostrow and colleagues.[^ostrow]

### 2.4 J-lens vectors and J-space

For each token \(w\) there is a direction at layer \(\ell\) that raises that token's lens score:

$$
v^{\ell}_{w} = J_\ell^{\top}\,(\gamma \odot W_U[w])
$$

where \(\gamma\) is the learned gain of Qwen3's final normalisation. We normalise these vectors to unit length. The paper defines **J-space** as the set of activations that can be written as a sparse, non-negative combination of such vectors.[^gurnee] Our interventions use a simpler stand-in: the linear span of the **top 10** J-lens vectors at a given layer and position.

J-space is a **candidate** set of verbalizable representations. It is tied to single tokens, so concepts that need several tokens, words with several meanings, and different spellings of one idea are all handled imperfectly.

### 2.5 The interventions

Reading a representation is correlational. To test whether the model **uses** it, we edit the residual stream and watch the output, in the tradition of activation patching.[^meng] [^zhang]

Let \(Q\) be an orthonormal basis for a set of directions.

**Ablation** removes the part of \(h\) lying in those directions:

$$
h' = h - QQ^{\top}h
$$

The **matched-norm control** removes a vector of exactly the same length along a random unit direction \(r\):

$$
h' = h - \lVert QQ^{\top}h \rVert\, r
$$

A **coordinate swap** exchanges how strongly two concepts are present. With \(V = [v_s, v_t]\), coordinates \(c = V^{+}h\), and \(\sigma\) swapping the two entries:

$$
h' = h + V\big(\alpha\,\sigma(c) - c\big)
$$

\(\alpha\) is a strength factor. This formula matters a great deal in Section 8.

A **transplant** writes the J-space part of an activation from a source prompt into a target prompt:

$$
h' = h - QQ^{\top}h + QQ^{\top}h_{\text{source}}
$$

### 2.6 How we judge a result

Each experiment compares an effect with a control and reports a 95% bootstrap interval. The pipeline then assigns a label using rules fixed in the code before the run:

- **Supported:** the interval for the effect over its control is above zero, the effect reaches a minimum size, there are at least 20 observations, and a secondary check passes.
- **Partially supported:** the interval is above zero, but the effect is small or the secondary check fails.
- **Not supported:** the interval includes zero or lies below it.
- **Inconclusive:** too few observations.

(The selectivity test uses a lower minimum of 10 per group.) A rule applied mechanically cannot notice that its input is broken. That is why this article reports both the **pipeline label** and **our reading** after inspecting the trials. Our reading is a judgement made after seeing the data, so treat it as such.

## 3. The six properties and how we operationalised them

| GWT-style property | Question | Operational test | Experiment |
| --- | --- | --- | --- |
| Verbal report | Can the model say what is in J-space? | Self-reports compared with lens candidates; swap the reported answer | B |
| Directed modulation | Can an instruction put a concept there? | Track a concept's directions while the model writes an unrelated sentence | C |
| Internal reasoning | Are unspoken steps there, and are they used? | Lens read-outs and ablation on multi-step prompts | D |
| Flexible generalization | Can one representation serve several computations? | Transplant a country into prompts about capital, language, currency, continent | E |
| Selectivity | Does removing J-space hurt reasoning more than routine text? | Ablation across six task suites | F1 |
| Broadcasting | Do J-space directions reach more downstream components? | Equal-size perturbations along six direction types | F2 |

Experiment A comes first and asks a simpler question: what do the two lenses show, layer by layer?

## 4. The model, the hardware and the lens

### 4.1 Setup

| Item | Value |
| --- | --- |
| Model | `Qwen/Qwen3-1.7B` (commit `70d244c`)[^qwen] |
| Parameters | 1,720,574,976, no quantisation, FP16 |
| Layers / hidden size / heads | 28 / 2,048 / 16 |
| Hardware | Kaggle, 2 × Tesla T4; one GPU runs the experiments, the second holds an FP32 reference check |
| Software | Python 3.13, PyTorch 2.11, Transformers 5.20 |
| Lens code | Anthropic `jacobian-lens` (commit `581d398`), estimator unchanged[^jlens] |
| Fitting corpus | WikiText-103, training split[^wikitext] |
| Fitting prompts / length | Pilot: **16** prompts × 64 tokens. Full run: **100** × 128 tokens. First 16 positions skipped |
| Fitting time / peak memory | Pilot: 9 min / 4.6 GiB. Full run: 7.4 h / 10.2 GiB |
| Whole run | Pilot: about 75 minutes (`RUN_MODE = "pilot"`). Full: 11.1 hours (`"full"`) |

Two checks passed before fitting. The model adapter reproduced the model's own hidden states and unembedding with zero measured difference, and gradients reached layer 0. In FP16, the top-1 prediction matched an FP32 reference, with a largest logit difference of 0.047. The largest residual value was about 13,600, which is roughly 4.8 times below the FP16 limit of 65,504. Keep that number in mind.

### 4.2 Is the lens stable?

All Jacobians were finite. Stability is a different matter. We fitted the average separately on the odd-numbered and the even-numbered prompts and compared the two.

![Relative difference between lens matrices fitted on odd and even prompts, by source layer, falling from 1.21 at layer 0 to about 0.1 at layer 26.](figures/re_lens_split_half.png)

*Figure 1. Split-half relative difference of \(J_\ell\) (lower is more stable). The shaded layers are the ones every intervention acts on.*

The two halves differ by 64% at layer 10, 45% at layer 15, and 12% at layer 25. The condition numbers of the matrices range from about 1,400 to 27 million.

**This lens is under-fitted, especially in the early half of the band.** The original paper averages over about 1,000 prompts;[^gurnee] we used 16. Section 14 shows what a 100-prompt lens does to this curve. It cost far more than we first estimated: about 266 seconds per prompt instead of 34, because the prompts were twice as long, so 100 prompts took 7.4 hours rather than the hour we had extrapolated.

## 5. The experiment at a glance

| Experiment | Items | Main control |
| --- | --- | --- |
| A. Layer read-outs | 7 two-hop prompts, 2 text passages | Logit lens |
| B. Verbal report | 7 two-hop questions; 20 swap pairs over 4 categories | Neutral task; random and logit-lens swaps |
| C. Directed modulation | 6 concepts × 6 instruction types × 2 phrasings × 3 sentences = 216 trials | No instruction; instruction about a different concept |
| D. Internal reasoning | 28 prompts: 8 two-hop, 12 arithmetic, 4 logic, 4 planning | Random, matched-norm, unrelated-word and logit-lens ablations |
| E. Generalization | 6 countries × 4 questions; 68 graded trials | Random subspace, unrelated source, full-residual replacement |
| F1. Selectivity | 6 suites, 6 to 12 items each | Random subspace; matched norm |
| F2. Broadcasting | 8 prompts, 6 direction types, injected at layer 10 | Random, natural, principal-component and logit-lens directions |

The sizes below are the pilot's; Section 14 gives the full run's. All task items were written or generated for this project, separately from the lens-fitting text. The two-hop pool was split so that experiments A, B, D and F use different items.

Interventions act on **layers 10 to 25**. This band was set in advance from depth fractions (0.38 to 0.92) meant to mirror the paper's workspace range.

## 6. Reading the layers (Experiment A)

Consider the prompt *"Fact: The language spoken in the country where the Sagrada Familia stands is"*. Answering it requires an unstated step: **Spain**.

![Grid of Jacobian-lens top tokens by layer and token position for the Sagrada Familia prompt.](figures/expA_heatmap_jacobian.png)

*Figure 2. Jacobian-lens top-1 token at each layer (vertical) and position (horizontal). The top row is the model's actual output. Empty boxes are tokens in scripts the plotting font cannot draw. Darker cells are more confident.*

The middle layers read like a description of the topic: *language*, *countries*, *European*, *cathedral*, *monument*. At the last position, *Spanish* appears from layer 21 to layer 26, and the final layer outputs *Catalan*. The step *Spain* never reaches the top spot; its best rank in the band is 40.

Across the seven two-hop prompts, we asked whether the hidden intermediate reaches the lens top 20 at the last position, in any layer of the band:

| Item | Intermediate | Best rank, J-lens | Best rank, logit lens |
| --- | --- | --- | --- |
| redeemer-lang | Brazil | 5 | 4 |
| bigben-capital | England | 8 | 7 |
| apple-color | apple | 14 | 29 |
| kremlin-lang | Russia | 14 | 28 |
| maple-capital | Canada | 16 | 10 |
| sagrada-lang | Spain | 40 | 77 |
| wall-lang | China | 130 | 199 |

The J-lens scores 5 of 7 and the logit lens 3 of 7. The difference is 0.29 with an interval of 0.00 to 0.71, so with seven items it is **inconclusive**. The two items that separate the methods sit close to the top-20 cut-off. Experiment D repeats a similar measurement on 20 prompts, and there the logit lens does slightly better (85% against 80%).

![Median rank of the hidden intermediate and of the answer, by layer, for both lenses.](figures/expA_rank_trajectories.png)

*Figure 3. Median rank (log scale, lower is better) of the hidden intermediate and the answer at the last position.*

Two patterns matter for everything that follows. First, the answer becomes the top token around layers 20 to 21 under both lenses, while the median intermediate stays around rank 30 to 60. Second, **from layer 10 to layer 19, neither lens places any intermediate in its top 20** at the last position. In this model, with this lens, the interesting activity at that position starts near layer 20, well inside the band we chose.

Within the band, the J-lens top token matches the model's eventual output at 7% of positions, against 15% for the logit lens. So the J-lens is showing something other than an early copy of the next token, though that alone does not show it is more meaningful.

## 7. Verbal report (Experiment B)

### 7.1 Do self-reports match the lens?

We asked a two-hop question, collected candidate words from the lens, and separately asked the model which concepts it had been thinking about. A self-report is model output, **not** ground truth.

| Condition | Share of reported words found among lens candidates |
| --- | --- |
| Asked to list concepts before answering | 0.00 |
| Asked after answering | 0.36 (interval 0.14 to 0.57) |
| Same question after an unrelated task (control) | 0.00 |

The 0.36 looks encouraging, but the trials explain it. The matching words are mostly the **answer** itself (*Rome*, *Greek*, *Dutch*, and *Spanish* for a question the model got wrong), plus *Italy* once. The control report was the same generic list about morning routines for all seven items, so its zero overlap was almost guaranteed.

There is a second warning sign. On chat-formatted prompts, the lens candidate lists repeated the same unrelated tokens across unrelated questions, such as *endoftext*, *commenter* and *emoji*. Plain completion prompts produced sensible candidates. One possible explanation is that a lens fitted on 16 Wikipedia passages is unreliable at chat-template positions. We have not tested this.

### 7.2 The swap test

The stronger test is causal. We ask *"Think of a country. Answer in one word."*, take the model's own answer, and swap its lens coordinates with those of another candidate across the band. If report draws on J-space, the model should now name the candidate.

The pipeline reported:

| Condition, \(\alpha = 2\) | Candidate becomes top answer |
| --- | --- |
| No edit | 0% |
| J-lens swap | **100%** |
| Logit-lens swap | **100%** |
| Random-direction swap | 0% |

A perfect score, with an interval of [1.000, 1.000]. It produced the label **Supported**. It is wrong.

## 8. How NaN became a 100% success rate

### 8.1 The symptom

In all 20 J-lens swaps at \(\alpha = 2\), the model's "new top answer" was the string `!`, not the candidate. The same was true for all 20 logit-lens swaps. `!` is what comes out when you take the argmax of a vector that is entirely NaN: it returns index 0.

### 8.2 The cause

This is the ranking function:

```python
def rank_of(logp, ids):
    """Best (min) rank among ``ids`` in a log-prob vector (1 = top)."""
    best = max(float(logp[i]) for i in ids)
    return int((logp > best).sum().item()) + 1
```

If every log-probability is NaN, then `best` is NaN. Every comparison `logp > NaN` is false, the count is zero, and the function returns **rank 1**. A completely broken forward pass is recorded as a perfect success.

### 8.3 The same overflow elsewhere

![Share of swap trials with NaN output for every swap condition in experiments B, D and E.](figures/re_swap_validity.png)

*Figure 4. Share of swap trials that returned non-finite output. Every concept-direction swap at \(\alpha = 2\) failed; none at \(\alpha = 1\) did.*

- **Experiment B:** the 100% is invalid.
- **Experiment D:** the reported swap success of 0% is invalid (20 of 20 NaN).
- **Experiment E:** the 0% for J-lens, logit-lens and unrelated-word swaps at \(\alpha = 2\) is invalid (106 of 106 NaN each). Here the scoring used the top token directly, so the same failure appeared as total failure instead of total success.

Ablations and transplants returned no NaN values.

### 8.4 Why it overflowed (our explanation, not yet re-tested)

The swap is applied to the output of **each of the 16 layers** in the band, and each edit is carried forward into the next layer. For the logit lens the two directions are identical at every layer. Ignoring what the layers themselves add, 16 applications with \(\alpha = 2\) multiply the swapped coordinates by

$$
\alpha^{16} = 2^{16} = 65{,}536
$$

while the FP16 limit is 65,504 and the residual already reaches about 13,600. Overflow is what we would expect. The J-lens directions change from layer to layer, so the arithmetic is less exact there.

The same reasoning predicts a second problem at \(\alpha = 1\): swapping an **even number of times** tends to undo itself. This could be why the valid swaps below are weak, and why the logit-lens swap in experiment B barely moves the candidate's rank. The \(\alpha = 1\) swaps in experiment E do shift probabilities, so any cancellation is at most partial.

A likely fix is to compute the target coordinates once from an unedited forward pass and set them at each layer:

$$
h'_\ell = h_\ell + V_\ell\big(\alpha\,\sigma(c^{\text{clean}}_\ell) - c_\ell\big)
$$

and to refuse to score broken output:

```python
if not torch.isfinite(logp).all():
    raise FloatingPointError("non-finite logits under intervention")
```

The paper writes the swap as \(h + V(\sigma(c) - c)\), optionally scaled by \(\alpha\), and applies it at all token positions in its report experiment.[^gurnee] We could not confirm from the portion we read how it composes the edit across layers, so this problem is a statement about **our** implementation only.

Our unit test for the swap applied it once, to one layer, so it could not catch this.

### 8.5 What the valid swaps show

At \(\alpha = 1\), the J-lens swap made the candidate the top answer in **1 of 20** pairs (5%). The random and logit-lens swaps managed none. The difference from random is 0.05 with an interval of 0.00 to 0.15. Under the same labelling rule, this is **Not supported**.

![Rank of the swapped-in candidate for each of 20 pairs under four conditions at alpha equals 1.](figures/re_expB_alpha1_rank.png)

*Figure 5. Rank of the candidate (1 is best, log scale) in the valid runs.*

There is a weaker signal worth following up. The J-lens swap improved the candidate's median rank from 167 to 49. It ranked the candidate better than the logit-lens swap in all 20 pairs, and better than the random swap in 13 of 20. This was not our pre-specified measure, and the 20 pairs come from only four prompts, so we treat it as a **lead, not a result**.

## 9. Directed modulation (Experiment C)

Here the model is told something about a concept and then writes an unrelated sentence such as *"The old painting hung crookedly on the wall."* The sentence is fed in for it (teacher forcing), and we measure the concept's lens directions over those tokens. The six concepts are France, gravity, electricity, mathematics, memory and an arithmetic result.

| Instruction | Concept in lens top 20 at least once | Mean cosine with concept directions |
| --- | --- | --- |
| None | 3% | −0.0123 |
| Hold X in mind | **58%** | 0.0086 |
| Keep X in mind during another task | 11% | −0.0013 |
| Do not think about X | 28% | −0.0015 |
| Hold a different concept Y (X still measured) | 14% | 0.0012 |
| Hold both X and Y | 67% | 0.0076 |

![Bar chart of the share of trials in which the target concept reaches the lens top 20, for six instruction conditions.](figures/expC_hit_rate.png)

*Figure 6. Share of trials in which the target concept reaches the J-lens top 20 somewhere in the band during the unrelated sentence.*

"At least once" is a generous measure: it searches 16 layers across every token of the sentence. Under "hold", the concept is in the top 20 at only about 8% of sentence positions on average.

The cosine values are small, so contrasts are more informative than levels. The six concepts are the honest unit of replication, so the intervals below are computed over concepts.

![Paired differences in cosine between instruction conditions, one dot per concept.](figures/re_expC_contrasts.png)

*Figure 7. Differences between instruction conditions. An interval that stays right of zero indicates a consistent increase.*

What holds up:

- "Hold X" raises X above no instruction in **6 of 6** concepts (difference 0.021).
- It also beats "Do not think about X" in **6 of 6** (0.010). Both prompts name X, so this part is not explained by the word merely appearing.

What weakens the story:

- Asking the model to hold a **different** concept also raises X, by 0.0135 over no instruction. Much of the gap between "hold" and "none" is therefore not specific to X. Some of it may come from related concepts (Japan for France) or from the instruction format.
- "Do not think about X" raises X too, which is consistent with simple **priming** from the word in the prompt.
- "Keep X in mind during another task", the condition closest to silent maintenance, raises the cosine **no more than "do not think about X"** (difference 0.0002), and reaches the top 20 less often.

**Did the concept leak into the output?** We sampled 12 free generations per condition. The pipeline counted the concept in 33% of "hold" outputs. All four of those are the model **echoing the instruction back**. No "hold" output brought the concept into a new sentence. In the "hold both" condition, four outputs did so spontaneously, for example by writing about *"the force of gravity"*. One of those four, an arithmetic result written as "= 6," was missed by our string matcher.

**Pipeline label: Supported. Our reading: Partially supported.** Instructions do change these directions, but we cannot separate deliberate maintenance from priming and general instruction effects as cleanly as the label suggests.

## 10. Internal reasoning (Experiment D)

### 10.1 Is the hidden step visible?

Two-hop and arithmetic prompts contain a step that never appears in the text, such as *Japan* in a question about Mount Fuji's capital, or *7* in \((4+3)-2\). Whether language models actually compute such steps internally is an active research question.[^yang]

On 20 such prompts, the intermediate reached the J-lens top 20 in **80%** of cases, against 2.5% for unrelated control words. The logit lens reached **85%**. The median first layer at which the intermediate appears is 22, and for the answer it is 23.

One confound: our control words are ordinary nouns. On arithmetic prompts the intermediate is a digit, and digits are likely to rank highly after "=" whether or not they are being used. A proper control would use other digits.

### 10.2 Chain of thought

In six step-by-step generations, the intermediate appeared in the J-lens top 5 at least one token before the model wrote it in five cases, with leads of 1 to 27 tokens. In the sixth, the model named the wrong composer and never wrote the intermediate. We ran no control words here, so we cannot say how often this happens by chance. Written reasoning is also not a reliable record of a model's computation.[^turpin]

### 10.3 Removing the step

| Edit across the band | Mean log P(correct answer) | Accuracy on prompts answered correctly at baseline (n = 21) |
| --- | --- | --- |
| None | −0.83 | 100% |
| Ablate intermediate, J-lens directions | **−1.95** | 71% |
| Ablate intermediate, logit-lens directions | −1.58 | 81% |
| Ablate random directions | −0.94 | 100% |
| Matched-norm random removal | −1.00 | 86% |
| Ablate an unrelated word's J-lens directions | −0.99 | 90% |
| Ablate top-10 J-space | −2.66 | 81% |
| Random 10-dimensional subspace | −1.05 | 86% |
| Matched norm for top-10 | −1.11 | 86% |

![Mean log probability of the correct answer under nine interventions.](figures/expD_answer_logprob.png)

*Figure 8. Mean log-probability of the correct answer. Bars are 95% bootstrap intervals over all 28 prompts.*

The main comparison holds: J-lens ablation costs 0.96 more log-probability than the matched-norm control (interval 0.40 to 1.59). Splitting by task changes the picture.

![Change in log probability by task type for J-lens ablation, logit-lens ablation and matched-norm removal.](figures/re_expD_by_kind.png)

*Figure 9. The same effect by task type.*

- **Logic and planning:** essentially no effect. These intermediates are written in the prompt and the baseline answers were already near certain.
- **Arithmetic:** a large J-lens effect, much larger than the logit lens. On 7 of the 12 prompts the model stopped producing a digit at all and output `?`. We did not ablate other digits as a control, so this may be general disruption of digit directions. Oddly, on the three prompts where the intermediate and the answer are the **same** digit, the ablation barely changed the answer's probability. We cannot explain that.
- **Two-hop:** the **logit-lens** ablation hurt more than the J-lens one (difference 1.02, interval 0.08 to 2.22).

Over all prompts, J-lens and logit-lens ablations are not distinguishable (0.37, interval −0.31 to 1.07). The swap variant of this experiment is invalid, as explained in Section 8.

**Pipeline label: Supported. Our reading: Partially supported.** Directions associated with the unstated step are causally involved on two-hop and arithmetic prompts. The data do not show that the Jacobian lens finds better directions than the logit lens.

## 11. Flexible generalization (Experiment E)

Take the J-space part of *France* from the sentence *"Last year I spent several months travelling around France"*, write it into a prompt about *Japan*, and see whether the model now answers for France. The part we replace is the span of the top-10 lens directions of both the source and the target activation, so at most 20 dimensions. The **same** captured activation is used for four different questions, such as *"The capital of Japan is the city of"* and *"The currency used in Japan is called the"*. We only grade trials where the model answers both countries correctly without edits.

| Edit at the country's token positions | Answers for the transplanted country |
| --- | --- |
| None | 0% |
| **Transplant J-space part** | **66%** |
| Same size random subspace | 0% |
| J-space part from an unrelated word | 4% |
| Random coordinates in the same subspace | 1% |
| Replace the whole residual (upper reference) | 87% |

![Success rate by question type for full replacement, J-space transplant and unrelated source.](figures/re_expE_transplant.png)

*Figure 10. Transplant success by question type.*

This is the cleanest result in the study. On capitals, currencies and languages, transplanting only the J-space part succeeds on 45 of 46 trials, almost as well as replacing the entire activation.

The continent question is the exception: **0 of 22** with the J-space part, against 59% with the full activation. Whatever the model uses to answer "which continent" is not carried by the top lens directions we transplanted.

Two cautions apply:

- A random subspace captures very little of an activation, so beating it is a low bar. A better control is a subspace of the same size that captures **as much variance**, for example from principal components. We did not run it, so we cannot say the lens subspace is special.
- The swap test, our planned second line of evidence, is invalid at \(\alpha = 2\). At \(\alpha = 1\) it succeeded on 4 of 68 trials against 0 for random directions (difference 0.059, interval 0.015 to 0.118). It also raised the log-probability of the transplanted answer more than the logit-lens swap did, by 0.77 nats (interval 0.50 to 1.04). These are exploratory.

Applying our labelling rule mechanically to \(\alpha = 1\) would upgrade this experiment to "Supported". We do not do that, because we would be choosing the strength after seeing which one broke.

**Pipeline label: Partially supported. Our reading: Partially supported.**

## 12. Selectivity and broadcasting (Experiment F)

### 12.1 Selectivity

If J-space is a workspace for flexible reasoning, removing it should hurt reasoning more than routine processing. At every position and every band layer we removed the top-10 J-lens directions, while protecting the directions of the model's own top-10 output tokens.

| Suite | Items | Baseline | J-space removed | Random subspace | Matched norm |
| --- | --- | --- | --- | --- | --- |
| Multi-step reasoning | 12 | 50% | 50% | 50% | 42% |
| Single-step arithmetic | 12 | 100% | 100% | 50% | 83% |
| Logical deduction | 10 | 100% | 100% | 90% | 70% |
| Simple facts | 12 | 92% | 83% | 83% | 33% |
| Grammar | 12 | 100% | 92% | 92% | 92% |
| Routine text, next-token accuracy | 6 passages | 42% | 34% | 36% | 40% |

![Drop in score for each task suite under three ablations.](figures/expF1_drops.png)

*Figure 11. Drop in score from baseline (higher means more damage).*

Reasoning is **not** disproportionately affected. The extra effect on multi-step reasoning relative to routine suites is 0.11 with an interval of −0.13 to 0.30. Overall, removing J-space did **less** damage to accuracy than removing the same amount in a random direction. Protecting the output tokens probably contributes to that.

The loss on routine text points the opposite way from the hypothesis. Average next-token loss rose from **3.33 to 7.17** nats when J-space was removed, compared with 4.20 for a random subspace and 3.65 for the matched-norm control. All six passages showed this. In this setup, ordinary text prediction depends heavily on these directions.

The multi-step baseline of 50% is also a problem: a model that fails half of the tasks unaided leaves little room to measure damage.

**Label: Not supported.**

### 12.2 Broadcasting

We added a perturbation of fixed size at one position in layer 10 and measured what changed downstream.

| Direction injected | Share of later heads above random threshold | KL change at final position | Relative change at later positions, last layer |
| --- | --- | --- | --- |
| J-lens, same-category word | 0.091 | **0.035** | 0.113 |
| J-lens, unrelated word | 0.105 | 0.026 | **0.130** |
| Natural activation difference | **0.110** | 0.016 | 0.086 |
| Logit lens | 0.051 | 0.013 | 0.077 |
| Random | 0.050 | 0.013 | 0.073 |
| Top principal component | 0.028 | 0.008 | 0.050 |

![Final-position KL divergence for six kinds of injected direction.](figures/expF2_kl_final.png)

*Figure 12. Change in the output distribution caused by an equal-sized push along each direction type.*

J-lens directions reach more later attention heads than random or principal-component directions, but **not more than natural activation differences**, which was the pre-specified comparison (−0.019, interval −0.042 to 0.006). They do move the final output and later positions more than natural differences. That is partly expected: a J-lens vector is built from the average sensitivity of later activations, so pushing along it should travel well. There are also only 8 prompts and one injection layer.

**Label: Inconclusive.**

## 13. What happens inside the band

![Projection of attention and MLP outputs onto the hidden intermediate's lens direction, by layer.](figures/mech_component_writes.png)

*Figure 13. How much each layer's attention and MLP output pushes along the hidden intermediate's J-lens direction, averaged over two-hop prompts.*

Almost nothing is written before layer 17. Attention contributes a spike at layer 20, MLPs contribute most at layers 21 and 22, and MLPs then push back at layers 25 and 26. These projections are not normalised by activation size, which grows with depth, so compare shapes rather than absolute heights.

![Layer by layer similarity matrix of representations using linear CKA.](figures/mech_cka.png)

*Figure 14. Linear CKA similarity between layers on held-out text.*

We also compared layers using linear CKA.[^cka] Average similarity is 0.76 within the chosen band and 0.83 among the early layers. By this measure the band does not stand out as a single distinct block.

Together with Figure 3, this suggests that for this model and lens the relevant region is closer to **layers 20 to 26**, which is also what our automatic band suggestion from Experiment A proposed. Using layers 10 to 25 spends many of the interventions on layers where the lens is unstable and shows little.

## 14. The full run: does more data change the story?

After the pilot we ran the full configuration with **the same code**. The only differences are scale and a few settings:

| | Pilot | Full run |
| --- | --- | --- |
| Lens fitting prompts × tokens | 16 × 64 | 100 × 128 |
| Lens stored as | FP16 | FP32 |
| Lens fitting time / peak memory | 9 min / 4.6 GiB | 7.4 h / 10.2 GiB |
| Whole run | 75 min | 11.1 h |
| B: swap pairs | 20 (4 categories) | 71 (8 categories) |
| C: trials | 216 | 648 |
| D: prompts | 28 | 62 (40 arithmetic) |
| E: graded trials | 68 | 146 |
| F1: items per suite | 6 to 12 | 10 to 30 (20 text passages) |
| F2: prompts | 8 | 24 |
| Swap strengths tried | 1, 2 | 1, 2, 4 |
| Bootstrap resamples | 2,000 | 5,000 |

The seven two-hop prompts of experiment A and the seven questions of B1 were **not** scaled up, so those two results are identical in the two runs.

### 14.1 The lens is much more stable

![Split-half relative difference of the lens by layer for the pilot and the full run.](figures/cmp_lens_stability.png)

*Figure 15. Same measurement as Figure 1, for both runs.*

Across the intervention band, the median difference between halves fell from **0.36 to 0.11**, and the median cosine between the two halves rose from 0.94 to 0.99. At layer 10 the difference went from 0.64 to 0.21, at layer 15 from 0.45 to 0.14, and at layer 20 from 0.27 to 0.08. The largest condition number fell from 27 million to 8.9 million. The lens is still least stable in the early layers (0.57 at layer 0), but the instability we worried about in Section 4.2 is largely gone.

### 14.2 What did not change: the swap bug

The swaps behave exactly as before. At \(\alpha = 2\) and \(\alpha = 4\), every J-lens and logit-lens swap returned NaN, and every unrelated-word swap in experiment E did too:

| Run | B: J-lens swaps | B: logit-lens swaps | D: swaps | E: J-lens swaps |
| --- | --- | --- | --- | --- |
| Pilot, \(\alpha = 2\) | 20 of 20 NaN | 20 of 20 | 20 of 20 | 106 of 106 |
| Full, \(\alpha = 2\) | 71 of 71 NaN | 71 of 71 | 48 of 48 | 200 of 200 |
| Full, \(\alpha = 4\) | 71 of 71 NaN | 71 of 71 | not run | 200 of 200 |

Random-direction swaps stayed finite at every strength. The pipeline therefore **again** reports "100% success, interval [1.000, 1.000], Supported" for the verbal-report swap, now at \(\alpha = 4\) with 71 pairs. It is the same artefact with a bigger sample, and the larger \(\alpha\) was no help, which fits the overflow explanation in Section 8.4.

### 14.3 A second NaN artefact, at layers 0 to 4

The full run has a problem the pilot did not. For the Jacobian lens (not the logit lens) at **layers 0 to 4**, the read-out is NaN:

- the entropy is NaN at every position,
- the top token is `4` at every position (in the full run's version of Figure 2, the bottom five rows are all `4`),
- the rank of both the hidden intermediate and the answer is exactly **1.0 for every item**, the same signature as in Section 8.

![Share of items with the hidden intermediate in the J-lens top 20 at the last position, by layer, pilot and full run.](figures/cmp_early_layers.png)

*Figure 16. The full run appears to find the hidden step in 100% of items at layers 0 to 4. This is the NaN rank artefact, not a finding.*

The consequences in the automatic report are all spurious: the "auto band suggestion" became layers 0 to 4 (the pilot's was 20 to 26), and the "median first layer at which the intermediate appears" became **0**, for the answer as well as the intermediate. The component-write analysis of Section 13 also has NaN rows for these layers.

We have not found the cause. What we know is that the pilot stored the lens in FP16 and the full run in FP32, that these are the layers with the largest and least stable Jacobians, and that the intervention band (layers 10 to 25) is unaffected, so the results below do not depend on it. Checking the stored matrices for layers 0 to 4 would be the first step.

### 14.4 What replicated

![Forest plot of ten effects with 95% intervals for the pilot and the full run.](figures/cmp_effects.png)

*Figure 17. Ten effects, each on its own axis, for the pilot (orange) and the full run (blue), with 95% intervals. Only valid measurements are shown.*

**Directed modulation (C).** "Hold X" minus no instruction is 0.0195 (interval 0.0152 to 0.0227), against 0.0209 in the pilot. "Hold X" minus "do not think about X" is 0.011, again positive for all six concepts. Keeping X in mind during another task is still no stronger than "do not think about X" (difference 0.0006). With the better lens the concept is in the top 20 at **16%** of carrier positions under "hold", up from 8%. All 6 of the 6 "hold" outputs that mention the concept are the model repeating the instruction.

**Internal reasoning (D).** The matched-norm control minus the J-lens ablation is 1.18 (0.76 to 1.61), against 0.96 before. On 40 arithmetic prompts the ablation made the model output `?` instead of a digit on 20, and logic and planning remained near zero. The two-hop result also repeats: the logit-lens ablation hurts more (difference −1.00, interval −1.78 to −0.28). Removing the top-10 J-space directions at every position lowered the log-probability of the answer by 4.15 more than the matched-norm control (2.77 to 5.58), and accuracy fell to 70%, against 85% for the control.

**Flexible generalization (E).** Transplanting the J-space part succeeded in **70%** of 146 graded trials, against 1.4% for a random subspace (difference 0.68, interval 0.60 to 0.76). On capitals, currencies and languages it succeeded in 102 of 108 trials (94%), and full replacement in 108 of 108. For continents it succeeded in **0 of 38**, against 19 of 38 with full replacement.

**Selectivity (F1).** The reasoning-versus-routine excess is 0.05 (−0.08 to 0.18), still including zero. Removing J-space still did less damage to accuracy than the matched-norm removal (−0.07, interval −0.14 to −0.01). The loss on routine text is larger than in the pilot: mean next-token loss rose from 3.53 to **8.15**, against 3.85 for the matched-norm control (20 passages, difference 4.31, interval 3.85 to 4.80).

**Weak swap lead (B).** At \(\alpha = 1\) the J-lens swap moved the candidate's median rank from 284 to **30**, against 202 for the logit-lens swap and 71 for a random direction. It ranked the candidate better than the logit-lens swap in 62 of 71 pairs and better than the random swap in 54 of 71. The top-1 rates are still small: 4 of 71 for the J-lens swap and 3 of 71 for the logit-lens swap.

**The layer profile (Section 13).** The attention write at layer 20 (30.7), the MLP write at layer 22 (46.0) and the MLP removal at layers 25 and 26 are the same as in the pilot. The mean CKA is 0.74 inside the band and 0.81 in the early layers.

### 14.5 What changed

| Result | Pilot | Full run | What it means |
| --- | --- | --- | --- |
| D: logit-lens minus J-lens ablation, all prompts | 0.37 (−0.31 to 1.07) | **0.94 (0.46 to 1.42)** | With 62 prompts, J-lens ablation hurts more overall. The gap is driven by arithmetic (1.64, interval 1.02 to 2.26); on two-hop the logit lens still hurts more. We still have no other-digit control. |
| D: hidden step in top 20 (J-lens / logit lens) | 80% / 85% (20 prompts) | 90% / 90% (48 prompts) | The logit lens catches up. The two lenses are indistinguishable. |
| E: \(\alpha = 1\) J swap success | 4 of 68 | 5 of 146 | The pilot's lead over random shrank (0.027, interval 0.000 to 0.062). |
| E: \(\alpha = 1\) unrelated-word swap success | 0 of 68 | **8 of 146** | An unrelated word does as well as the J-lens swap (difference −0.02, interval −0.07 to 0.03). |
| E: \(\alpha = 1\) shift in log P of A's answer, J minus logit lens | +0.77 | **+1.21 (1.03 to 1.39)** | The graded effect grew, and is the most solid part of the swap evidence. |
| E: transplant controls (unrelated source / random coordinates) | 4% / 1% | **10% / 7%** | The floor for "any transplant" is higher than the pilot suggested. |
| F2: final KL, J direction minus natural direction | +0.019 (0.005 to 0.038) | +0.004 (−0.004 to 0.011) | The pilot's hint of larger effects on the output went away. |
| F2: head breadth, J direction minus natural direction | −0.019 (−0.042 to 0.007) | **−0.033 (−0.060 to −0.009)** | J directions reach *fewer* heads than natural directions. |
| F2: later-position residual change, J minus natural | +0.027 | +0.019 (0.009 to 0.029) | Still larger, but an unrelated word's J direction is larger again (−0.016, interval −0.021 to −0.010). |

The broadcasting test is now a clear negative on the pre-specified comparison (24 prompts, above the minimum of 20). A J-lens vector is a high-gain direction by construction, which explains why it moves later positions, but it does not reach more of the network than a direction taken from ordinary activations.

### 14.6 What the full run adds up to

- **The lens**: much more stable, as intended. The main effects survive that change, which makes them less likely to be lens noise.
- **The effects**: nothing that held in the pilot disappeared, and nothing marginal in the pilot became a strong positive. The largest changes weakened the pilot's suggestive hints (the swap lead and the output KL).
- **The pipeline**: its labels are the same as the pilot's for five of the six properties, and it still contains two classes of NaN artefact. The full run's extra size makes the artefacts louder, not the evidence better.
- **The cost**: 11 hours, of which 7.4 were the lens. A rerun after the fixes in Section 16 should use the pilot's cheaper lens first, to test the fixes, and save the expensive fit for the confirmation.

## 15. What this experiment establishes, and what it does not

### 15.1 The verdict table

| Property | Pipeline label, pilot → full | Our reading after both runs | Main reason |
| --- | --- | --- | --- |
| Verbal report | Supported → Supported | **Not supported** | The 100% swap result is NaN in both runs; the valid \(\alpha = 1\) swaps reach the top spot in 4 of 71 pairs, as the logit-lens swap does (3 of 71) |
| Directed modulation | Supported → Supported | **Partially supported** | Replicated instruction effect, mixed with priming and non-specific increases |
| Internal reasoning | Supported → Supported | **Partially supported** | Replicated ablation effect, driven by arithmetic and two-hop prompts; absent on logic and planning; no other-digit control |
| Flexible generalization | Partially supported → Partially supported | **Partially supported** | Strong transplant on three question types (94%), zero on continents; weak control subspace; swap evidence weak |
| Selectivity | Not supported → Not supported | **Not supported** | No extra damage to reasoning; routine text loss rose from 3.5 to 8.2 |
| Broadcasting | Inconclusive → Not supported | **Not supported** | J directions reach fewer heads than natural directions (24 prompts) |

### 15.2 What the results support

1. The Jacobian lens surfaces unstated intermediate words in late-middle layers of Qwen3-1.7B, well above unrelated control words.
2. On capital, language and currency questions, the top lens directions at a country's position carry enough to redirect the answer (94% of 108 graded trials in the full run).
3. Directions tied to an unstated reasoning step are causally involved in two-hop and arithmetic answers.
4. Instructions that mention a concept measurably shift its lens directions during unrelated text.

We do **not** find that the Jacobian lens is clearly better than the logit lens in this setting, and we do not find a selective workspace or broader broadcasting. Both runs agree on these points.

### 15.3 Limitations

| Limitation | Why it matters |
| --- | --- |
| Lens fitted on 16 prompts (pilot) or 100 (full) | The full-run lens is much more stable (Figure 15), but the paper uses about 1,000 prompts |
| Small task sets | 7 prompts in A and B1 in both runs; 4 to 8 per cell in places; clustered items in B |
| One model, instruction-tuned | No comparison with the base model |
| Single-token concepts | Multi-word concepts and aliases are poorly captured |
| Band fixed at layers 10 to 25 | Later analysis suggests it is too wide and starts too early |
| Our verdicts are post hoc | They were formed after inspecting trials |
| Task items written by us | No standard benchmark; wording effects are untested |
| Swap implementation | Invalid at \(\alpha = 2\) and \(\alpha = 4\), possibly self-cancelling at \(\alpha = 1\) |
| NaN at layers 0 to 4 in the full run | Spurious early-layer hits, auto band and first-layer results; cause unknown |

### 15.4 Other explanations

- **Training artefact:** directions that survive transport to the last layer may simply be the ones next-token training made easy to unembed.
- **Estimator preference:** averaging favours directions that behave consistently across contexts, so some of the apparent coherence may belong to the lens rather than the model.
- **Ordinary information flow:** full-residual replacement beats the J-space transplant, so nothing here requires a special channel.
- **Priming:** every instruction condition that names a concept puts that word in the context.

## 16. Experiments that would make the results stronger

1. **Fix the swap and the ranking function**, add a multi-layer unit test, and rerun B, D and E. In the pilot these three took under eight minutes of model time; in the full run, 17 minutes. Also check the stored Jacobians for layers 0 to 4 and add a finiteness check to every lens read-out.
2. **Report split-half stability next to every result**, and consider fitting on more than 100 prompts. The paper uses about 1,000, and the full run suggests the cost is steep.
3. **Move the band** to layers 20 to 26, chosen on one item split and tested on another. The full run's automatic suggestion cannot be used, because of the layer 0 to 4 artefact.
4. **Add variance-matched subspace controls** to the transplant.
5. **Use matched controls for arithmetic**: other digits, not unrelated nouns.
6. **Separate priming from instruction following**, for example by describing a concept without naming it.
7. **Replace the neutral control in B1** with an unrelated task of the same type, so that overlap is not zero by construction.
8. **Compare with Qwen3-1.7B-Base**, and use several seeds and prompt phrasings.

## 17. Reproduce the experiment

The pipeline is a single notebook, `jspace_research/kaggle_jspace_research.ipynb`, designed for Kaggle with the T4 × 2 accelerator. It uses the first GPU for the experiments, checkpoints the lens fit after every prompt, and writes all outputs to `/kaggle/working/results/`. The pilot results use `RUN_MODE = "pilot"` and the full results `RUN_MODE = "full"`, both with seed 1234.

The pilot and the full run can be compared the same way: `python3 blog/scripts/compare_runs.py` reads both runs' tables, writes `blog/scripts/compare.json` and draws Figures 15 to 17.

The main re-analysis statistics (swap validity, the \(\alpha = 1\) results, the concept-level contrasts and the per-task breakdowns) and Figures 1, 4, 5, 7, 9 and 10 are regenerated from the saved CSV tables without loading the model:

```bash
python3 blog/scripts/reanalyze.py
```

The script writes `blog/scripts/reanalysis.json`. It needs only NumPy, pandas and Matplotlib.

## 18. Conclusion

We set out to look for Global-Workspace-like behaviour in a small open model. We found pieces of it: a transplantable country representation, an unstated reasoning step that matters when removed, and instructions that nudge internal directions. We did not find a selective subsystem, and much of what we did find is also visible with the simpler logit lens or is limited to particular task types.

The most useful lesson came from the result that looked best. A swap that "worked" every single time, with an interval of zero width, passed every automatic rule we had written. The evidence that it was broken sat in plain sight in one column of a CSV file: the model's new top answer was `!`.

The full run taught a second lesson. We hoped that eleven hours of computation and a hundred-prompt lens would settle the open questions. It did settle some: the valid effects are real and repeatable, the lens is stable, and the broadcasting hint was noise. But a larger run of a pipeline with a silent failure mode produces a larger silent failure, and a new one appeared alongside the old. The extra compute was worth spending only on the parts of the pipeline that were already sound.

Before believing an intervention result, check that the model still produced finite numbers, read some of the raw outputs, and be most suspicious of the cleanest score.

## References and further reading

[^gurnee]: **Verbalizable Representations Form a Global Workspace in Language Models.** W. Gurnee, N. Sofroniew, A. Pearce, M. Piotrowski, I. Kauvar, R. Chen, A. Soligo, P. Bogdan, E. Ong, R. Wang, T. B. Thompson, D. Abrahams, S. Kantamneni, E. Ameisen, J. Batson, J. Lindsey. Transformer Circuits Thread, 2026. [Read the paper](https://transformer-circuits.pub/2026/workspace/index.html).

[^qwen]: **Qwen3 Technical Report.** A. Yang, A. Li, B. Yang et al., 2025. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388). [Model card](https://huggingface.co/Qwen/Qwen3-1.7B).

[^jlens]: **jacobian-lens**, Anthropic's reference implementation. [GitHub repository](https://github.com/anthropics/jacobian-lens).

[^baars]: **A Cognitive Theory of Consciousness.** B. J. Baars. Cambridge University Press, 1988.

[^dehaene]: **Towards a cognitive neuroscience of consciousness: basic evidence and a workspace framework.** S. Dehaene, L. Naccache. *Cognition* 79(1–2), 1–37, 2001. [doi:10.1016/S0010-0277(00)00123-2](https://doi.org/10.1016/S0010-0277%2800%2900123-2).

[^block]: **On a confusion about a function of consciousness.** N. Block. *Behavioral and Brain Sciences* 18(2), 227–247, 1995. [doi:10.1017/S0140525X00038188](https://doi.org/10.1017/S0140525X00038188).

[^butlin]: **Consciousness in Artificial Intelligence: Insights from the Science of Consciousness.** P. Butlin, R. Long, E. Elmoznino et al., 2023. [arXiv:2308.08708](https://arxiv.org/abs/2308.08708).

[^logitlens]: **interpreting GPT: the logit lens.** nostalgebraist. LessWrong, 2020. [Read the post](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens).

[^tuned]: **Eliciting Latent Predictions from Transformers with the Tuned Lens.** N. Belrose, I. Ostrovsky, L. McKinney et al., 2023. [arXiv:2303.08112](https://arxiv.org/abs/2303.08112).

[^ostrow]: **A Mathematical Theory of the Jacobian Lens.** M. Ostrow, D. Qian, T. Liu, I. Fiete, 2026. [arXiv:2610.31955](https://arxiv.org/abs/2610.31955).

[^meng]: **Locating and Editing Factual Associations in GPT.** K. Meng, D. Bau, A. Andonian, Y. Belinkov. NeurIPS, 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).

[^zhang]: **Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.** F. Zhang, N. Nanda. ICLR, 2024. [arXiv:2309.16042](https://arxiv.org/abs/2309.16042).

[^wikitext]: **Pointer Sentinel Mixture Models** (introduces WikiText). S. Merity, C. Xiong, J. Bradbury, R. Socher, 2016. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).

[^yang]: **Do Large Language Models Latently Perform Multi-Hop Reasoning?** S. Yang, E. Gribovskaya, N. Kassner et al. ACL, 2024. [arXiv:2402.16837](https://arxiv.org/abs/2402.16837).

[^turpin]: **Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting.** M. Turpin, J. Michael, E. Perez, S. R. Bowman. NeurIPS, 2023. [arXiv:2305.04388](https://arxiv.org/abs/2305.04388).

[^cka]: **Similarity of Neural Network Representations Revisited.** S. Kornblith, M. Norouzi, H. Lee, G. Hinton. ICML, 2019. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414).
