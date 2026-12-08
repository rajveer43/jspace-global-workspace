"""Build ``kaggle_jspace_research.ipynb`` from ``src/`` and ``tests/``.

The notebook is self-contained: the ``jspace`` package and its unit tests are
embedded as ``%%writefile`` cells, so nothing has to be copied to Kaggle by hand.
Run:  python tools/build_notebook.py
"""

from __future__ import annotations

import glob
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str, tags: list[str] | None = None) -> None:
    c = nbf.v4.new_code_cell(text.strip())
    if tags:
        c.metadata["tags"] = tags
    cells.append(c)


# =========================================================================== intro
md(r"""
# Mapping the verbalizable space of Qwen3-1.7B: is J-space a Global Workspace?

**Research question.** Do open-weight language models develop internal *verbalizable* representations that show
the functional properties of a Global Workspace (as described by Global Workspace Theory)?

This notebook is an independent, reproducible pipeline inspired by Anthropic's *Verbalizable Representations Form a
Global Workspace in Language Models* (2026). It fits the **Jacobian lens** with Anthropic's **official `jlens`
implementation** on `Qwen/Qwen3-1.7B` (FP16 safetensors, no quantization) and runs six pre-specified experiments
with controls. It does not try to reproduce the paper's figures.

> **This is an interpretability study, not a consciousness test.** Functional accessibility, verbal reportability
> and causal involvement in computation are measured here. None of them establishes subjective experience, and the
> notebook never concludes that the model is conscious, sentient or has experiences.

**How to run.** Set `RUN_MODE` in the configuration cell (`smoke_test` → `pilot` → `full`). Every stage checkpoints to
`/kaggle/working`. The final report is written to `/kaggle/working/results/research_report.md`.
""")

md(r"""
## 1. Scientific foundations

**Global Workspace Theory (GWT).** GWT (Baars; Dehaene & Changeux) describes cognition as many specialised processors
plus a limited-capacity *workspace*. Content that enters the workspace is **broadcast** to all processors, so it
becomes available for report, reasoning, planning and flexible reuse. GWT is a theory of **access**. It names
functional signatures: reportability, voluntary (top-down) control, use in multi-step reasoning, flexible
generalisation, selectivity (routine processing does not need the workspace) and global broadcast.

**Access vs phenomenal consciousness.** Block's distinction separates *access consciousness* (information is available
for reasoning, report and control of behaviour) from *phenomenal consciousness* (there is something it is like to have
the state). Functional tests like the ones below can at best speak to access-like organisation. They are silent on
phenomenal experience.

**Verbal report vs internal representation.** A model's *self-report* is generated text. It is a behaviour to be
explained, not a measurement of the model's internal state. Here, internal states are measured independently through
activations and the lens, and then *compared* with reports.

**Jacobian.** For a map $f:\mathbb{R}^d\to\mathbb{R}^d$, the Jacobian $\partial f/\partial x$ is the matrix of first
derivatives. It is the best local linear approximation of how a small change in $x$ moves $f(x)$. For the residual
stream, $\partial h_{\text{final}}/\partial h_\ell$ describes how a perturbation at layer $\ell$ propagates to the final
layer, through all later attention and MLP blocks and across later positions.

**Logit lens vs Jacobian lens.** The logit lens decodes an intermediate residual directly,
$\text{logits}=W_U\,\mathrm{norm}(h_\ell)$. This assumes that intermediate layers already use the final layer's basis,
which often fails in early and middle layers. The Jacobian lens first *transports* $h_\ell$ into the final-layer basis
with the context-averaged Jacobian:

$$J_\ell=\mathbb{E}\!\left[\frac{\partial h_{\text{final}}}{\partial h_\ell}\right],\qquad
\text{lens}_\ell(h)=W_U\,\mathrm{RMSNorm}(J_\ell\,h).$$

The official estimator injects one-hot cotangents at *every valid target position at once*. The gradient at source
position $p$ is therefore $\sum_{p'\ge p}\partial h_{\text{final}}[p']/\partial h_\ell[p]$, which is averaged over
source positions (after skipping the first 16 attention-sink positions) and over prompts. Cost per prompt: one
forward pass and $\lceil d/\text{dim\_batch}\rceil$ backward passes ($d=2048$ for Qwen3-1.7B).

**Why average over contexts?** A per-input Jacobian mixes the meaning of a direction with that one context's
nonlinear gating. The average over a broad pretraining-like corpus keeps the transport that is *consistent across
contexts*: directions that reliably affect what the model is disposed to say. This is also why the lens tends to
prefer coherent, position-stable features (Ostrow et al., 2026), a property to keep in mind as a possible bias.

**J-space.** For token $t$, the J-lens vector at layer $\ell$ is $v_t^\ell=J_\ell^{\top}(\gamma\odot w_t)$, where $w_t$
is its unembedding row and $\gamma$ the final RMSNorm gain. Lens logits are exactly $\langle v_t^\ell,h\rangle/\mathrm{rms}(J_\ell h)$.
*J-space* is the set of sparse combinations of these vectors: a **candidate** set of verbalizable representations.
It is not an established measurement of anything experiential.

**Internal activations vs generated output.** The lens reads what an activation is *disposed* to make the model say.
Many lens readouts in middle layers are never produced as output. Each experiment separates (i) the final next-token
prediction (the "motor" regime), (ii) intermediate concepts in J-space and (iii) text actually generated.

**Limits of token-level verbalizability.** Concepts are measured through vocabulary items. This brings problems of
tokenization (multi-token words: only the first sub-token is visible), polysemy (" bank"), aliases (" France" /
"France" / " French"), and concepts with no single-word name. The notebook maps each concept to a *set* of single-token
surface variants and flags multi-token words. A negative token-level result does not show a concept is absent.

### References
- Anthropic (2026). *Verbalizable Representations Form a Global Workspace in Language Models.* https://transformer-circuits.pub/2026/workspace/index.html
- Official implementation: https://github.com/anthropics/jacobian-lens
- Ostrow, Qian, Liu, Fiete (2026). *A Mathematical Theory of the Jacobian Lens.* https://arxiv.org/abs/2610.31955
- Model: https://huggingface.co/Qwen/Qwen3-1.7B · Data: https://huggingface.co/datasets/Salesforce/wikitext
""")

# =========================================================================== config
md(r"""
## 2. Configuration

All tunables are in one place. `RUN_MODE` changes only *scale*: the estimator and the analysis definitions are the
same in every mode.

| mode | lens fit | experiments | typical T4 time* |
|---|---|---|---|
| `smoke_test` | 2 prompts × 32 tokens | Exp A only | ~10 min |
| `pilot` | 16 prompts × 64 tokens | all, small n | ~1–2 h |
| `full` | 100 prompts × 128 tokens | all, larger n | ~6–10 h (resumable) |

\*Estimates; the notebook measures real throughput and prints an ETA. Fitting stops cleanly at `max_fit_hours` with a
checkpoint, so the scientific configuration is never shrunk silently.
""")
code(r"""
RUN_MODE = "pilot"          # "smoke_test" | "pilot" | "full"
RUN_UNIT_TESTS = True       # CPU unit tests on a tiny random Qwen3 (~10 s)

# Nested overrides applied on top of the mode preset (see jspace/config.py for every key).
OVERRIDES = {
    "model": {"model_id": "Qwen/Qwen3-1.7B", "revision": "main", "dtype": "float16"},
    # "fit": {"n_prompts": 32, "max_seq_len": 128, "dim_batch": 8},
    # "fit": {"resume_from_dir": "/kaggle/input/<your-previous-version-output>/checkpoints"},
    # "lens": {"band_mode": "auto"},
    # "experiments": {"C": {"enabled": False}},
}

# --- local CPU validation hook (used only when building/testing this notebook offline) ---
import os, json
if os.environ.get("JSPACE_LOCAL_TEST"):
    RUN_MODE = "smoke_test"
    OVERRIDES = json.loads(os.environ["JSPACE_LOCAL_TEST"])
print("RUN_MODE =", RUN_MODE)
""")

# =========================================================================== install
md(r"""
## 3. Dependencies

Kaggle images already include `torch`, `datasets`, `pandas`, `matplotlib` and `scipy`. The official `jlens` needs
`transformers>=5.5`. It is installed with `--no-deps`, pinned to the commit inspected when this notebook was written,
so the preinstalled CUDA build of torch is never replaced. **Internet must be ON** (Kaggle → Settings → Internet) to
download the model, the dataset and `jlens`.
""")
code(r"""
import subprocess, sys, importlib
from importlib.metadata import version, PackageNotFoundError

JLENS_COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"

def _pip(*args):
    print("pip install", " ".join(args))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])

def _ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None

if not os.environ.get("JSPACE_SKIP_INSTALL"):
    tv = _ver("transformers")
    if tv is None or tuple(int(x) for x in tv.split(".")[:2]) < (5, 5):
        _pip("transformers>=5.5,<6")
    if _ver("jlens") is None:
        try:
            _pip("--no-deps", f"git+https://github.com/anthropics/jacobian-lens@{JLENS_COMMIT}")
        except subprocess.CalledProcessError:
            _pip("--no-deps", f"https://github.com/anthropics/jacobian-lens/archive/{JLENS_COMMIT}.zip")
    for pkg in ("datasets", "scipy", "pandas", "matplotlib", "safetensors", "pytest"):
        if _ver(pkg) is None:
            _pip(pkg)
for pkg in ("torch", "transformers", "datasets", "jlens", "scipy", "pandas", "matplotlib"):
    print(f"{pkg:>14}: {_ver(pkg)}")
""")

# =========================================================================== package
md(r"""
## 4. Materialise the `jspace` source package

The next cells write the project's source package (`src/jspace`) and unit tests to `./jspace_src/`, so the notebook
needs no other files. The scientific logic is in these modules:

| module | content |
|---|---|
| `config.py` | configuration defaults and `RUN_MODE` presets |
| `env.py` | seeding, GPU/memory reports, OOM detection, versions, ETA |
| `modeling.py` | model loading, checkpoint verification (no quantization), FP16 numerics check, chat/generation helpers |
| `lens_fit.py` | **official `jlens`** adapter validation, resumable fitting with OOM back-off, diagnostics, save/reload |
| `readout.py` | J-lens / logit-lens readouts, J-lens directions, workspace band |
| `hooks.py`, `interventions.py` | activation recording (incl. exact per-head decomposition) and residual edits + controls |
| `data.py`, `tasks.py` | WikiText corpora with filtering/dedup/provenance; controlled task sets with disjoint splits |
| `metrics.py`, `viz.py`, `report.py` | statistics + pre-specified evidence labels, figures, automatic report |
| `experiments/` | Experiments A–F and the optional mechanistic analysis |

Scroll past these cells; they are collapsed in most viewers.
""")
code("import os\nfor d in ['jspace_src/src/jspace/experiments', 'jspace_src/tests']:\n    os.makedirs(d, exist_ok=True)")
files = sorted(glob.glob(os.path.join(ROOT, "src", "jspace", "**", "*.py"), recursive=True)) + \
    sorted(glob.glob(os.path.join(ROOT, "tests", "*.py")))
for f in files:
    rel = os.path.relpath(f, ROOT)
    with open(f, encoding="utf-8") as fh:
        body = fh.read()
    code(f"%%writefile jspace_src/{rel}\n{body}", tags=["source"])
code(r"""
import sys, os
SRC = os.path.abspath("jspace_src/src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import jspace
print("jspace", jspace.__version__, "from", SRC)
""")

# =========================================================================== setup
md("## 5. Environment, seeds and unit tests")
code(r"""
import time, json, logging
import numpy as np, pandas as pd, torch
from IPython.display import Image, Markdown, display

from jspace.config import make_config, save_config
from jspace import env, modeling, lens_fit, data, tasks, readout, report
from jspace.experiments import common, exp_a, exp_b, exp_c, exp_d, exp_e, exp_f, mech

env.setup_logging(logging.INFO)
CFG = make_config(RUN_MODE, OVERRIDES)
env.set_seed(CFG["seed"])
save_config(CFG, os.path.join(CFG["paths"]["results_dir"], "config_resolved.json"))
DEVICE = env.resolve_device(CFG["model"]["device"])
T_START = time.time()
TIMINGS = {}
print("work dir:", CFG["paths"]["work_dir"], "| device:", DEVICE, "| on Kaggle:", env.is_kaggle())
print(json.dumps(env.software_versions(), indent=1))
GPUS = env.gpu_report()
print(pd.DataFrame(GPUS).to_string() if GPUS else "No GPU detected — enable the T4 x2 accelerator for real runs.")
if torch.cuda.device_count() > 1:
    print("Note: two T4s are two separate 16 GB devices. The study uses cuda:0; cuda:1 is used only for the optional "
          "FP32 reference check.")
""")
code(r"""
if RUN_UNIT_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "jspace_src/tests"],
                       capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    print(r.stdout[-3000:], r.stderr[-2000:])
    if r.returncode != 0:
        raise RuntimeError("unit tests failed — fix the environment before running experiments")
""")

# =========================================================================== model
md(r"""
## 6. Load and verify the model

Loads the original safetensors checkpoint in FP16 on one T4. Hard checks run here: no `quantization_config`, no
quantized Linear modules, every parameter in FP16, `model_type == "qwen3"`, 28 layers, hidden size 2048, and a
parameter count of about 1.7 B. The resolved commit sha is recorded. T4 GPUs have no native bfloat16, and Qwen3 was
trained in bf16, so a numerics check follows: logits must be finite, the largest residual activation must leave FP16
headroom, and the FP16 model must agree with an FP32 copy (on `cuda:1` if available).
""")
code(r"""
with env.measure("load_model", DEVICE, TIMINGS):
    model, tok, MODEL_INFO = modeling.load_model(CFG)
for line in modeling.verify_model(model, CFG):
    print("✓", line)
listing = modeling.checkpoint_file_listing(CFG["model"]["model_id"], CFG["model"]["revision"])
print("checkpoint files:", {k: (v if k != "files" else [f for f in v if f.endswith((".safetensors", ".json"))]) for k, v in listing.items()})
assert not listing.get("quantized_files"), "quantized files present in repo listing — refusing to continue"
print(json.dumps(MODEL_INFO, indent=1))
print(model.config)
print(env.mem_str(DEVICE))
""")
code(r"""
NUMERICS_PROMPTS = ["The capital of France is", "Fact: The language spoken in the country where the Eiffel Tower stands is",
                    "In 1905, Albert Einstein published a paper on"]
with env.measure("fp16_check", DEVICE, TIMINGS):
    FP16_CHECK = modeling.fp16_numerics_check(model, tok, NUMERICS_PROMPTS, CFG)
print(FP16_CHECK)
assert FP16_CHECK["finite"], "non-finite FP16 logits"
if FP16_CHECK.get("top1_agreement", 1.0) < 1.0:
    print("WARNING: FP16 and FP32 disagree on a top-1 prediction; interpret small effects with caution.")
""")

# =========================================================================== adapter
md(r"""
## 7. Official J-lens adapter: residual capture points, unembedding and gradient flow

`jlens.from_hf` locates `model.model.layers`, the final `norm` and `lm_head` (Qwen3 matches the official default layout,
so no custom adapter is needed). The checks below confirm that (i) the recorded block-`l` output equals HF's
`hidden_states[l+1]`, (ii) `unembed(recorded last block)` reproduces the model's own logits, and (iii) gradients of the
final residual reach layer 0 and are finite. Gradient checkpointing is **not** used: the official estimator keeps one
forward graph for many backward passes, and on a 1.7B model at ≤128 tokens it fits in memory without checkpointing.
""")
code(r"""
lm = lens_fit.wrap_model(model, tok)
print(lm)
with env.measure("adapter_validation", DEVICE, TIMINGS):
    ADAPTER = lens_fit.validate_adapter(lm, model, tok, data.FALLBACK_PASSAGES[0])
print(json.dumps(ADAPTER, indent=1))
assert ADAPTER["n_layers"] == MODEL_INFO["num_hidden_layers"] and ADAPTER["d_model"] == MODEL_INFO["hidden_size"]
""")

# =========================================================================== data
md(r"""
## 8. Datasets

* **A. Fitting corpus**: WikiText-103 `train` (streamed), with filtering, deduplication, a token-length filter and
  deterministic seeded sampling.
* **F-routine**: WikiText-103 `test`, deduplicated against the fitting set (routine-language controls, CKA).
* **B–F task sets**: hand-written controlled items (`jspace/tasks.py`). Two-hop items are split into **disjoint**
  subsets for A / B / D / F. Arithmetic and grammar items are generated with fixed seeds.

If the Hub is unreachable, a small built-in fallback corpus is used, and the provenance records this.
""")
code(r"""
with env.measure("datasets", None, TIMINGS):
    FIT_PROMPTS, FIT_PROV = data.stream_corpus(CFG, tok, CFG["fit"]["n_prompts"], CFG["data"]["fit_split"], CFG["seed"])
    HELDOUT, HELD_PROV = data.stream_corpus(CFG, tok, max(24, CFG["experiments"]["F"]["n_routine"] + 8),
                                            CFG["data"]["heldout_split"], CFG["seed"] + 1,
                                            exclude_hashes=set(FIT_PROV["hashes"]))
assert not set(FIT_PROV["hashes"]) & set(HELD_PROV["hashes"]), "fit / held-out overlap"
TASK_MANIFEST = tasks.dataset_manifest(CFG["seed"])
with open(os.path.join(CFG["paths"]["results_dir"], "dataset_provenance.json"), "w") as fh:
    json.dump({"fit": FIT_PROV, "heldout": HELD_PROV, "tasks": TASK_MANIFEST}, fh, indent=1, default=str)
print({k: v for k, v in FIT_PROV.items() if k != "hashes"})
print({k: v for k, v in HELD_PROV.items() if k != "hashes"})
print("two-hop splits:", {k: len(v) for k, v in TASK_MANIFEST["two_hop_splits"].items()})
print("example fit prompt:", FIT_PROMPTS[0][:300], "...")
""")

# =========================================================================== fit
md(r"""
## 9. Fit the Jacobian lens (official estimator, resumable)

* `jlens.fit` is called on a growing prefix of the prompt list with the same checkpoint file. It skips prompts already
  in the checkpoint, so each call processes exactly one new prompt and every prompt is checkpointed.
* On CUDA OOM, `dim_batch` is halved and the prompt is retried. `dim_batch` changes memory and speed only; the
  estimator is identical, which is unit-tested.
* A memory estimate is printed before fitting. Throughput is measured per prompt and gives an ETA.
* Fitting stops cleanly at `max_fit_hours`. To continue in a new Kaggle session, add the previous version's output as
  an input and set `fit.resume_from_dir`.
* Diagnostics: relative change of the running mean (convergence), per-prompt Jacobian norm (outliers), and
  odd/even split-half agreement.
""")
code(r"""
import shutil
ck = CFG["paths"]["checkpoint_dir"]
src_ck = CFG["fit"].get("resume_from_dir")
if src_ck and os.path.isdir(src_ck) and not os.path.exists(os.path.join(ck, "fit_ckpt.pt")):
    for f in os.listdir(src_ck):
        shutil.copy2(os.path.join(src_ck, f), ck)
    print("copied checkpoint from", src_ck)
est = lens_fit.memory_estimate_gib(MODEL_INFO, CFG["fit"]["dim_batch"], CFG["fit"]["max_seq_len"],
                                   2 if CFG["model"]["dtype"] == "float16" else 4)
print("a-priori memory estimate (GiB):", {k: round(v, 2) for k, v in est.items()})
if DEVICE.type == "cuda":
    free = torch.cuda.mem_get_info(DEVICE)[0] / 2**30
    if est["total_gpu_gib"] > free:
        print(f"WARNING: estimate {est['total_gpu_gib']:.1f} GiB > free {free:.1f} GiB; OOM back-off will reduce dim_batch")
deadline = T_START + CFG["fit"]["max_fit_hours"] * 3600
t0 = time.time()
LENS, FIT_ROWS = lens_fit.fit_lens(lm, FIT_PROMPTS, CFG, ckpt_dir=ck, device=DEVICE, deadline=deadline)
TIMINGS["fit_lens"] = {"seconds": time.time() - t0}
print(LENS, "| complete:", LENS.complete)
if not LENS.complete and not CFG["fit"]["allow_partial_lens"]:
    raise SystemExit("Lens fit stopped at the time budget (checkpoint saved). Re-run the notebook to resume, "
                     "or set fit.allow_partial_lens=True to analyse the partial lens.")
""")
code(r"""
LENS_META = lens_fit.save_lens_with_config(LENS, CFG, MODEL_INFO, {k: v for k, v in FIT_PROV.items() if k != "hashes"},
                                           FIT_ROWS)
print("saved:", CFG["paths"]["lens_path"], "| config:", CFG["paths"]["lens_config_path"])
print(lens_fit.reload_and_check(CFG, LENS))
NUMERICS = lens_fit.lens_numerics(LENS, ck, DEVICE)
ndf = pd.DataFrame(NUMERICS)
ndf.to_csv(os.path.join(CFG["paths"]["tables_dir"], "lens_numerics.csv"), index=False)
display(ndf.round(4))
assert ndf["finite"].all(), "non-finite Jacobian entries"
fdf = pd.DataFrame(FIT_ROWS)
fdf.to_csv(os.path.join(CFG["paths"]["tables_dir"], "lens_fit_log.csv"), index=False)
from jspace import viz
if "max_rel_change" in fdf and fdf["max_rel_change"].notna().any():
    p = viz.lines_by_layer({"max relative change of running mean": fdf["max_rel_change"].values,
                            "1/n reference": 1.0 / fdf["n_done"].values},
                           "Lens fit convergence", "relative change", os.path.join(CFG["paths"]["figures_dir"], "fit_convergence.png"),
                           xs=fdf["n_done"].tolist(), logy=True)
    display(Image(p))
FIT_CONV = fdf["max_rel_change"].dropna().tail(3).round(4).tolist() if "max_rel_change" in fdf else []
""")

# =========================================================================== reader
md(r"""
## 10. Lens reader and workspace band

Readouts for every layer: the J-lens transports $h_\ell$ by $J_\ell$; the logit lens uses the identity; the last
layer is the model's actual output. The **workspace band** is fixed *a priori* to the paper's fractional band
(0.38–0.92 of depth on a 0–100 scale). `band_mode="auto"` instead derives it from Experiment A's held-out split; the
auto suggestion is reported in both cases.
""")
code(r"""
READER = readout.LensReader(lm, LENS, DEVICE)
BAND = readout.band_layers(READER.n_layers, CFG["lens"]["band_fraction"])
CTX = common.Ctx(model, tok, lm, LENS, READER, CFG, DEVICE, BAND)
print("band layers:", BAND)
lens_logits, model_logits, ids = LENS.apply(lm, "Fact: The currency used in the country shaped like a boot is the",
                                            layers=BAND, positions=[-1])
for l in BAND[:: max(1, len(BAND) // 6)]:
    print(f"L{l:>2}", [tok.decode([t]) for t in lens_logits[l][0].topk(6).indices])
print("out", [tok.decode([t]) for t in model_logits[0].topk(6).indices])
""")

code(r"""
RESULTS = {}

def run_experiment(key, fn):
    # Run one experiment with timing + OOM-safe error capture; failures are reported, never hidden.
    if not CFG["experiments"][key]["enabled"]:
        print(f"Experiment {key} disabled in this RUN_MODE / config.")
        return
    try:
        with env.measure(f"exp_{key}", DEVICE, TIMINGS):
            res = fn()
    except Exception as exc:  # noqa: BLE001
        env.free_memory()
        import traceback; traceback.print_exc()
        res = common.result_block(f"{key} (failed)", "", "", evidence="Inconclusive",
                                  rationale=f"experiment raised {type(exc).__name__}: {str(exc)[:300]}")
    RESULTS[key] = res
    CTX.save_json(res, f"result_{key}.json")
    display(Markdown(f"### {res['name']}\n**Evidence:** {res['evidence']} — {res['rationale']}\n\n" +
                     "\n".join(f"- {o}" for o in res.get("observations", []))))
    for f in res.get("figures", []):
        display(Image(f))
    print(env.mem_str(DEVICE))
""")

# =========================================================================== experiments
md(r"""
## 11. Experiment A: discovering the verbalizable space

For each prompt, the residual stream at every layer is decoded with the **Jacobian lens** and the **logit lens** and
compared with the model's **actual output** (last row). Metrics per layer: agreement of the top-1 token with the
eventual output (high agreement = next-token "motor" content), entropy, top-1 persistence across layers, and
cross-position cosine similarity. Two-hop prompts with a **latent intermediate** (e.g. *France* for "the country where
the Eiffel Tower stands") test whether the lens exposes concepts that are *not* about to be said.
""")
code('run_experiment("A", lambda: exp_a.run(CTX, HELDOUT))\nprint("band now:", CTX.band, "| auto suggestion:", CTX.extras.get("auto_band_suggestion"))')
md(r"""
## 12. Experiment B: verbal report

**B1 (correlational).** J-space candidates are read from the band during the task, excluding words that appear in the
prompt. They are compared with the model's own report under four conditions: normal execution, an explicit
introspection instruction, introspection after completing the task, and a neutral control (the same introspection
question after an unrelated task). Metrics: overlap, Jaccard, precision/recall@K against the reference concepts
{intermediate, answer}, rank correlation, and cross-condition agreement. **Self-reports are not treated as ground
truth.**

**B2 (causal).** "Think of a {category}. Answer in one word." The model's answer is swapped for a candidate in J-lens
coordinates across the band, and the swap is compared with random-direction and logit-lens swaps. The swap is
*clamped*: at every band layer the two coordinates are set to α times the swapped values of an unedited forward
pass, so repeated application does not compound (an earlier cumulative version overflowed FP16 at α≥2). Trials
with non-finite output are excluded and counted, never scored.
""")
code('run_experiment("B", lambda: exp_b.run(CTX))')
md(r"""
## 13. Experiment C: directed modulation

Concepts: France, gravity, electricity, mathematics, memory, and an arithmetic intermediate (7×8−50 → 6). The
assistant turn is teacher-forced to an unrelated carrier sentence. Conditions: **none**, **hold**, **unrelated task +
hold**, **suppress**, **matched control concept**, and **dual** (interference). The concept's J-lens rank and cosine
strength are tracked over the response span in the band. Free sampling with several seeds checks whether the concept
is *expressed* in the output.
""")
code('run_experiment("C", lambda: exp_c.run(CTX))')
md(r"""
## 14. Experiment D: internal reasoning

* **D1**: do latent intermediates (two-hop entities, arithmetic sub-results) appear in J-space before the answer,
  compared with matched control words?
* **D2**: in step-by-step generation, does the intermediate appear in J-space at least one token *before* the token
  that emits it?
* **D3**: causal ablation in the band: the intermediate's J-directions vs random-direction, **matched-norm**,
  unrelated-direction and logit-lens controls; top-k J-space ablation vs a random subspace and matched-norm removal;
  and an intermediate swap.

A performance drop is evidence of **causal involvement in computation**. It is not evidence of consciousness.
""")
code('run_experiment("D", lambda: exp_d.run(CTX))')
md(r"""
## 15. Experiment E: flexible generalization

* **E1**: a paper-style J-lens coordinate swap (B→A) in "The capital of {B} is the city of", with random, unrelated
  and logit-lens controls.
* **E2**: a **transplant** of A's J-space component, captured in a *different* context ("Last year I spent several
  months travelling around A"), into B's token positions. The same vector is tested on four functions (capital,
  language, continent, currency).

Controls: a random subspace of the same dimension, an unrelated-concept source, a matched-norm random vector, and a
full-residual replacement (an upper bound that represents ordinary residual information flow). Only baseline-correct
trials are graded.
""")
code('run_experiment("E", lambda: exp_e.run(CTX))')
md(r"""
## 16. Experiment F: selectivity and broadcasting

* **F1 Selectivity**: dynamic top-k J-space ablation in the band, compared with a random k-dim subspace and with
  matched-norm removal. Suites: multi-step reasoning, arithmetic, logical deduction, routine text, grammar and simple
  facts. Is the J-specific excess drop larger for reasoning?
* **F2 Broadcasting**: equal-norm perturbations at a single site (band start, at the concept token) along six
  direction types. Downstream effects are measured for every later attention head (exact per-head decomposition), MLP
  and residual, at later positions, together with the final-position KL. Attention-mediated spread alone does not show
  global broadcasting; only the comparison with matched directions is informative.
""")
code('run_experiment("F", lambda: exp_f.run(CTX, HELDOUT))')
md(r"""
## 17. Optional mechanistic analysis

Layer×layer linear CKA on held-out text (is there a distinctive middle band?), the structure of $J_\ell$ (effective
rank, mean diagonal), and attention vs MLP *writes* onto a latent intermediate's J-direction.
""")
code('run_experiment("MECH", lambda: mech.run(CTX, HELDOUT, NUMERICS))')

# =========================================================================== report
md(r"""
## 18. Automatic research report

The report records model and hardware details, lens fitting details (with convergence and numerical checks), each
experiment (hypothesis, method, observations, quantitative results, figures, limitations), and the **GWT evaluation
table**. Labels come from fixed rules (`jspace.metrics.evidence_label`): CI vs control, minimum effect size, minimum
n, and a secondary criterion. Small runs are therefore labelled *Inconclusive* by design.
""")
code(r"""
HW = {"gpus": env.gpu_report(), "numerics": FP16_CHECK}
EXTRAS = {"band": CTX.band, "auto_band": CTX.extras.get("auto_band_suggestion"), "fit_convergence": FIT_CONV,
          "lens_health": {"bad_layers": READER.bad_layers, "nonfinite_seen": READER.nonfinite_seen}}
REPORT = report.build_report(CFG, MODEL_INFO, HW, LENS_META, NUMERICS, RESULTS, EXTRAS)
RUN_META = {"run_mode": RUN_MODE, "timings": TIMINGS, "total_minutes": (time.time() - T_START) / 60,
            "model": MODEL_INFO, "adapter_validation": ADAPTER, "fp16_check": FP16_CHECK,
            "software": env.software_versions(), "gpus": HW["gpus"]}
with open(os.path.join(CFG["paths"]["results_dir"], "run_metadata.json"), "w") as fh:
    json.dump(RUN_META, fh, indent=1, default=str)
display(Markdown(REPORT))
""")
code(r"""
# Output inventory
for root, _, files in os.walk(CFG["paths"]["work_dir"]):
    if "jspace_src" in root:
        continue
    for f in sorted(files):
        p = os.path.join(root, f)
        print(f"{os.path.getsize(p)/2**20:9.2f} MiB  {os.path.relpath(p, CFG['paths']['work_dir'])}")
print(f"total runtime: {(time.time() - T_START)/60:.1f} min")
""")
md(r"""
## 19. Interpretation guardrails

* *Supported* rows show that a lens-defined subspace is **functionally accessible**, **reportable** and **causally
  involved** in this model's computation. These are third-person functional properties. **They do not establish
  subjective experience.**
* Alternatives to rule out before any workspace interpretation: optimization-induced structure; shared token /
  unembedding directions (the logit-lens controls); the estimator's bias toward coherent features; effects of
  instruction tuning (compare with `Qwen/Qwen3-1.7B-Base` as a future extension); and ordinary residual-stream
  information flow (the full-residual and natural/PCA controls).
* Report negative and inconclusive results as they are. Do not change labels based on how the figures look.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True},
}
out = os.path.join(ROOT, "kaggle_jspace_research.ipynb")
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
