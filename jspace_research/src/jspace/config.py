"""Central configuration for the J-space / Global Workspace study.

All tunable parameters live in one nested dict so they can be edited in a
single notebook cell and serialised to ``config.json`` for provenance.
``RUN_MODE`` presets only change *scale* (number of prompts / items), never
the estimator or the analysis definitions.
"""

from __future__ import annotations

import copy
import json
import os
from typing import Any

#: Sentinel model id: build a tiny random Qwen3 + word-level tokenizer offline.
#: Used by unit tests and CPU smoke runs; never used for scientific claims.
TINY_MODEL_ID = "__tiny_random_qwen3__"

DEFAULTS: dict[str, Any] = {
    "run_mode": "pilot",
    "seed": 1234,
    "model": {
        "model_id": "Qwen/Qwen3-1.7B",
        # Pin a commit hash here for strict reproducibility; "main" is recorded
        # together with the resolved commit sha at load time.
        "revision": "main",
        "dtype": "float16",          # FP16 compute on T4 (no bf16 tensor cores)
        "device": "auto",            # "auto" -> cuda:0 if available else cpu
        "attn_implementation": "sdpa",
        "expected": {"model_type": "qwen3", "num_hidden_layers": 28, "hidden_size": 2048},
        "expected_param_range": [1.5e9, 2.2e9],
        # Compare FP16 logits against an FP32 copy (cuda:1 if present, else CPU).
        "fp32_reference_check": True,
        "enable_thinking": False,     # Qwen3 chat template flag
    },
    "data": {
        "dataset": "Salesforce/wikitext",
        "dataset_config": "wikitext-103-raw-v1",
        "fit_split": "train",
        "heldout_split": "test",
        "min_chars": 600,
        "min_ascii_frac": 0.95,
        "pool_multiplier": 4,         # stream pool = multiplier * n, then sample
        "max_stream_records": 200_000,
        "allow_fallback_corpus": True,
    },
    "fit": {
        "n_prompts": 16,
        "max_seq_len": 64,
        "dim_batch": 8,
        "min_dim_batch": 1,           # OOM back-off floor
        "skip_first": 16,             # official default (attention-sink positions)
        "target_layer": None,         # None -> final layer (official default)
        "source_layers": None,        # None -> all layers below target
        "compile": False,
        "save_dtype": "float16",      # official default storage dtype
        "max_fit_hours": 9.0,         # stop cleanly (checkpointed) before Kaggle's 12 h limit
        "resume_from_dir": None,      # e.g. /kaggle/input/<previous-version-output>/checkpoints
        "allow_partial_lens": False,  # run experiments even if the fit stopped early
    },
    "lens": {
        "band_mode": "paper_fraction",    # or "auto" (data-driven from Exp A)
        "band_fraction": [0.38, 0.92],    # paper's workspace band on a 0-100 depth scale
        "top_k": 20,
        "hit_k": 5,
        "readout_chunk": 256,
    },
    "experiments": {
        "A": {"enabled": True, "n_two_hop": 7, "n_corpus": 2, "max_positions_plot": 16},
        "B": {"enabled": True, "n_two_hop": 7, "n_categories": 4, "n_candidates": 5,
               "swap_alphas": [1.0, 2.0], "swap_headline_alpha": 1.0,
               "report_max_new_tokens": 40, "cand_k": 10},
        "C": {"enabled": True, "n_concepts": 6, "n_carriers": 3, "n_phrasings": 2,
               "gen_seeds": [0, 1], "gen_max_new_tokens": 32, "include_dual": True},
        "D": {"enabled": True, "n_two_hop": 9, "n_arith": 12, "n_logic": 4, "n_planning": 4,
               "cot_max_new_tokens": 48, "n_cot": 6, "topk_ablation_k": 10},
        "E": {"enabled": True, "n_args": 6, "swap_alphas": [1.0, 2.0], "swap_headline_alpha": 1.0,
               "transplant_k": 10, "grade_baseline": True},
        "F": {"enabled": True, "n_per_task": 12, "n_routine": 6, "topk_ablation_k": 10,
               "n_broadcast": 8, "perturb_scale": 0.5},
        "MECH": {"enabled": True, "n_cka_texts": 6},
    },
    "stats": {"n_bootstrap": 2000, "ci": 0.95, "min_n_for_claim": 20},
    "paths": {"work_dir": None},      # None -> /kaggle/working on Kaggle, else ./outputs
}

#: Scale presets. Only sizes change between modes.
MODE_PRESETS: dict[str, dict[str, Any]] = {
    "smoke_test": {
        "model": {"fp32_reference_check": False},
        "fit": {"n_prompts": 2, "max_seq_len": 32, "dim_batch": 16},
        "experiments": {
            "A": {"enabled": True, "n_two_hop": 2, "n_corpus": 1},
            "B": {"enabled": False, "n_two_hop": 2, "n_categories": 1, "n_candidates": 2,
                   "swap_alphas": [1.0], "report_max_new_tokens": 12},
            "C": {"enabled": False, "n_concepts": 2, "n_carriers": 1, "n_phrasings": 1,
                   "gen_seeds": [0], "gen_max_new_tokens": 8},
            "D": {"enabled": False, "n_two_hop": 2, "n_arith": 2, "n_logic": 1, "n_planning": 1,
                   "n_cot": 1, "cot_max_new_tokens": 8},
            "E": {"enabled": False, "n_args": 2, "swap_alphas": [1.0]},
            "F": {"enabled": False, "n_per_task": 2, "n_routine": 1, "n_broadcast": 2},
            "MECH": {"enabled": False, "n_cka_texts": 2},
        },
        "stats": {"n_bootstrap": 200},
    },
    "pilot": {},
    "full": {
        "fit": {"n_prompts": 100, "max_seq_len": 128, "dim_batch": 8},
        "experiments": {
            "A": {"n_two_hop": 7, "n_corpus": 4},
            "B": {"n_two_hop": 7, "n_categories": 8, "n_candidates": 9, "swap_alphas": [1.0, 2.0, 4.0]},
            "C": {"n_concepts": 6, "n_carriers": 6, "n_phrasings": 3, "gen_seeds": [0, 1, 2]},
            "D": {"n_two_hop": 9, "n_arith": 40, "n_logic": 8, "n_planning": 6, "n_cot": 16},
            "E": {"n_args": 8, "swap_alphas": [1.0, 2.0, 4.0]},
            "F": {"n_per_task": 30, "n_routine": 20, "n_broadcast": 24},
            "MECH": {"n_cka_texts": 16},
        },
        "stats": {"n_bootstrap": 5000},
    },
}


def deep_update(base: dict, upd: dict) -> dict:
    """Recursively merge ``upd`` into ``base`` (in place) and return ``base``."""
    for key, val in upd.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], val)
        else:
            base[key] = copy.deepcopy(val)
    return base


def make_config(run_mode: str = "pilot", overrides: dict | None = None) -> dict:
    """Build a config: defaults <- mode preset <- user overrides.

    Args:
        run_mode: One of ``smoke_test``, ``pilot``, ``full``.
        overrides: Nested dict of user overrides (applied last).

    Returns:
        A fully resolved nested config dict (with derived paths).
    """
    if run_mode not in MODE_PRESETS:
        raise ValueError(f"RUN_MODE must be one of {sorted(MODE_PRESETS)}, got {run_mode!r}")
    cfg = copy.deepcopy(DEFAULTS)
    deep_update(cfg, MODE_PRESETS[run_mode])
    cfg["run_mode"] = run_mode
    if overrides:
        deep_update(cfg, overrides)
    resolve_paths(cfg)
    return cfg


def resolve_paths(cfg: dict) -> dict:
    """Fill in output directories (Kaggle-aware) and create them."""
    work = cfg["paths"].get("work_dir")
    if work is None:
        work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("outputs")
    paths = {
        "work_dir": work,
        "results_dir": os.path.join(work, "results"),
        "figures_dir": os.path.join(work, "results", "figures"),
        "tables_dir": os.path.join(work, "results", "tables"),
        "checkpoint_dir": os.path.join(work, "checkpoints"),
        "lens_path": os.path.join(work, "results", "jacobian_lens.pt"),
        "lens_config_path": os.path.join(work, "results", "jacobian_lens_config.json"),
        "report_path": os.path.join(work, "results", "research_report.md"),
    }
    for key in ("results_dir", "figures_dir", "tables_dir", "checkpoint_dir"):
        os.makedirs(paths[key], exist_ok=True)
    cfg["paths"] = paths
    return cfg


def save_config(cfg: dict, path: str) -> None:
    """Write ``cfg`` as pretty JSON."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, default=str)
