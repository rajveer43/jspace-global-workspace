"""Shared experiment context and helpers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from jspace.hooks import EditFn, PositionSpec, intervene
from jspace.readout import LensReader, NonFiniteOutput, Readout
from jspace.tokens import STOPWORDS, normalize_word


@dataclass
class Ctx:
    model: Any
    tok: Any
    lm: Any
    lens: Any
    reader: LensReader
    cfg: dict
    device: torch.device
    band: list[int]
    extras: dict[str, Any] = field(default_factory=dict)

    # -------------------------------------------------------------- io
    def fig(self, name: str) -> str:
        return os.path.join(self.cfg["paths"]["figures_dir"], name)

    def save_df(self, df: pd.DataFrame, name: str) -> str:
        path = os.path.join(self.cfg["paths"]["tables_dir"], name)
        df.to_csv(path, index=False)
        return path

    def save_json(self, obj: Any, name: str) -> str:
        path = os.path.join(self.cfg["paths"]["results_dir"], name)
        with open(path, "w") as fh:
            json.dump(obj, fh, indent=2, default=_json_default)
        return path

    @property
    def stats(self) -> dict:
        return self.cfg["stats"]

    # -------------------------------------------------------------- model helpers
    def ids(self, text: str) -> torch.Tensor:
        return self.tok(text, return_tensors="pt").input_ids.to(self.device)

    @torch.no_grad()
    def logprobs(self, ids: torch.Tensor, edits: dict[int, EditFn] | None = None,
                 positions: PositionSpec = None) -> torch.Tensor:
        """Next-token log-probs (fp32 CPU) under optional residual edits."""
        if edits:
            with intervene(self.lm.layers, edits, positions):
                out = self.model(ids, use_cache=False).logits[0, -1]
        else:
            out = self.model(ids, use_cache=False).logits[0, -1]
        if not torch.isfinite(out).all():
            raise NonFiniteOutput("forward pass produced non-finite logits"
                                  + (" under the intervention" if edits else ""))
        return torch.log_softmax(out.float(), -1).cpu()

    @torch.no_grad()
    def clean_residuals(self, ids: torch.Tensor, layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """Unedited block-output residuals ``{layer: [T, d]}`` (fp32), for clamped swaps."""
        res = self.reader.residuals(ids, layers)
        return {l: res[i] for i, l in enumerate(layers)}

    @torch.no_grad()
    def residual_at(self, ids: torch.Tensor, layers: Sequence[int]) -> torch.Tensor:
        return self.reader.residuals(ids, layers)

    def decode(self, i: int) -> str:
        if int(i) < 0:                       # id -1 marks a non-finite lens read-out
            return "<nan>"
        return self.tok.decode([int(i)])


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def rank_of(logp: torch.Tensor, ids: Sequence[int]) -> int:
    """Best (min) rank among ``ids`` in a log-prob vector (1 = top).

    Raises:
        NonFiniteOutput: if ``logp`` contains NaN/inf. A NaN vector would otherwise return rank 1
            (``logp > nan`` is always False), scoring a broken forward pass as a perfect hit.
    """
    if not torch.isfinite(logp).all():
        raise NonFiniteOutput("rank_of received non-finite log-probs")
    best = max(float(logp[i]) for i in ids)
    return int((logp > best).sum().item()) + 1


def best_logprob(logp: torch.Tensor, ids: Sequence[int]) -> float:
    return float(torch.logsumexp(logp[list(ids)], 0))


def jspace_candidates(r: Readout, tok: Any, layers: Sequence[int], positions: Sequence[int],
                      k: int = 10, exclude_words: Sequence[str] = ()) -> list[str]:
    """Aggregate lens top-k over (layers x positions) into a ranked list of words.

    Score per normalised word = max log-prob over the region; non-alphabetic
    tokens, stopwords and ``exclude_words`` (e.g. words present in the prompt)
    are dropped, so candidates are content concepts rather than copies of
    function words.
    """
    li = [r.layers.index(l) for l in layers]
    scores: dict[str, float] = {}
    ids = r.topk_ids[li][:, positions]       # [L', P, k']
    lps = r.topk_logprobs[li][:, positions]
    excl = {normalize_word(w) for w in exclude_words}
    for t, lp in zip(ids.flatten().tolist(), lps.flatten().tolist()):
        if t < 0:                            # non-finite lens read-out at this (layer, position)
            continue
        w = normalize_word(tok.decode([t]))
        if not w or not w.isalpha() or len(w) < 3 or w in STOPWORDS or w in excl:
            continue
        if lp > scores.get(w, -1e9):
            scores[w] = lp
    return [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])][:k]


def result_block(name: str, hypothesis: str, method: str, **kw: Any) -> dict[str, Any]:
    """Standard experiment-result record consumed by the report generator."""
    base = {"name": name, "hypothesis": hypothesis, "method": method, "observations": [],
            "quantitative": {}, "tests": {}, "evidence": "Inconclusive", "rationale": "",
            "limitations": [], "figures": [], "tables": []}
    base.update(kw)
    return base
