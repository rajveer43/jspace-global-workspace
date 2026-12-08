"""Applying the lens: Jacobian-lens vs logit-lens readouts and J-lens directions.

Conventions (shared by every experiment):

* ``h_l`` is the residual stream *output* of block ``l`` (what
  :class:`jlens.ActivationRecorder` captures), ``l = 0..L-1``.
* Jacobian lens: ``logits = W_U · RMSNorm(J_l h_l)``; for ``l = L-1`` the
  transport is the identity, so the last row is the model's actual output.
* Logit lens: ``logits = W_U · RMSNorm(h_l)`` (no transport).
* J-lens direction of token ``t`` at layer ``l``: ``v_t^l = J_l^T (γ ⊙ w_t)``
  where ``w_t`` is the unembedding row and ``γ`` the final-norm gain. Up to the
  positive RMS scale this is the gradient of the lens logit for ``t`` w.r.t.
  ``h_l`` (the paper's "rows of W_U J_l"; we include γ because Qwen3 applies a
  learned gain before the unembedding). Directions are unit-normalised unless
  stated otherwise. Logit-lens directions use ``J_l = I``.

The ``unembed`` here computes RMSNorm in fp32 before casting, which avoids FP16
overflow when ``‖J_l h‖`` is large; it is checked against the official
``HFLensModel.unembed`` in the unit tests.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from jspace.lens_fit import import_jlens

logger = logging.getLogger("jspace")


class NonFiniteOutput(FloatingPointError):
    """A forward pass, lens read-out or direction produced NaN/inf.

    Raised instead of scoring the broken value: NaN comparisons are all False, so a
    rank computed from NaN scores silently looks like rank 1 (a perfect hit).
    """


@dataclass
class Readout:
    """Compact layer x position readout (full vocab logits are never stored)."""

    method: str
    layers: list[int]
    topk_ids: torch.Tensor        # [L, T, k] int64
    topk_logprobs: torch.Tensor   # [L, T, k]
    entropy: torch.Tensor         # [L, T]
    tracked: dict[int, torch.Tensor] = field(default_factory=dict)          # token id -> rank [L, T] (1 = top)
    tracked_logprob: dict[int, torch.Tensor] = field(default_factory=dict)  # token id -> logprob [L, T]
    #: layer -> number of positions whose lens logits were non-finite. Those positions have
    #: ``topk_ids == -1`` and NaN entropy / ranks / log-probs; they never count as hits.
    nonfinite: dict[int, int] = field(default_factory=dict)

    def best_rank(self, ids: Sequence[int], layers: Sequence[int] | None = None,
                  positions: Sequence[int] | None = None) -> torch.Tensor:
        """Min rank over a set of token ids -> ``[L', T']``."""
        r = torch.stack([self.tracked[i] for i in ids]).min(0).values
        li = [self.layers.index(l) for l in layers] if layers is not None else slice(None)
        r = r[li]
        if positions is not None:
            r = r[:, list(positions)]
        return r


class LensReader:
    """Readouts and directions for a fitted lens on a specific model."""

    def __init__(self, lm, lens, device: torch.device) -> None:
        self.lm, self.lens, self.device = lm, lens, device
        self.n_layers, self.d_model = lm.n_layers, lm.d_model
        self.final_layer = self.n_layers - 1
        self.J = {l: J.to(device=device, dtype=torch.float32) for l, J in lens.jacobians.items()}
        norm = lm._final_norm
        self.gamma = norm.weight.detach().float().to(device)
        self.eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6)))
        self.W_U = lm._lm_head.weight.detach()  # [V, d] model dtype
        self.vocab_size = self.W_U.shape[0]
        self.softcap = getattr(lm, "_logit_softcap", None)
        self.jlens = import_jlens()
        #: layer -> count of non-finite entries in J_l (empty when the lens is healthy)
        self.bad_layers: dict[int, int] = {l: int((~torch.isfinite(J)).sum()) for l, J in self.J.items()}
        self.bad_layers = {l: n for l, n in self.bad_layers.items() if n}
        if self.bad_layers:
            logger.error("Jacobian lens has non-finite entries at layers %s; read-outs and directions at these "
                         "layers are unusable (NaN)", sorted(self.bad_layers))
        #: layer -> positions with non-finite lens logits seen by :meth:`readout` (cumulative)
        self.nonfinite_seen: dict[int, int] = {}

    # ------------------------------------------------------------------ basics
    def has_layer(self, layer: int, method: str = "jacobian") -> bool:
        return method == "logit" or layer == self.final_layer or layer in self.J

    def transport(self, h: torch.Tensor, layer: int, method: str = "jacobian") -> torch.Tensor:
        """``J_l h`` (Jacobian) or ``h`` (logit lens / final layer). fp32."""
        h = h.float()
        if method == "logit" or layer == self.final_layer:
            return h
        return h @ self.J[layer].T

    def unembed(self, x: torch.Tensor) -> torch.Tensor:
        """Final RMSNorm (fp32) + unembedding -> fp32 logits."""
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.gamma
        logits = (x.to(self.W_U.dtype) @ self.W_U.T).float()
        if self.softcap:
            logits = self.softcap * torch.tanh(logits / self.softcap)
        return logits

    def lens_logits(self, h: torch.Tensor, layer: int, method: str = "jacobian") -> torch.Tensor:
        return self.unembed(self.transport(h, layer, method))

    @torch.no_grad()
    def residuals(self, input_ids: torch.Tensor, layers: Sequence[int] | None = None) -> torch.Tensor:
        """Residual stream ``[L', T, d]`` (fp32) for batch element 0."""
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        with self.jlens.ActivationRecorder(self.lm.layers, at=layers) as rec:
            self.lm.forward(input_ids)
            return torch.stack([rec.activations[l][0].detach().float() for l in layers])

    # ------------------------------------------------------------------ readout
    @torch.no_grad()
    def readout(self, input_ids: torch.Tensor | None = None, *, resid: torch.Tensor | None = None,
                layers: Sequence[int] | None = None, method: str = "jacobian", k: int = 20,
                track_ids: Sequence[int] = (), chunk: int = 256) -> Readout:
        """Top-k / entropy / tracked-token ranks at every (layer, position).

        Pass either ``input_ids`` (a forward pass is run) or precomputed ``resid``
        of shape ``[n_layers, T, d]`` (all layers, in order).
        """
        layers = list(range(self.n_layers)) if layers is None else list(layers)
        if resid is None:
            resid = self.residuals(input_ids)
        T = resid.shape[1]
        track = sorted(set(int(t) for t in track_ids))
        tid = torch.tensor(track, device=self.device, dtype=torch.long)
        out_ids, out_lp, out_ent = [], [], []
        nonfinite: dict[int, int] = {}
        tr_rank = {t: torch.empty(len(layers), T) for t in track}
        tr_lp = {t: torch.empty(len(layers), T) for t in track}
        for li, l in enumerate(layers):
            x = self.transport(resid[l].to(self.device), l, method)
            ids_l, lp_l, ent_l = [], [], []
            for s in range(0, T, chunk):
                lg = self.unembed(x[s:s + chunk])
                bad = ~torch.isfinite(lg).all(-1)                        # [t] positions with a broken read-out
                if bad.any():
                    n_bad = int(bad.sum())
                    nonfinite[l] = nonfinite.get(l, 0) + n_bad
                    self.nonfinite_seen[l] = self.nonfinite_seen.get(l, 0) + n_bad
                    lg = torch.where(bad[:, None], torch.zeros_like(lg), lg)   # keep the maths finite
                lp = torch.log_softmax(lg, -1)
                v, i = lp.topk(k, -1)
                ent = -(lp.exp() * lp).sum(-1)
                i = torch.where(bad[:, None], torch.full_like(i, -1), i)
                v = torch.where(bad[:, None], torch.full_like(v, float("nan")), v)
                ent = torch.where(bad, torch.full_like(ent, float("nan")), ent)
                ids_l.append(i.cpu()); lp_l.append(v.cpu()); ent_l.append(ent.cpu())
                if track:
                    sel = lp[:, tid]                                     # [t, n_track]
                    for j, t in enumerate(track):
                        rank = ((lp > sel[:, j:j + 1]).sum(1) + 1).float()
                        rank = torch.where(bad, torch.full_like(rank, float("nan")), rank)
                        lpt = torch.where(bad, torch.full_like(sel[:, j], float("nan")), sel[:, j])
                        tr_rank[t][li, s:s + chunk] = rank.cpu()
                        tr_lp[t][li, s:s + chunk] = lpt.cpu()
            out_ids.append(torch.cat(ids_l)); out_lp.append(torch.cat(lp_l)); out_ent.append(torch.cat(ent_l))
        if nonfinite:
            logger.warning("non-finite %s-lens logits at layers %s (counted as misses, never as hits)",
                           method, sorted(nonfinite))
        return Readout(method, layers, torch.stack(out_ids), torch.stack(out_lp), torch.stack(out_ent),
                       tr_rank, tr_lp, nonfinite)

    # ------------------------------------------------------------------ directions
    def directions(self, token_ids: Sequence[int], layer: int, method: str = "jacobian",
                   normalize: bool = True) -> torch.Tensor:
        """J-lens (or logit-lens) directions ``[n, d]`` fp32 for tokens at ``layer``."""
        ids = torch.as_tensor(list(token_ids), device=self.W_U.device, dtype=torch.long)
        w = self.W_U[ids].float().to(self.device) * self.gamma           # [n, d]
        if method == "jacobian" and layer != self.final_layer:
            w = w @ self.J[layer]                                        # (J^T w^T)^T
        if normalize:
            w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        if not torch.isfinite(w).all():
            raise NonFiniteOutput(f"{method} lens directions at layer {layer} are not finite")
        return w

    def topk_lens_ids(self, h: torch.Tensor, layer: int, k: int, exclude: Sequence[int] = (),
                      method: str = "jacobian") -> torch.Tensor:
        """Per-position top-k token ids by lens logit, excluding ``exclude`` -> ``[T, k]``."""
        lg = self.lens_logits(h, layer, method)
        if not torch.isfinite(lg).all():
            raise NonFiniteOutput(f"{method} lens logits at layer {layer} are not finite")
        if len(exclude):
            lg[:, torch.as_tensor(list(exclude), device=lg.device)] = float("-inf")
        return lg.topk(k, -1).indices


def band_layers(n_layers: int, fraction: Sequence[float], final_layer_exclusive: bool = True) -> list[int]:
    """Map the paper's fractional workspace band (0-1 of depth) to layer indices."""
    lo = int(round(fraction[0] * (n_layers - 1)))
    hi = int(round(fraction[1] * (n_layers - 1)))
    if final_layer_exclusive:
        hi = min(hi, n_layers - 2)
    lo = max(0, min(lo, hi))
    return list(range(lo, hi + 1))


def auto_band(hit_rate_by_layer: Sequence[float], n_layers: int, rel: float = 0.5) -> list[int] | None:
    """Contiguous layers around the peak where a hit-rate curve is >= rel * max."""
    import numpy as np

    h = np.asarray(hit_rate_by_layer, dtype=float)[: n_layers - 1]
    if h.size == 0 or np.nanmax(h) <= 0:
        return None
    sm = np.convolve(np.nan_to_num(h), np.ones(3) / 3, mode="same")
    peak = int(np.argmax(sm))
    thr = rel * sm[peak]
    lo = hi = peak
    while lo - 1 >= 0 and sm[lo - 1] >= thr:
        lo -= 1
    while hi + 1 < len(sm) and sm[hi + 1] >= thr:
        hi += 1
    return list(range(lo, hi + 1))
