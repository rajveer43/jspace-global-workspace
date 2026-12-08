"""Residual-stream interventions built from J-lens directions, plus matched controls.

Every intervention returns an :data:`jspace.hooks.EditFn`. Controls:

* ``random`` — same operation with an isotropic random direction/subspace.
* ``matched_norm`` — remove exactly the same vector *norm* that the J-space
  operation would remove at that (layer, position), but along a random
  direction. Separates "which direction" from "how much was removed".
* ``unrelated`` — the same operation with the J-direction of a semantically
  unrelated token.
* ``natural`` — directions sampled from the empirical residual distribution
  (difference of two residuals from a held-out corpus), matching the
  anisotropy of real activations.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from jspace.hooks import EditFn
from jspace.readout import LensReader


def orthonormal(V: torch.Tensor) -> torch.Tensor:
    """Orthonormal basis ``[d, r]`` for the row space of ``V [n, d]`` (rank-revealing)."""
    Q, R = torch.linalg.qr(V.T.float())
    keep = R.diagonal().abs() > 1e-6 * R.diagonal().abs().max().clamp_min(1e-12)
    return Q[:, keep]


def random_unit(d: int, n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    v = torch.randn(n, d, generator=gen).to(device)
    return v / v.norm(dim=-1, keepdim=True)


def _gen(seed: int, layer: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(seed) * 1000 + int(layer))
    return g


# --------------------------------------------------------------------------- fixed-direction edits
def project_out(dirs: dict[int, torch.Tensor]) -> EditFn:
    """Remove the span of per-layer directions ``dirs[l] [n, d]``."""
    Qs = {l: orthonormal(V) for l, V in dirs.items()}

    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        Q = Qs[l].to(h.device)
        return h - (h @ Q) @ Q.T
    return fn


def matched_norm_for(dirs: dict[int, torch.Tensor], seed: int, mode: str = "random",
                     natural: dict[int, torch.Tensor] | None = None) -> EditFn:
    """Subtract, along a random (or natural) unit direction, the norm that projecting
    out ``dirs[l]`` would remove at each position."""
    Qs = {l: orthonormal(V) for l, V in dirs.items()}

    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        Q = Qs[l].to(h.device)
        m = ((h @ Q) @ Q.T).norm(dim=-1, keepdim=True)                 # [T,1]
        if mode == "natural" and natural is not None:
            pool = natural[l].to(h.device)
            g = _gen(seed, l)
            r = pool[torch.randint(len(pool), (h.shape[0],), generator=g)]
            r = r / r.norm(dim=-1, keepdim=True)
        else:
            r = random_unit(h.shape[-1], h.shape[0], _gen(seed, l), h.device)
        return h - m * r
    return fn


def add_direction(dirs: dict[int, torch.Tensor], scale: float, relative_to_norm: bool = True) -> EditFn:
    """``h += scale * ‖h‖ * v`` (or ``scale * v`` if not relative)."""
    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        v = dirs[l].to(h.device).reshape(-1)
        v = v / v.norm()
        s = scale * (h.norm(dim=-1, keepdim=True) if relative_to_norm else 1.0)
        return h + s * v
    return fn


def swap_coordinates(src: dict[int, torch.Tensor], tgt: dict[int, torch.Tensor], alpha: float = 1.0, *,
                     clean: dict[int, torch.Tensor]) -> EditFn:
    """Coordinate swap with the coordinates *clamped* to a clean forward pass.

    With ``V=[v_s, v_t]``, ``c_clean = V^+ h_clean`` and σ swapping the two entries, the edit sets

        h' = h + V(α·σ(c_clean) − V^+ h)

    so that, after the edit, the coordinates along span{v_s, v_t} equal ``α·σ(c_clean)`` whatever the
    current ``h`` is, and the component of ``h`` orthogonal to that span is unchanged.

    Why clamped: the hooks edit block *outputs*, so an edit at layer ℓ is carried into layer ℓ+1.
    The earlier version recomputed the coordinates from the already-edited stream, so applying it at
    every layer of a band *compounded* the edit (α^n growth: 2^16 overflows FP16, producing NaN logits)
    and, for α=1 with an even number of layers, tended to swap back. Clamping is idempotent: applying
    it once or at every layer gives the same coordinates. This is our own design choice; the paper's
    exact composition rule across layers was not confirmed.

    Args:
        src, tgt: per-layer unit directions ``[d]`` for the source and target concept.
        alpha: strength applied to the swapped coordinates.
        clean: per-layer residuals ``[T, d]`` from an *unedited* forward pass of the same prompt
            (same capture point as the hooks, i.e. block outputs). Required.
    """
    pinv = {}
    for l in src:
        V = torch.stack([src[l].reshape(-1), tgt[l].reshape(-1)], 1).float()   # [d, 2]
        pinv[l] = (V, torch.linalg.pinv(V))

    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        V, Vp = (x.to(h.device) for x in pinv[l])
        ref = clean[l].to(h.device).float()[pos.to(h.device)]            # clean residual at the edited positions
        if ref.shape != h.shape:
            raise ValueError(f"clean residual {tuple(ref.shape)} does not match edited activation {tuple(h.shape)}")
        c = h @ Vp.T                                                     # current coordinates   [T, 2]
        target = alpha * (ref @ Vp.T).flip(-1)                           # clamped, swapped, scaled
        return h + (target - c) @ V.T
    return fn


def replace_component(Q: dict[int, torch.Tensor], coords: dict[int, torch.Tensor]) -> EditFn:
    """Transplant: ``h' = h − Q Qᵀ h + Q c`` where ``c = coords[l]`` (``[r]`` or ``[T, r]``)."""
    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        q = Q[l].to(h.device)
        c = coords[l].to(h.device)
        if c.dim() == 1:
            c = c.expand(h.shape[0], -1)
        return h - (h @ q) @ q.T + c @ q.T
    return fn


def replace_full(vectors: dict[int, torch.Tensor]) -> EditFn:
    """Replace the whole residual with a stored vector (upper-bound control)."""
    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return vectors[l].to(h.device).expand_as(h).clone()
    return fn


# --------------------------------------------------------------------------- dynamic J-space ablation
def jspace_topk_ablation(reader: LensReader, k: int, protected: Sequence[int] = (), mode: str = "jspace",
                         seed: int = 0) -> EditFn:
    """Per (layer, position) ablation of the top-k J-lens vectors by activation.

    ``mode``:
      * ``"jspace"`` — project out the span of the top-k J-lens directions
        (tokens in ``protected`` are never selected, so the clean answer
        tokens are not directly suppressed);
      * ``"random_subspace"`` — project out a random k-dim subspace;
      * ``"matched_norm"`` — subtract the norm the J-space ablation would remove,
        along a random direction.
    """
    def fn(l: int, h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ids = reader.topk_lens_ids(h, l, k, exclude=protected)               # [T, k]
        out = h.clone()
        g = _gen(seed, l)
        for t in range(h.shape[0]):
            V = reader.directions(ids[t].tolist(), l)                       # [k, d]
            Q = orthonormal(V)
            removed = (h[t] @ Q) @ Q.T
            if mode == "jspace":
                out[t] = h[t] - removed
            elif mode == "random_subspace":
                Qr = orthonormal(random_unit(h.shape[-1], Q.shape[1], g, h.device))
                out[t] = h[t] - (h[t] @ Qr) @ Qr.T
            elif mode == "matched_norm":
                r = random_unit(h.shape[-1], 1, g, h.device)[0]
                out[t] = h[t] - removed.norm() * r
            else:
                raise ValueError(mode)
        return out
    return fn


def per_layer(fn_factory, layers: Sequence[int]) -> dict[int, EditFn]:
    """Same edit at each layer in ``layers``."""
    fn = fn_factory
    return {l: fn for l in layers}
