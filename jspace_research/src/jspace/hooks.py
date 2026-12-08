"""Activation recording and residual-stream intervention hooks.

All hooks act on decoder-block outputs (``model.model.layers[l]``), i.e. the
same capture points as the official :class:`jlens.ActivationRecorder`. Edits
are computed in fp32 and cast back to the model dtype. Batch size is 1 in all
experiments; edits are applied to batch element(s) uniformly.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import torch
from torch import nn

#: An edit maps (layer, h[T, d] fp32, positions LongTensor) -> new h[T, d].
EditFn = Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor]
PositionSpec = Sequence[int] | Callable[[int], Sequence[int]] | None


def _resolve_positions(spec: PositionSpec, T: int, device: torch.device) -> torch.Tensor:
    if spec is None:
        idx = list(range(T))
    elif callable(spec):
        idx = list(spec(T))
    else:
        idx = [p if p >= 0 else T + p for p in spec]
        idx = [p for p in idx if 0 <= p < T]
    return torch.as_tensor(idx, dtype=torch.long, device=device)


@contextlib.contextmanager
def intervene(layers: Sequence[nn.Module], edits: dict[int, EditFn], positions: PositionSpec = None
              ) -> Iterator[None]:
    """Apply ``edits[l]`` to the residual output of block ``l`` at ``positions``.

    ``positions``: ``None`` (all), a list of indices (negative allowed), or a
    callable ``T -> indices`` evaluated on every forward (useful when the
    sequence grows during generation).
    """
    handles = []

    def make(l: int, fn: EditFn):
        def hook(module, inputs, output):
            h = output if torch.is_tensor(output) else output[0]
            pos = _resolve_positions(positions, h.shape[1], h.device)
            if pos.numel() == 0:
                return output
            new = h.clone()
            for b in range(h.shape[0]):
                sel = h[b, pos].float()
                new[b, pos] = fn(l, sel, pos).to(h.dtype)
            return new if torch.is_tensor(output) else (new, *output[1:])
        return hook

    try:
        for l, fn in edits.items():
            handles.append(layers[l].register_forward_hook(make(l, fn)))
        yield
    finally:
        for h in handles:
            h.remove()


class ComponentRecorder:
    """Record attention outputs, per-head contributions, MLP outputs and residuals.

    For layer ``l``:
      * ``attn[l]``  — ``self_attn`` output (after ``o_proj``) ``[T, d]``
      * ``heads[l]`` — per-head contribution ``[H, T, d]`` computed from the
        ``o_proj`` input split into heads and multiplied by the matching
        ``o_proj`` weight slice (exact decomposition; sums to ``attn[l]``)
      * ``mlp[l]``   — MLP output ``[T, d]``
      * ``resid[l]`` — block output ``[T, d]``
    Tensors are detached fp32 on CPU (batch element 0).
    """

    def __init__(self, model: nn.Module, layers: Sequence[int], heads: bool = True) -> None:
        self.model, self.layers, self.want_heads = model, list(layers), heads
        self.attn: dict[int, torch.Tensor] = {}
        self.heads: dict[int, torch.Tensor] = {}
        self.mlp: dict[int, torch.Tensor] = {}
        self.resid: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        cfg = model.config
        self.n_heads = cfg.num_attention_heads
        self.head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads

    def __enter__(self) -> "ComponentRecorder":
        blocks = self.model.model.layers
        for l in self.layers:
            blk = blocks[l]
            self._handles.append(blk.self_attn.register_forward_hook(self._store(self.attn, l)))
            self._handles.append(blk.mlp.register_forward_hook(self._store(self.mlp, l)))
            self._handles.append(blk.register_forward_hook(self._store(self.resid, l)))
            if self.want_heads:
                self._handles.append(blk.self_attn.o_proj.register_forward_pre_hook(self._heads(l, blk)))
        return self

    def _store(self, sink: dict, l: int):
        def hook(module, inputs, output):
            t = output if torch.is_tensor(output) else output[0]
            sink[l] = t[0].detach().float().cpu()
        return hook

    def _heads(self, l: int, blk: nn.Module):
        def hook(module, inputs):
            x = inputs[0][0].detach().float()                      # [T, H*hd]
            W = module.weight.detach().float()                    # [d, H*hd]
            T = x.shape[0]
            xh = x.view(T, self.n_heads, self.head_dim)            # [T, H, hd]
            Wh = W.view(W.shape[0], self.n_heads, self.head_dim)   # [d, H, hd]
            self.heads[l] = torch.einsum("thk,dhk->htd", xh, Wh).cpu()
        return hook

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
