"""Optional mechanistic analysis: layer CKA, J-lens structure, and which components
write the latent intermediate's J-coordinate (residual-stream decomposition)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from jspace import viz
from jspace.experiments.common import Ctx, result_block
from jspace.hooks import ComponentRecorder
from jspace.metrics import linear_cka
from jspace.readout import NonFiniteOutput
from jspace.tasks import two_hop_splits
from jspace.tokens import concept_ids


def run(ctx: Ctx, texts: list[str], numerics: list[dict]) -> dict:
    n = ctx.cfg["experiments"]["MECH"]["n_cka_texts"]
    L = ctx.reader.n_layers
    reps: list[list[torch.Tensor]] = [[] for _ in range(L)]
    for t in texts[:n]:
        r = ctx.reader.residuals(ctx.ids(t)[:, :64])
        for l in range(L):
            reps[l].append(r[l, 8:].cpu())
    X = [torch.cat(v) for v in reps]
    cka = np.array([[linear_cka(X[i], X[j]) for j in range(L)] for i in range(L)])
    figs = [viz.matrix(cka, "Layer x layer linear CKA (held-out text)", ctx.fig("mech_cka.png"),
                       "layer", "layer", [str(i) for i in range(L)], "CKA")]
    # J-coordinate writes
    rows = []
    for it in two_hop_splits(ctx.cfg["seed"])["A"]:
        ids = ctx.ids(it.prompt)
        tid = concept_ids(ctx.tok, [it.intermediate])[0][:1]
        if not tid:
            continue
        with ComponentRecorder(ctx.model, range(L - 1), heads=False) as rec:
            ctx.logprobs(ids)
        for l in range(L - 1):
            try:
                v = ctx.reader.directions(tid, l)[0].cpu()
            except NonFiniteOutput:              # unusable lens at this layer: record NaN, never a number
                rows.append({"item": it.name, "layer": l, "attn_write": float("nan"), "mlp_write": float("nan"),
                             "resid_coord": float("nan")})
                continue
            rows.append({"item": it.name, "layer": l, "attn_write": float(rec.attn[l][-1] @ v),
                         "mlp_write": float(rec.mlp[l][-1] @ v), "resid_coord": float(rec.resid[l][-1] @ v)})
    wdf = pd.DataFrame(rows)
    tables = [ctx.save_df(pd.DataFrame(cka), "mech_cka.csv"), ctx.save_df(wdf, "mech_component_writes.csv"),
              ctx.save_df(pd.DataFrame(numerics), "mech_lens_numerics.csv")]
    if len(wdf):
        m = wdf.groupby("layer")[["attn_write", "mlp_write"]].mean()
        figs.append(viz.lines_by_layer({"attention output": m["attn_write"].values, "MLP output": m["mlp_write"].values},
                                       "Writes onto the latent intermediate's J-direction (last position)",
                                       "projection", ctx.fig("mech_component_writes.png"), band=ctx.band))
    nd = pd.DataFrame(numerics)
    if len(nd):
        figs.append(viz.lines_by_layer({"effective rank / d": (nd["effective_rank"] / ctx.reader.d_model).values,
                                        "mean diag(J)": nd["diag_mean"].values},
                                       "J_l structure by source layer", "value", ctx.fig("mech_J_structure.png"),
                                       xs=nd["layer"].tolist(), band=ctx.band))
    blocks = (cka[ctx.band][:, ctx.band].mean(), cka[: ctx.band[0]][:, : ctx.band[0]].mean() if ctx.band[0] > 0 else float("nan"))
    return result_block(
        "Mechanistic analysis (optional)",
        "There is an intermediate band of layers with distinctive representational structure.",
        "Linear CKA between layers on held-out text; per-layer J_l spectra; attention vs MLP writes onto the "
        "intermediate's J-direction.",
        observations=[f"Mean CKA within band = {blocks[0]:.2f}; within early layers = {blocks[1]:.2f}."],
        quantitative={"cka_within_band": float(blocks[0]), "cka_within_early": float(blocks[1])},
        evidence="Descriptive", rationale="descriptive analysis; no hypothesis test", figures=figs, tables=tables,
        limitations=["CKA block structure is suggestive only; the band is set a priori (paper fraction) unless auto."])
