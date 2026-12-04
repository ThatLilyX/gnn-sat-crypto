"""Message-passing layers on the literal-clause graph, in plain PyG (no torch_sparse).

These reproduce RLAF's GNN layer (Toenshoff & Grohe, ICLR 2026; toenshoff/RLAF, MIT licence, src/model/modules.py)
and the GIN variant we added, with PyG's built-in `scatter` in place of torch_sparse sparse-matrix products.
Parameter names match RLAF's modules, so an RLAF state dict loads unchanged; tests/test_layers.py checks the
outputs agree.

Notation: literals are interleaved per variable (index 2(v-1) is -v, 2(v-1)+1 is +v), so swapping each even/odd
pair maps every literal to its negation. Edges ("cls", "to", "lit") go from a clause to each of its literals.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.utils import scatter


def flip_lit_emb(h_lit: Tensor) -> Tensor:
    """Embedding of each literal's negation: swap every (-x, +x) pair."""
    return h_lit.view(-1, 2, h_lit.shape[-1]).flip(1).reshape(h_lit.shape)


def to_clauses(h_lit: Tensor, data: HeteroData, reduce: str) -> Tensor:
    """Aggregate literal embeddings into their clauses (mean or sum over each clause's literals)."""
    cls, lit = data["cls", "lit"].edge_index
    return scatter(h_lit[lit], cls, dim=0, dim_size=data["cls"].num_nodes, reduce=reduce)


def to_literals(h_cls: Tensor, data: HeteroData, reduce: str) -> Tensor:
    """Aggregate clause embeddings into their literals (mean or sum over the clauses containing each literal)."""
    cls, lit = data["cls", "lit"].edge_index
    return scatter(h_cls[cls], lit, dim=0, dim_size=data["lit"].num_nodes, reduce=reduce)


def mlp(dim_in: int, channels: int, dropout: float) -> nn.Sequential:
    """2-layer SiLU MLP used for every update (RLAF's U_cls / U_lit)."""
    return nn.Sequential(nn.Linear(dim_in, channels), nn.SiLU(), nn.Dropout(dropout), nn.Linear(channels, channels))


class MeanLayer(nn.Module):
    """RLAF's layer: two half-steps, each a residual MLP update followed by LayerNorm.

        h_c <- LN(h_c + U_cls([h_c, mean_{l in c} h_l]))
        h_l <- LN(h_l + U_lit([h_l, h_{-l}, mean_{c ni l} h_c]))

    Mean aggregation makes the layer at most as discriminative as 1-WL colour refinement.
    """

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.cls_up = mlp(2 * channels, channels, dropout)
        self.lit_up = mlp(3 * channels, channels, dropout)
        self.cls_norm = nn.LayerNorm(channels)
        self.lit_norm = nn.LayerNorm(channels)

    def forward(self, h_lit: Tensor, h_cls: Tensor, data: HeteroData) -> tuple[Tensor, Tensor]:
        h_cls = self.cls_norm(h_cls + self.cls_up(torch.cat([h_cls, to_clauses(h_lit, data, "mean")], 1)))
        z_lit = torch.cat([h_lit, flip_lit_emb(h_lit), to_literals(h_cls, data, "mean")], 1)
        h_lit = self.lit_norm(h_lit + self.lit_up(z_lit))
        return h_lit, h_cls


class GINLayer(nn.Module):
    """GIN-eps variant (Xu et al., ICLR 2019): SUM aggregation, and the node's own state enters as (1 + eps) * h.

        h_c <- LN(h_c + U_cls((1 + eps_c) h_c + sum_{l in c} h_l))
        h_l <- LN(h_l + U_lit([(1 + eps_l) h_l + sum_{c ni l} h_c, h_{-l}]))

    Sum over a multiset is injective (with a suitable MLP), so this matches 1-WL; it cannot go beyond it.
    """

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.eps_cls = nn.Parameter(torch.zeros(1))
        self.eps_lit = nn.Parameter(torch.zeros(1))
        self.cls_up = mlp(channels, channels, dropout)
        self.lit_up = mlp(2 * channels, channels, dropout)
        self.cls_norm = nn.LayerNorm(channels)
        self.lit_norm = nn.LayerNorm(channels)

    def forward(self, h_lit: Tensor, h_cls: Tensor, data: HeteroData) -> tuple[Tensor, Tensor]:
        z_cls = (1 + self.eps_cls) * h_cls + to_clauses(h_lit, data, "sum")
        h_cls = self.cls_norm(h_cls + self.cls_up(z_cls))
        z_lit = (1 + self.eps_lit) * h_lit + to_literals(h_cls, data, "sum")
        h_lit = self.lit_norm(h_lit + self.lit_up(torch.cat([z_lit, flip_lit_emb(h_lit)], 1)))
        return h_lit, h_cls


class FeatureEncoder(nn.Module):
    """Input encoder (RLAF's): Linear -> SiLU -> Linear -> LayerNorm, from raw features to `channels`."""

    def __init__(self, channels_in: int, channels_out: int, dropout: float = 0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels_in, 2 * channels_out), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(2 * channels_out, channels_out), nn.LayerNorm(channels_out),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)
