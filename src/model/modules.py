import numpy as np
import torch
import torch_sparse
from torch import Tensor, nn as nn
from torch_geometric.data import HeteroData
from torch_sparse import SparseTensor


def flip_lit_emb(x_lit: Tensor) -> Tensor:
    x_flip = torch.empty_like(x_lit)
    x_flip[0::2] = x_lit[1::2]
    x_flip[1::2] = x_lit[0::2]
    return x_flip


def aggregate(adj: SparseTensor, x: Tensor, aggr: str | list[str]):
    if isinstance(aggr, str):
        return torch_sparse.matmul(adj, x, reduce=aggr)
    else:
        assert x.shape[1] % len(aggr) == 0
        split_size = x.shape[1] // len(aggr)
        result = []
        for x_split, aggr_split in zip(torch.split(x, split_size, dim=1), aggr):
            y_split = torch_sparse.matmul(adj, x_split, reduce=aggr_split)
            result.append(y_split)
        return torch.cat(result, dim=1)


def cached_adjacency(data: HeteroData) -> tuple[SparseTensor, SparseTensor]:
    """
    Clause -> literal and literal -> clause adjacency as SparseTensors (memory-efficient aggregation).
    Built in the first layer and cached on the batch for the following layers.
    """
    if "cls_adj" in data["cls", "lit"]:
        cls_adj = data["cls", "lit"].cls_adj
    else:
        edge_index = data["cls", "lit"].edge_index
        size = (data["cls"].num_nodes, data["lit"].num_nodes)
        cls_adj = SparseTensor.from_edge_index(edge_index, sparse_sizes=size)
        data["cls", "lit"].cls_adj = cls_adj

    if "lit_adj" in data["cls", "lit"]:
        lit_adj = data["cls", "lit"].lit_adj
    else:
        lit_adj = cls_adj.t()
        data["cls", "lit"].lit_adj = lit_adj
    return cls_adj, lit_adj


class GNNLayer(nn.Module):

    def __init__(self, channels: int, aggr: str | list[str], dropout: float = 0.0):
        super(GNNLayer, self).__init__()
        self.channels = channels
        self.dropout = dropout

        if isinstance(aggr, str):
            aggr = [aggr]
        self.aggr = aggr

        self.lit_norm = nn.LayerNorm(channels)
        self.cls_norm = nn.LayerNorm(channels)

        lit_dim_in = 3 * channels
        self.lit_up = nn.Sequential(
            nn.Linear(lit_dim_in, channels),
            nn.SiLU(),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(channels, channels),
        )
        self.cls_up = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.SiLU(),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(channels, channels),
        )

    def forward(self, h_lit, h_cls, data: HeteroData) -> tuple[Tensor, Tensor]:
        """
        :param h_lit:
        :param h_cls:
        :param data:
        :return:
        """
        cls_adj, lit_adj = cached_adjacency(data)

        # literal -> clause message pass
        z_cls = [h_cls, aggregate(cls_adj, h_lit, self.aggr)]
        z_cls = torch.cat(z_cls, dim=1)
        h_cls = h_cls + self.cls_up(z_cls)
        h_cls = self.cls_norm(h_cls)

        # clause -> literal message pass
        z_lit = [h_lit, flip_lit_emb(h_lit), aggregate(lit_adj, h_cls, self.aggr)]
        z_lit = torch.cat(z_lit, dim=1)
        h_lit = h_lit + self.lit_up(z_lit)
        h_lit = self.lit_norm(h_lit)

        return h_lit, h_cls


class GINLayer(nn.Module):
    """
    GIN variant of GNNLayer (Xu et al., ICLR 2019, GIN-eps), selected with `model.aggr=gin`.

    Neighbours are summed, and a node's own embedding enters as (1 + eps) * h + sum(neighbours), with one learnable
    eps per node type (initialised at 0), instead of being concatenated with the mean of the neighbours. Everything
    else is the same as GNNLayer: a residual update per node type through a 2-layer SiLU MLP, then LayerNorm, and the
    negated literal's embedding as a separate input to the literal update.
    """

    def __init__(self, channels: int, dropout: float = 0.0):
        super(GINLayer, self).__init__()
        self.channels = channels
        self.dropout = dropout

        self.eps_cls = nn.Parameter(torch.zeros(1))
        self.eps_lit = nn.Parameter(torch.zeros(1))

        self.lit_norm = nn.LayerNorm(channels)
        self.cls_norm = nn.LayerNorm(channels)

        # input: [(1 + eps) * h_lit + sum of its clauses, h_negated_lit]
        self.lit_up = nn.Sequential(
            nn.Linear(2 * channels, channels),
            nn.SiLU(),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(channels, channels),
        )
        # input: (1 + eps) * h_cls + sum of its literals
        self.cls_up = nn.Sequential(
            nn.Linear(channels, channels),
            nn.SiLU(),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(channels, channels),
        )

    def forward(self, h_lit, h_cls, data: HeteroData) -> tuple[Tensor, Tensor]:
        cls_adj, lit_adj = cached_adjacency(data)

        # literal -> clause message pass
        z_cls = (1 + self.eps_cls) * h_cls + torch_sparse.matmul(cls_adj, h_lit, reduce="sum")
        h_cls = self.cls_norm(h_cls + self.cls_up(z_cls))

        # clause -> literal message pass
        z_lit = (1 + self.eps_lit) * h_lit + torch_sparse.matmul(lit_adj, h_cls, reduce="sum")
        z_lit = torch.cat([z_lit, flip_lit_emb(h_lit)], dim=1)
        h_lit = self.lit_norm(h_lit + self.lit_up(z_lit))

        return h_lit, h_cls


class SinusoidalNumericalEncoder(nn.Module):
    # Sinusoidal node feature encoder
    def __init__(self, channels_in: int, channels_out: int, gamma: float = 1.0, dropout: float = 0.0):
        super(SinusoidalNumericalEncoder, self).__init__()
        assert channels_out // 2

        self.scale = 1 / np.sqrt(channels_out / 2)
        self.lin = nn.Linear(channels_in, channels_out // 2, bias=False)
        torch.nn.init.normal_(self.lin.weight, 0.0, gamma**-2)

        self.mlp = nn.Sequential(
            nn.Linear(channels_out, channels_out),
            nn.SiLU(),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(channels_out, channels_out),
            nn.LayerNorm(channels_out),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.lin(x)
        x = torch.cat([x.sin(), x.cos()], dim=-1)
        x.mul_(self.scale)
        return self.mlp(x)


class FeatureEncoder(nn.Module):
    # Simple MLP-based node feature encoder
    def __init__(self, channels_in: int, channels_out: int, dropout: float = 0.0):
        super(FeatureEncoder, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels_in, 2 * channels_out),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout, inplace=True),
            nn.Linear(2 * channels_out, channels_out),
            nn.LayerNorm(channels_out),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)
