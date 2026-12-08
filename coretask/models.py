"""Five GNNs for per-variable UNSAT-core prediction on the literal-clause graph. All share one interface:

    model(batch) -> one logit per variable (shape [num_vars_in_batch])

and one output head: the two literal embeddings of a variable, h(-x) and h(+x), are concatenated and passed
through a 2-layer MLP. Only the message passing differs:

  mean : RLAF's layer (Toenshoff & Grohe 2026): clauses read the MEAN of their literals, literals read the mean
         of their clauses plus their negation. Bounded by 1-WL colour refinement.
  gin  : GIN (Xu et al. 2019): SUM aggregation with a (1 + eps) self term: injective on multisets, so it
         matches 1-WL exactly; it cannot exceed it.
  gps  : GPS (Rampasek et al. 2022): the mean layer (local) plus multi-head attention among all literals of a
         formula (global), with Laplacian positional encodings so attention can tell positions apart.
  xor  : XOR-aware heterogeneous graph: the mean layer plus a third node type, one node per XOR constraint,
         exchanging messages with its literals through PyG's HeteroConv.
  rni  : random node initialisation (Abboud et al. 2021): the mean layer, with 16 random features appended to
         every literal, which breaks 1-WL ties with high probability.
  anf  : algebraic graph. The mean layer on the literal-clause graph, plus a node per equation group of the
         cipher's ANF (output relation, filter definition, LFSR feedback, fixed help bit) exchanging messages
         with the literals of its variables, and per-variable algebraic role features (is the variable a
         real unknown / an LFSR state bit / a filter / an output, and its clock). Tests whether exposing the
         cipher structure the plain clause graph hides helps on the hard instances where the others tie.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.utils import to_dense_batch

from coretask.layers import FeatureEncoder, GINLayer, MeanLayer
from coretask.data import PE_DIM, ANF_ROLE_DIM, ANF_EQN_DIM

MODELS = ("mean", "gin", "gps", "xor", "rni", "anf")
RNI_DIM = 16


class GPSLayer(nn.Module):
    """Local message passing (RLAF's mean layer) followed by global self-attention among each formula's literals.

    Attention runs over literals only (about 1,060 per CRYPTO formula), not over the ~8,400 clause nodes, so the
    cost per layer is about 1,060^2 per formula.
    """

    def __init__(self, channels: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.local = MeanLayer(channels, dropout)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, 2 * channels), nn.SiLU(), nn.Linear(2 * channels, channels))
        self.norm_ffn = nn.LayerNorm(channels)

    def forward(self, h_lit: Tensor, h_cls: Tensor, data: HeteroData) -> tuple[Tensor, Tensor]:
        h_lit, h_cls = self.local(h_lit, h_cls, data)
        dense, mask = to_dense_batch(h_lit, data["lit"].batch)          # [graphs, max_lits, channels]
        out, _ = self.attn(dense, dense, dense, key_padding_mask=~mask, need_weights=False)
        h_lit = self.norm_attn(h_lit + out[mask])
        h_lit = self.norm_ffn(h_lit + self.ffn(h_lit))
        return h_lit, h_cls


class XORLayer(nn.Module):
    """RLAF's mean layer on the CNF graph, then literal <-> XOR-node messages through a HeteroConv."""

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.local = MeanLayer(channels, dropout)
        # first literals -> XOR nodes, then XOR nodes -> literals (two half-steps, as in the CNF layer)
        self.to_xor = HeteroConv({("lit", "in", "xor"): SAGEConv(channels, channels, aggr="mean")})
        self.to_lit = HeteroConv({("xor", "has", "lit"): SAGEConv(channels, channels, aggr="mean")})
        self.norm_xor = nn.LayerNorm(channels)
        self.norm_lit = nn.LayerNorm(channels)

    def forward(self, h_lit, h_cls, h_xor, data: HeteroData):
        h_lit, h_cls = self.local(h_lit, h_cls, data)
        e = data["xor", "lit"].edge_index
        edges = {("lit", "in", "xor"): e.flip(0), ("xor", "has", "lit"): e}
        x = {"lit": h_lit, "xor": h_xor}
        h_xor = self.norm_xor(h_xor + self.to_xor(x, edges)["xor"])
        x["xor"] = h_xor
        h_lit = self.norm_lit(h_lit + self.to_lit(x, edges)["lit"])
        return h_lit, h_cls, h_xor


class ANFLayer(nn.Module):
    """RLAF's mean layer on the CNF graph, then literal <-> equation-node messages through a HeteroConv.

    Same shape as XORLayer, but the extra nodes are the cipher's equation groups (one per ANF equation),
    not just the XOR constraints, and they carry a type (output / filter / feedback / help).
    """

    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.local = MeanLayer(channels, dropout)
        self.to_eqn = HeteroConv({("lit", "in", "eqn"): SAGEConv(channels, channels, aggr="mean")})
        self.to_lit = HeteroConv({("eqn", "has", "lit"): SAGEConv(channels, channels, aggr="mean")})
        self.norm_eqn = nn.LayerNorm(channels)
        self.norm_lit = nn.LayerNorm(channels)

    def forward(self, h_lit, h_cls, h_eqn, data: HeteroData):
        h_lit, h_cls = self.local(h_lit, h_cls, data)
        e = data["eqn", "lit"].edge_index
        edges = {("lit", "in", "eqn"): e.flip(0), ("eqn", "has", "lit"): e}
        x = {"lit": h_lit, "eqn": h_eqn}
        h_eqn = self.norm_eqn(h_eqn + self.to_eqn(x, edges)["eqn"])
        x["eqn"] = h_eqn
        h_lit = self.norm_lit(h_lit + self.to_lit(x, edges)["lit"])
        return h_lit, h_cls, h_eqn


class CoreGNN(nn.Module):
    """Encoder -> `num_layers` message-passing layers of the chosen kind -> per-variable logit."""

    def __init__(self, kind: str, channels: int = 256, num_layers: int = 10, dropout: float = 0.0):
        super().__init__()
        assert kind in MODELS, kind
        self.kind = kind
        lit_in = 1 + (PE_DIM if kind == "gps" else 0) + (RNI_DIM if kind == "rni" else 0) \
                   + (ANF_ROLE_DIM if kind == "anf" else 0)
        self.lit_enc = FeatureEncoder(lit_in, channels, dropout)
        self.cls_enc = FeatureEncoder(1, channels, dropout)
        if kind == "xor":
            self.xor_enc = FeatureEncoder(2, channels, dropout)
            self.layers = nn.ModuleList([XORLayer(channels, dropout) for _ in range(num_layers)])
        elif kind == "anf":
            self.eqn_enc = FeatureEncoder(ANF_EQN_DIM, channels, dropout)
            self.layers = nn.ModuleList([ANFLayer(channels, dropout) for _ in range(num_layers)])
        elif kind == "gps":
            self.layers = nn.ModuleList([GPSLayer(channels, dropout=dropout) for _ in range(num_layers)])
        elif kind == "gin":
            self.layers = nn.ModuleList([GINLayer(channels, dropout) for _ in range(num_layers)])
        else:  # mean, rni
            self.layers = nn.ModuleList([MeanLayer(channels, dropout) for _ in range(num_layers)])
        self.head = nn.Sequential(nn.Linear(2 * channels, 2 * channels), nn.SiLU(), nn.Linear(2 * channels, 1))

    def lit_features(self, data: HeteroData) -> Tensor:
        """Log-degree, plus Laplacian PE (gps, random sign flip per eigenvector while training) or noise (rni)."""
        x = [data["lit"].x]
        if self.kind == "gps":
            pe = data["lit"].pe
            if self.training:  # eigenvectors are only defined up to sign
                pe = pe * (torch.randint(0, 2, (1, pe.shape[1]), device=pe.device) * 2 - 1)
            x.append(pe)
        if self.kind == "rni":
            # fresh noise every training step; a fixed generator at evaluation so predictions are repeatable
            gen = None if self.training else torch.Generator(device="cpu").manual_seed(0)
            noise = torch.randn(data["lit"].num_nodes, RNI_DIM, generator=gen).to(data["lit"].x.device)
            x.append(noise)
        if self.kind == "anf":
            x.append(data["lit"].anf)
        return torch.cat(x, dim=1)

    def forward(self, data: HeteroData) -> Tensor:
        h_lit = self.lit_enc(self.lit_features(data))
        h_cls = self.cls_enc(data["cls"].x)
        if self.kind == "xor":
            h_xor = self.xor_enc(data["xor"].x)
            for layer in self.layers:
                h_lit, h_cls, h_xor = layer(h_lit, h_cls, h_xor, data)
        elif self.kind == "anf":
            h_eqn = self.eqn_enc(data["eqn"].x)
            for layer in self.layers:
                h_lit, h_cls, h_eqn = layer(h_lit, h_cls, h_eqn, data)
        else:
            for layer in self.layers:
                h_lit, h_cls = layer(h_lit, h_cls, data)
        h_var = torch.cat([h_lit[0::2], h_lit[1::2]], dim=1)  # [h(-x), h(+x)] per variable
        return self.head(h_var).squeeze(-1)
