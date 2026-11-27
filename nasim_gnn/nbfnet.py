"""A multi-source, observation-conditioned NBFNet adaptation for NASim action values.

Reference: https://arxiv.org/abs/2106.06935. This is a value-function encoder,
not the paper's knowledge-graph link-prediction experiment. A virtual attacker
source connects to observed footholds (or reachable entry hosts before access).
One state-conditioned query summarizes these sources. The learned INDICATOR is
zero away from sources; MESSAGE uses a query-conditioned DistMult product;
AGGREGATE sums incoming messages and reinjects the boundary at every depth.
Raw node attributes are fused with the resulting paths by GraphQNetwork.
"""

import torch
from torch import nn


class BellmanFordLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.relation = nn.Linear(hidden, 2 * hidden)
        self.aggregate = nn.Linear(2 * hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edges, query, boundary, reached):
        relations = self.relation(query).reshape(h.shape[0], 2, h.shape[-1])
        incoming = boundary
        for relation in range(2):
            incoming = incoming + torch.bmm(
                edges[:, relation], h * relations[:, relation, None, :]
            )
        reached = reached | (torch.bmm(edges.sum(1), reached.to(edges.dtype)) > 0)
        updated = torch.relu(self.norm(self.aggregate(torch.cat((h, incoming), -1))) + h)
        # Learned biases must not invent a path to a disconnected node.
        return updated * reached, reached


class BellmanFordEncoder(nn.Module):
    def __init__(self, hidden, layers, discovered_idx):
        super().__init__()
        if layers < 1:
            raise ValueError("NBFNet requires at least one propagation layer")
        self.discovered_idx = discovered_idx
        self.query = nn.Linear(hidden, hidden)
        self.layers = nn.ModuleList([BellmanFordLayer(hidden) for _ in range(layers)])

    def source_mask(self, x):
        index = self.discovered_idx
        visible = x[:, :, index:index + 1] > 0
        footholds = visible & (x[:, :, index + 3:index + 4] > 0)
        entry = visible & (x[:, :, index - 1:index] > 0)
        sources = torch.where(footholds.any(1, keepdim=True), footholds, entry)
        return torch.where(sources.any(1, keepdim=True), sources, visible)

    def forward(self, node_features, x, edges):
        sources = self.source_mask(x)
        pooled = (node_features * sources).sum(1) / sources.sum(1).clamp(min=1)
        query = self.query(pooled)
        boundary = sources * query[:, None, :]
        h, reached = boundary, sources
        for layer in self.layers:
            h, reached = layer(h, edges, query, boundary, reached)
        return h
