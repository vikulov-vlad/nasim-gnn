"""Relational message passing and a shared host/action dueling Q head."""

import torch
from torch import nn
from torch.nn import functional as F


class MessageLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.self_linear = nn.Linear(hidden, hidden)
        self.relations = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(2)])
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edges):
        message = self.self_linear(h)
        for r, linear in enumerate(self.relations):
            adjacency = edges[:, r]
            mean = torch.bmm(adjacency, h) / adjacency.sum(-1, keepdim=True).clamp(min=1)
            message = message + linear(mean)
        return torch.relu(self.norm(message) + h)


class GATv2Layer(nn.Module):
    """Dense, edge-aware GATv2 with concatenated heads and explicit self-loops.

    e_ij = a^T LeakyReLU(W_query h_i + W_source h_j + W_edge edge_ij).
    The nonlinearity precedes the attention projection, allowing query-dependent
    neighbor rankings. The two input relation indicators are edge features, and
    their union determines adjacency. Self-loops have zero edge features.
    Reference: https://arxiv.org/abs/2105.14491 and PyG's GATv2Conv equations.
    """

    def __init__(self, hidden, heads=4):
        super().__init__()
        if heads < 1 or hidden % heads:
            raise ValueError("GATv2 hidden width must be divisible by positive heads")
        self.heads = heads
        self.head_dim = hidden // heads
        self.query = nn.Linear(hidden, hidden)
        self.source = nn.Linear(hidden, hidden)
        self.edge = nn.Linear(2, hidden, bias=False)
        self.att = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.att)
        self.bias = nn.Parameter(torch.zeros(hidden))
        self.norm = nn.LayerNorm(hidden)

    def attention(self, h, edges):
        batch, nodes, _ = h.shape
        query = self.query(h).view(batch, nodes, self.heads, self.head_dim)
        source = self.source(h).view(batch, nodes, self.heads, self.head_dim)
        # edges[b, relation, receiver, sender]
        edge_features = edges.permute(0, 2, 3, 1)
        identity = torch.eye(nodes, device=h.device, dtype=torch.bool)
        edge_features = edge_features.masked_fill(identity[None, :, :, None], 0)
        edge_embedding = self.edge(edge_features).view(
            batch, nodes, nodes, self.heads, self.head_dim
        )
        pair = query[:, :, None] + source[:, None, :] + edge_embedding
        scores = (F.leaky_relu(pair, negative_slope=0.2) * self.att).sum(-1)
        allowed = edges.bool().any(1) | identity[None]
        # Every receiver has a self-loop, including undiscovered/isolated nodes.
        weights = scores.masked_fill(~allowed[..., None], -torch.inf).softmax(dim=2)
        return source, weights

    def forward(self, h, edges):
        source, weights = self.attention(h, edges)
        # [batch, head, receiver, sender] @ [batch, head, sender, channel]
        messages = torch.matmul(weights.permute(0, 3, 1, 2), source.permute(0, 2, 1, 3))
        messages = messages.permute(0, 2, 1, 3).reshape_as(h) + self.bias
        return torch.relu(self.norm(messages) + h)


class GraphQNetwork(nn.Module):
    def __init__(self, node_dim, n_types, targets, types, discovered_idx, hidden=64, layers=2,
                 backbone="mean", attention_heads=4):
        super().__init__()
        if backbone not in ("mean", "gatv2", "nbfnet"):
            raise ValueError(f"Unknown backbone: {backbone}")
        self.discovered_idx = discovered_idx
        self.register_buffer("targets", torch.as_tensor(targets, dtype=torch.long))
        self.register_buffer("types", torch.as_tensor(types, dtype=torch.long))
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.backbone = backbone
        self.messages = nn.ModuleList([
            MessageLayer(hidden) if backbone == "mean" else GATv2Layer(hidden, attention_heads)
            for _ in range(layers if backbone != "nbfnet" else 0)
        ])
        if backbone == "nbfnet":
            from nasim_gnn.nbfnet import BellmanFordEncoder

            self.paths = BellmanFordEncoder(hidden, layers, discovered_idx)
            self.fusion = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.ReLU())
        self.advantage = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, n_types)
        )
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, edges, mask, targets=None, types=None):
        h = self.encoder(x)
        if self.backbone == "nbfnet":
            h = self.fusion(torch.cat((h, self.paths(h, x, edges)), dim=-1))
        for layer in self.messages:
            h = layer(h, edges)
        visible = x[:, :, self.discovered_idx:self.discovered_idx + 1]
        pooled = (h * visible).sum(1) / visible.sum(1).clamp(min=1)
        context = pooled[:, None, :].expand(-1, h.shape[1], -1)
        advantage = self.advantage(torch.cat((h, context), dim=-1))
        advantage = select_actions(advantage, self.targets if targets is None else targets,
                                   self.types if types is None else types)
        mean = (advantage * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.value(pooled) + advantage - mean


def as_batch(states, device="cpu"):
    import numpy as np
    nodes = max(len(s.x) for s in states)
    actions = max(len(s.mask) for s in states)
    if any(s.x.shape[1] != states[0].x.shape[1] for s in states):
        raise ValueError("Batch feature vocabularies do not match")
    x = np.zeros((len(states), nodes, states[0].x.shape[1]), dtype=np.float32)
    edges = np.zeros((len(states), 2, nodes, nodes), dtype=np.float32)
    mask = np.zeros((len(states), actions), dtype=bool)
    for i, state in enumerate(states):
        n, a = len(state.x), len(state.mask)
        x[i, :n], edges[i, :, :n, :n], mask[i, :a] = state.x, state.edges, state.mask
    return tuple(torch.as_tensor(item, device=device) for item in (x, edges, mask))


def action_batch(states, device="cpu"):
    """Padding is never selectable. Legacy checkpoints use their fixed mapping."""
    if all(s.action_targets is None and s.action_types is None for s in states):
        return ()
    if any(s.action_targets is None or s.action_types is None for s in states):
        raise ValueError("Cannot mix portable and address-based states")
    size = max(len(s.mask) for s in states)
    result = []
    for field in ("action_targets", "action_types"):
        array = torch.zeros(len(states), size, dtype=torch.long, device=device)
        for i, state in enumerate(states):
            array[i, :len(state.mask)] = torch.as_tensor(getattr(state, field), device=device)
        result.append(array)
    return tuple(result)


def q_batch(states, device="cpu"):
    return (*as_batch(states, device), *action_batch(states, device))


def select_actions(values, targets, types):
    if targets.ndim == 1:
        return values[:, targets, types]
    return values[torch.arange(len(values), device=values.device)[:, None], targets, types]
