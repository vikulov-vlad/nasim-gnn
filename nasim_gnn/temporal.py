"""Event-driven TGN memory and a masked actor/critic for NASim.

Adapted from https://arxiv.org/abs/2006.10637: observation/action events,
cosine elapsed-time encoding, neighbor-memory messages, last-event aggregation,
GRU memory updates, and temporal graph attention. NASim steps are timestamps.
Only events already returned by the simulator can update memory before a decision.
Memory is explicit, external to model weights, and reset at episode boundaries.
"""

import numpy as np
import torch
from torch import nn

from nasim_gnn.model import GATv2Layer, as_batch, action_batch, select_actions


def temporal_batch(states, device="cpu"):
    if any(s.event_nodes is None or s.elapsed is None for s in states):
        raise ValueError("TGN requires GraphEnv temporal event metadata")
    inputs = as_batch(states, device)
    nodes = inputs[0].shape[1]
    events = np.zeros((len(states), nodes), dtype=bool)
    elapsed = np.zeros((len(states), nodes), dtype=np.float32)
    for i, state in enumerate(states):
        events[i, :len(state.x)] = state.event_nodes
        elapsed[i, :len(state.x)] = state.elapsed
    return (*inputs, torch.as_tensor(events, device=device),
            torch.as_tensor(elapsed, device=device),
            torch.as_tensor([s.previous_action for s in states], device=device),
            *action_batch(states, device))


def temporal_forward(model, inputs, memory):
    return model(*inputs[:6], memory, *inputs[6:])


class TimeEncoding(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.frequency = nn.Parameter(1 / 10 ** torch.linspace(0, 3, dimension))
        self.phase = nn.Parameter(torch.zeros(dimension))

    def forward(self, elapsed):
        return torch.cos(elapsed[..., None] * self.frequency + self.phase)


class TGNActorCritic(nn.Module):
    def __init__(self, node_dim, n_types, targets, types, discovered_idx, hidden=64,
                 layers=2, attention_heads=4, time_dim=16, variant="tgn"):
        super().__init__()
        if variant not in ("tgn", "gru", "tgn-no-memory"):
            raise ValueError("Unknown temporal variant")
        self.variant = variant
        self.hidden = hidden
        self.n_types = n_types
        self.discovered_idx = discovered_idx
        self.register_buffer("targets", torch.as_tensor(targets, dtype=torch.long))
        self.register_buffer("types", torch.as_tensor(types, dtype=torch.long))
        self.time_encoder = TimeEncoding(time_dim)
        self.raw_message = nn.Sequential(
            nn.Linear(2 * hidden + node_dim + n_types + time_dim, hidden), nn.ReLU()
        )
        self.memory_updater = nn.GRUCell(hidden, hidden) if variant != "tgn-no-memory" else None
        self.embedding = nn.Sequential(
            nn.Linear(node_dim + hidden + time_dim, hidden), nn.ReLU()
        )
        self.messages = nn.ModuleList([GATv2Layer(hidden, attention_heads)
                                       for _ in range(layers if variant != "gru" else 0)])
        self.actor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_types))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        # Start close to a uniform masked policy, with modest initial value estimates.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def initial_memory(self, batch, nodes):
        return self.embedding[0].weight.new_zeros(batch, nodes, self.hidden)

    def forward(self, x, edges, mask, event_nodes, elapsed, previous_action, memory,
                targets=None, types=None):
        batch, nodes, _ = x.shape
        targets = self.targets if targets is None else targets
        types = self.types if types is None else types
        if self.variant == "tgn-no-memory":
            memory = torch.zeros_like(memory)
        adjacency = edges.bool().any(1).to(x.dtype)
        neighbor_memory = torch.bmm(adjacency, memory) / adjacency.sum(-1, keepdim=True).clamp(min=1)
        if self.variant == "gru":
            neighbor_memory = torch.zeros_like(memory)
        # NASim exposes an action target and type, but no observed source-host ID.
        event_type = x.new_zeros(batch, nodes, self.n_types)
        active = previous_action >= 0
        safe_action = previous_action.clamp(min=0)
        rows = torch.arange(batch, device=x.device)
        target = targets[safe_action] if targets.ndim == 1 else targets[rows, safe_action]
        kind = types[safe_action] if types.ndim == 1 else types[rows, safe_action]
        event_type[rows, target, kind] = active.to(x.dtype)
        message = self.raw_message(torch.cat(
            (memory, neighbor_memory, x, event_type, self.time_encoder(elapsed)), dim=-1
        ))
        updated = (message if self.memory_updater is None else
                   self.memory_updater(message.reshape(-1, self.hidden),
                                       memory.reshape(-1, self.hidden)).reshape_as(memory))
        memory = torch.where(event_nodes[..., None], updated, memory)
        age = elapsed.masked_fill(event_nodes, 0)
        h = self.embedding(torch.cat((x, memory, self.time_encoder(age)), dim=-1))
        for layer in self.messages:
            h = layer(h, edges)
        visible = x[:, :, self.discovered_idx:self.discovered_idx + 1]
        pooled = (h * visible).sum(1) / visible.sum(1).clamp(min=1)
        context = pooled[:, None, :].expand(-1, nodes, -1)
        logits = select_actions(self.actor(torch.cat((h, context), dim=-1)), targets, types)
        if self.variant == "tgn-no-memory":
            memory = torch.zeros_like(memory)
        return logits.masked_fill(~mask, -torch.inf), self.critic(pooled).squeeze(-1), memory


class TGNPolicy:
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.reset()

    def reset(self):
        self.memory = None
        self.last_time = None

    @torch.no_grad()
    def __call__(self, state):
        if self.memory is None or state.time == 0:
            self.memory = self.model.initial_memory(1, state.x.shape[0])
            self.last_time = None
        if self.last_time is not None and state.time != self.last_time + 1:
            raise ValueError("TGN policy must consume consecutive observations in time order")
        logits, _, self.memory = temporal_forward(self.model, temporal_batch([state], self.device), self.memory)
        self.last_time = state.time
        return int(logits.argmax(-1).item())
