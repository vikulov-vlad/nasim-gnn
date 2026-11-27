"""Observation-only controls: static PPO encoders and a rule-based comparator.

With layers=0, the PPO control uses a shared host MLP and visible-host mean
pooling. The heuristic ranks masked actions by type and observed attempt count.
"""

import numpy as np
import torch
from torch import nn

from nasim_gnn.model import GATv2Layer, MessageLayer, select_actions


def observation_heuristic(type_names, value_index, attempts_index, targets=None, types=None):
    """Fixed priorities over the current action mask, using belief features only.

    ``value_index`` locates the (scaled) observed host value in a feature row and
    ``attempts_index`` the first attempt counter; both depend on the feature mode.
    Portable states carry their own action targets/types; address-mode states
    use the fixed ``targets``/``types`` schema arrays passed here.
    """
    type_names = list(type_names)
    targets = None if targets is None else np.asarray(targets)
    types = None if types is None else np.asarray(types)

    def policy(state):
        action_targets = targets if state.action_targets is None else state.action_targets
        action_types = types if state.action_types is None else state.action_types
        if action_targets is None or action_types is None:
            raise ValueError("Heuristic needs action targets and types")
        scores = np.full(len(state.mask), -np.inf)
        for action in np.flatnonzero(state.mask):
            host, kind = action_targets[action], action_types[action]
            row, name = state.x[host], type_names[kind]
            score = 0.0
            if name.startswith("pe_"):
                score = 9.0 if row[value_index] > 0 else 1.0
            elif name == "subnet_scan":
                score = 8.0
            elif name == "service_scan":
                score = 6.0
            elif name.startswith("e_"):
                score = 5.0
            # Failed/repeated attempts gradually lose priority. No hidden target
            # location, service, firewall, or construction witness is consulted.
            scores[action] = score - 20 * row[attempts_index + kind]
        return int(scores.argmax())
    return policy


def heuristic_policy(belief):
    """The same heuristic for a BeliefGraph in either feature mode.

    Rows are [raw block][known x5][attempts x n_types][aux x4]; portable mode
    removes the leading address block, which ``feature_base`` accounts for.
    """
    return observation_heuristic(belief.type_names, belief.feature_base + 3,
                                 belief.node_dim - 4 - belief.n_types,
                                 belief.targets, belief.types)


class ControlActorCritic(nn.Module):
    def __init__(self, node_dim, n_types, targets, types, discovered_idx, hidden=64,
                 layers=2, attention_heads=4, backbone="mean", time_dim=16):
        super().__init__()
        if backbone not in ("mean", "gatv2"):
            raise ValueError("Static PPO backbone must be mean or gatv2")
        self.hidden, self.discovered_idx = hidden, discovered_idx
        self.register_buffer("targets", torch.as_tensor(targets, dtype=torch.long))
        self.register_buffer("types", torch.as_tensor(types, dtype=torch.long))
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden), nn.ReLU())
        self.messages = nn.ModuleList([
            MessageLayer(hidden) if backbone == "mean" else GATv2Layer(hidden, attention_heads)
            for _ in range(layers)
        ])
        self.actor = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_types))
        self.critic = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic[-1].bias)

    def initial_memory(self, batch, nodes):
        return self.encoder[0].weight.new_zeros(batch, nodes, self.hidden)

    def forward(self, x, edges, mask, event_nodes, elapsed, previous_action, memory,
                targets=None, types=None):
        h = self.encoder(x)
        for layer in self.messages:
            h = layer(h, edges)
        visible = x[:, :, self.discovered_idx:self.discovered_idx + 1]
        pooled = (h * visible).sum(1) / visible.sum(1).clamp(min=1)
        context = pooled[:, None].expand(-1, h.shape[1], -1)
        logits = select_actions(self.actor(torch.cat((h, context), -1)),
                                self.targets if targets is None else targets,
                                self.types if types is None else types)
        return logits.masked_fill(~mask, -torch.inf), self.critic(pooled).squeeze(-1), torch.zeros_like(memory)
