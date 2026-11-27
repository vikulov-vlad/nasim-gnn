"""Test the GATv2 math independently, including dynamic attention rankings."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from nasim_gnn.agent import Config, DQNAgent, load_policy, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.model import GATv2Layer, GraphQNetwork, as_batch


def test_gatv2_matches_independent_edge_loop():
    torch.manual_seed(7)
    layer = GATv2Layer(8, heads=2).double()
    h = torch.randn(2, 4, 8, dtype=torch.double)
    edges = torch.zeros(2, 2, 4, 4, dtype=torch.double)
    edges[:, 0, 0, 1] = 1
    edges[:, 1, 0, 2] = 1
    edges[:, :, 2, 1] = 1  # Both relation indicators must be retained.
    projected_source = layer.source(h).view(2, 4, 2, 4)
    projected_query = layer.query(h).view(2, 4, 2, 4)
    reference = torch.zeros_like(h)
    for b in range(2):
        for i in range(4):
            neighbors = [j for j in range(4) if i == j or bool(edges[b, :, i, j].any())]
            for head in range(2):
                scores = []
                for j in neighbors:
                    features = edges[b, :, i, j] if i != j else torch.zeros(2, dtype=h.dtype)
                    edge = layer.edge(features).view(2, 4)[head]
                    pair = projected_query[b, i, head] + projected_source[b, j, head] + edge
                    scores.append((F.leaky_relu(pair, 0.2) * layer.att[head]).sum())
                weights = torch.stack(scores).softmax(0)
                values = projected_source[b, neighbors, head]
                reference[b, i, head * 4:(head + 1) * 4] = (weights[:, None] * values).sum(0)
    reference = torch.relu(layer.norm(reference + layer.bias) + h)
    torch.testing.assert_close(layer(h, edges), reference, atol=1e-10, rtol=1e-10)


def test_neighbor_ranking_depends_on_query():
    layer = GATv2Layer(4, heads=1)
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.query.weight[0, 0] = 1
        layer.query.weight[1, 1] = 1
        layer.source.weight[0, 2] = 1
        layer.source.weight[1, 3] = 1
        layer.att[0, :2] = 1
    h = torch.tensor([[[1., -1., 0., 0.], [-1., 1., 0., 0.],
                       [0., 0., 1., -1.], [0., 0., -1., 1.]]])
    edges = torch.zeros(1, 2, 4, 4)
    edges[0, 0, :2, 2:] = 1
    _, attention = layer.attention(h, edges)
    assert attention[0, 0, 2, 0] > attention[0, 0, 3, 0]
    assert attention[0, 1, 2, 0] < attention[0, 1, 3, 0]


def test_attention_mask_self_loops_and_normalization():
    torch.manual_seed(0)
    layer = GATv2Layer(8, heads=2)
    h = torch.randn(1, 3, 8)
    edges = torch.zeros(1, 2, 3, 3)
    edges[0, 0, 0, 1] = 1
    _, weights = layer.attention(h, edges)
    torch.testing.assert_close(weights.sum(2), torch.ones(1, 3, 2))
    assert not weights[0, 0, 2].any()
    assert not weights[0, 1, 0].any()  # Do not invent a reverse edge.
    assert (weights[0, 2, 2] == 1).all()  # Isolated node attends only to itself.
    assert torch.isfinite(layer(h, edges)).all()


def test_gatv2_permutation_equivariance_and_gradients():
    seed_everything(1)
    layer = GATv2Layer(8, heads=2)
    h = torch.randn(2, 4, 8, requires_grad=True)
    edges = torch.randint(0, 2, (2, 2, 4, 4)).float()
    permutation = torch.tensor([3, 0, 2, 1])
    expected = layer(h, edges)
    actual = layer(h[:, permutation], edges[:, :, permutation][:, :, :, permutation])
    torch.testing.assert_close(actual, expected[:, permutation])
    expected.square().mean().backward()
    for parameter in (layer.query.weight, layer.source.weight, layer.edge.weight, layer.att):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


def test_gatv2_learning_and_checkpoint(tmp_path):
    seed_everything(0)
    env = GraphEnv("medium")
    try:
        state = env.reset(0)
        agent = DQNAgent(env.belief, Config(backbone="gatv2", batch_size=2, warmup=2))
        for _ in range(2):
            action = agent.act(state, epsilon=1)
            next_state, reward, terminated, _ = env.step(action)
            agent.replay.append((state, action, reward, next_state, terminated))
            state = next_state
        assert np.isfinite(agent.learn())
        path = tmp_path / "gatv2.pt"
        agent.save(path, 2, {})
        policy, checkpoint = load_policy(path)
        assert checkpoint["model_args"]["backbone"] == "gatv2"
        assert policy(state) == agent.act(state)
    finally:
        env.close()


def test_legacy_mean_checkpoint_args_remain_compatible(tmp_path):
    seed_everything(0)
    env = GraphEnv("tiny")
    try:
        state = env.reset(0)
        agent = DQNAgent(env.belief, Config())
        legacy_args = {k: v for k, v in agent.model_args.items()
                       if k not in ("backbone", "attention_heads")}
        legacy = GraphQNetwork(**legacy_args)
        legacy.load_state_dict(agent.online.state_dict())
        torch.testing.assert_close(legacy(*as_batch([state])), agent.online(*as_batch([state])))
        path = tmp_path / "legacy.pt"
        torch.save({"format_version": 1, "model_args": legacy_args,
                    "model": legacy.state_dict()}, path)
        policy, _ = load_policy(path)
        assert policy(state) == agent.act(state)
    finally:
        env.close()


@pytest.mark.parametrize("kwargs", [{"backbone": "invalid"}, {"attention_heads": 0},
                                     {"backbone": "gatv2", "hidden": 63}])
def test_gatv2_config_validation(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
