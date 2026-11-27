"""Independent equations, temporal causality, sequence learning, and saved policies."""

import json

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from nasim_gnn.agent import Config, DQNAgent, load_policy, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import evaluate, train
from nasim_gnn.model import GraphQNetwork, as_batch
from nasim_gnn.nbfnet import BellmanFordLayer
from nasim_gnn.ppo import PPOAgent, clipped_objective, generalized_advantage
from nasim_gnn.temporal import TGNPolicy, temporal_batch


def test_bellman_ford_independent_edge_sum_and_boundary():
    torch.manual_seed(11)
    layer = BellmanFordLayer(4).double()
    query = torch.randn(1, 4, dtype=torch.double)
    boundary = torch.zeros(1, 4, 4, dtype=torch.double)
    boundary[:, 0] = query
    reached = torch.tensor([[[True], [False], [False], [False]]])
    edges = torch.zeros(1, 2, 4, 4, dtype=torch.double)
    edges[0, 0, 1, 0] = 1
    edges[0, 1, 2, 1] = 1
    h = boundary.clone()
    for depth in range(2):
        relations = layer.relation(query).reshape(1, 2, 4)
        incoming = boundary.clone()
        expected_reached = reached.clone()
        for receiver in range(4):
            for sender in range(4):
                for relation in range(2):
                    if edges[0, relation, receiver, sender]:
                        incoming[0, receiver] += h[0, sender] * relations[0, relation]
                        expected_reached[0, receiver] |= reached[0, sender]
        reference = torch.relu(layer.norm(layer.aggregate(torch.cat((h, incoming), -1))) + h)
        reference *= expected_reached
        h, reached = layer(h, edges, query, boundary, reached)
        torch.testing.assert_close(h, reference)
        assert not h[0, 3].any()  # A disconnected node has no source-conditioned path.
        assert bool(reached[0, 2]) == (depth == 1)  # Exactly two directed hops.
    h.square().mean().backward()
    assert layer.relation.weight.grad.abs().sum() > 0


def test_nbfnet_roots_equivariance_and_checkpoint(tmp_path):
    seed_everything(2)
    env = GraphEnv("small")
    try:
        state = env.reset(0)
        agent = DQNAgent(env.belief, Config(scenario="small", backbone="nbfnet", batch_size=2, warmup=2))
        x, edges, mask = as_batch([state])
        roots = agent.online.paths.source_mask(x)
        assert roots[0, 0] and roots.sum() == 1
        x = x.clone()
        index = env.belief.base + 2
        x[0, 2, index] = 1
        x[0, 2, index + 3] = 0.5
        roots = agent.online.paths.source_mask(x)
        assert roots[0, 2] and roots.sum() == 1
        edges[0, 1, 0, 2] = 1
        expected = agent.online(x, edges, mask)
        permutation = torch.arange(x.shape[1] - 1, -1, -1)
        permuted = GraphQNetwork(**agent.model_args)
        permuted.load_state_dict(agent.online.state_dict())
        permuted.targets.copy_(permutation.argsort()[agent.online.targets])
        actual = permuted(x[:, permutation], edges[:, :, permutation][:, :, :, permutation], mask)
        torch.testing.assert_close(actual, expected)
        for _ in range(2):
            action = agent.act(state, 1)
            next_state, reward, terminal, _ = env.step(action)
            agent.replay.append((state, action, reward, next_state, terminal))
            state = next_state
        assert np.isfinite(agent.learn())
        path = tmp_path / "nbfnet.pt"
        agent.save(path, 2, {})
        policy, _ = load_policy(path)
        assert policy(state) == agent.act(state)
    finally:
        env.close()


def test_temporal_events_are_observation_only_and_reset():
    env = GraphEnv("tiny")
    try:
        state = env.reset(0)
        assert state.time == 0 and state.previous_action == -1
        np.testing.assert_array_equal(state.event_nodes, [True, False, False])
        assert not state.elapsed.any()
        action = int(np.flatnonzero(state.mask)[0])
        next_state, _, _, _ = env.step(action)
        assert next_state.time == 1 and next_state.previous_action == action
        assert next_state.event_nodes[env.belief.targets[action]]
        assert (next_state.elapsed == 1).all()
        reset = env.reset(1)
        assert reset.time == 0 and not reset.elapsed.any()
    finally:
        env.close()


def test_tgn_event_mask_elapsed_time_equivariance_and_gradients():
    seed_everything(4)
    env = GraphEnv("tiny")
    try:
        state = env.reset(1)
        agent = PPOAgent(env.belief, Config(backbone="tgn", algorithm="ppo", hidden=8, time_dim=4))
        model = agent.online
        inputs = list(temporal_batch([state]))
        inputs[0] = torch.randn_like(inputs[0])
        inputs[1][:, 1, 0, 1] = 1
        inputs[3] = torch.tensor([[True, False, True]])
        inputs[4] = torch.tensor([[2., 3., 4.]])
        memory = torch.randn(1, 3, 8)
        logits, value, updated = model(*inputs, memory)
        torch.testing.assert_close(updated[:, 1], memory[:, 1])
        assert not torch.equal(updated[:, 0], memory[:, 0])
        assert torch.isneginf(logits[~inputs[2]]).all()
        assert (Categorical(logits=logits).probs[~inputs[2]] == 0).all()
        late = inputs.copy()
        late[4] = inputs[4] + 5
        assert not torch.allclose(model(*late, memory)[2], updated)
        permutation = torch.tensor([2, 0, 1])
        from nasim_gnn.temporal import TGNActorCritic

        other = TGNActorCritic(**agent.model_args)
        other.load_state_dict(model.state_dict())
        other.targets.copy_(permutation.argsort()[model.targets])
        px, pe, pm, pn, pt, pa = inputs
        actual = other(px[:, permutation], pe[:, :, permutation][:, :, :, permutation],
                       pm, pn[:, permutation], pt[:, permutation], pa, memory[:, permutation])
        torch.testing.assert_close(actual[0], logits)
        torch.testing.assert_close(actual[1], value)
        torch.testing.assert_close(actual[2], updated[:, permutation])
        loss = logits[inputs[2]].square().mean() + value.square().mean() + updated.square().mean()
        loss.backward()
        for p in (model.raw_message[0].weight, model.memory_updater.weight_ih,
                  model.time_encoder.frequency, model.messages[0].edge.weight):
            assert p.grad is not None and p.grad.abs().sum() > 0
    finally:
        env.close()


def test_gae_handles_goals_time_limits_and_reset_boundaries():
    advantages, returns = generalized_advantage(
        torch.tensor([1., 2., 3.]), torch.tensor([0.5, 1., 2.]), torch.tensor([1., 7., 100.]),
        torch.tensor([False, False, True]), torch.tensor([False, True, True]), 0.9, 0.8,
    )
    # Step 1 truncates: bootstrap 7, but do not carry step 2's new-episode advantage.
    torch.testing.assert_close(advantages, torch.tensor([1.4 + .72 * 7.3, 7.3, 1.]))
    torch.testing.assert_close(returns, advantages + torch.tensor([.5, 1., 2.]))


def test_ppo_clipping_for_positive_and_negative_advantages():
    ratios = torch.tensor([1.5, 0.5, 1.5, 0.5])
    loss = clipped_objective(ratios.log(), torch.zeros(4), torch.tensor([2., 2., -2., -2.]), .2)
    torch.testing.assert_close(loss, torch.tensor([-2.4, -1., 3., 1.6]))


def test_recurrent_rollout_log_probs_and_updates_include_memory(tmp_path):
    seed_everything(3)
    config = Config(backbone="tgn", algorithm="ppo", hidden=8, time_dim=4, max_steps=3,
                    batch_size=4, sequence_length=2, rollout_steps=7, ppo_epochs=2)
    env = GraphEnv("tiny", max_steps=3)
    try:
        agent = PPOAgent(env.belief, config)
        state = env.reset(0)
        for i in range(7):
            action, log_prob, value, memory = agent.act(state)
            with torch.no_grad():
                logits, repeated_value, _ = agent.online(*temporal_batch([state]), memory)
            assert Categorical(logits=logits).log_prob(torch.tensor([action])).item() == pytest.approx(log_prob)
            assert repeated_value.item() == pytest.approx(value)
            next_state, reward, terminal, truncated = env.step(action)
            before = agent.memory.clone()
            next_value = 0 if terminal else agent.peek_value(next_state)
            torch.testing.assert_close(before, agent.memory)
            agent.rollout.append(dict(state=state, action=action, log_prob=log_prob, value=value,
                                      memory=memory, reward=reward, next_value=next_value,
                                      terminated=terminal, done=terminal or truncated))
            state = next_state
            if terminal or truncated:
                state = env.reset(i + 1)
                agent.reset()
        before = agent.online.memory_updater.weight_ih.detach().clone()
        result = agent.learn()
        assert np.isfinite(result["loss"]) and result["optimizer_updates"] > 0
        assert not agent.rollout
        assert not torch.equal(before, agent.online.memory_updater.weight_ih)
        rebuilt = agent.online.initial_memory(1, state.x.shape[0])
        with torch.no_grad():
            for observed in agent.history:
                _, _, rebuilt = agent.online(*temporal_batch([observed]), rebuilt)
        torch.testing.assert_close(rebuilt, agent.memory)
        path = tmp_path / "tgn.pt"
        agent.save(path, 7, {})
        policy, _ = load_policy(path)
        live = TGNPolicy(agent.online)
        state = env.reset(99)
        for _ in range(3):
            assert policy(state) == live(state)
            state, _, _, _ = env.step(int(np.flatnonzero(state.mask)[0]))
        before = agent.memory.clone()
        first = evaluate(policy, "tiny", episodes=2, max_steps=5, seed_start=700)
        second = evaluate(policy, "tiny", episodes=2, max_steps=5, seed_start=700)
        assert first == second
        torch.testing.assert_close(agent.memory, before)
    finally:
        env.close()


@pytest.mark.parametrize("backbone,algorithm", [("nbfnet", "dqn"), ("tgn", "ppo")])
def test_new_training_evaluation_and_checkpoint_selection(tmp_path, backbone, algorithm):
    config = Config(backbone=backbone, algorithm=algorithm, steps=13, max_steps=3, hidden=8,
                    batch_size=4, warmup=4, eval_every=7, eval_episodes=2,
                    sequence_length=2, rollout_steps=4, ppo_epochs=1)
    path = tmp_path / backbone
    result = train(config, path)
    assert result["completed_steps"] == 13
    policy, checkpoint = load_policy(path / "best.pt")
    log = [json.loads(line) for line in (path / "validation.jsonl").read_text().splitlines()]
    assert [row["step"] for row in log] == [7, 13]
    chosen = max(log, key=lambda row: (row["success_rate"], row["mean_return"]))
    assert checkpoint["step"] == chosen["step"]
    assert evaluate(policy, "tiny", episodes=2, max_steps=3)["episodes"] == 2


@pytest.mark.parametrize("kwargs", [dict(backbone="tgn"), dict(backbone="nbfnet", algorithm="ppo"),
                                     dict(backbone="nbfnet", layers=0),
                                     dict(backbone="tgn", algorithm="ppo", batch_size=15),
                                     dict(backbone="tgn", algorithm="ppo", gae_lambda=1.1)])
def test_invalid_algorithm_settings(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
