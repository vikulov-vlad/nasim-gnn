from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nasim_gnn.agent import Config, DQNAgent, ReplayBuffer, bootstrap_target, load_policy, seed_everything
from nasim_gnn.env import BeliefGraph, GraphEnv
from nasim_gnn.experiment import evaluate, train
from nasim_gnn.model import GraphQNetwork, as_batch


@pytest.fixture
def env():
    instance = GraphEnv("tiny")
    yield instance
    instance.close()


def find_action(env, predicate, target=(1, 0)):
    return next(i for i, a in enumerate(env.belief.actions) if a.target == target and predicate(a))


def succeed(env, action):
    for _ in range(100):
        result = env.step(action)
        if result[0].x[0, -4]:
            return result[0]
    raise AssertionError("Action did not succeed")


def test_hidden_hosts_and_topology_are_not_exposed(env):
    state = env.reset(0)
    b = env.belief
    assert np.count_nonzero(b.memory[1:]) == 0
    assert np.count_nonzero(state.edges) == 0
    assert all(b.targets[a] == 0 for a in np.flatnonzero(state.mask))
    # Construct the adapter with *only* whitelisted public schema metadata.
    schema = env.env.scenario
    limited = SimpleNamespace(
        scenario=SimpleNamespace(address_space_bounds=schema.address_space_bounds,
                                 os=schema.os, services=schema.services,
                                 processes=schema.processes, host_num_map=schema.host_num_map),
        observation_space=env.env.observation_space, action_space=env.env.action_space,
        fully_obs=False,
    )
    isolated = BeliefGraph(limited)
    raw, _ = env.env.reset()
    np.testing.assert_array_equal(isolated.reset(raw).x, state.x)


def test_delta_observation_does_not_erase_scan_knowledge(env):
    env.reset(0)
    scan = find_action(env, lambda a: a.is_service_scan())
    state = succeed(env, scan)
    remembered = env.belief.memory[0, env.belief.service_slice].copy()
    assert remembered.sum() == 1
    assert not state.mask[scan]
    os_scan = find_action(env, lambda a: a.is_os_scan())
    succeed(env, os_scan)
    np.testing.assert_array_equal(env.belief.memory[0, env.belief.service_slice], remembered)
    assert env.belief.known[0, 0] == 1


def test_known_absence_and_negative_values_survive(env):
    env.reset(0)
    b = env.belief
    scan = find_action(env, lambda a: a.is_service_scan())
    raw = np.zeros(b.shape, dtype=np.float32)
    raw[-1, 0] = 1
    # A successful scan of zero services must be remembered as known absence.
    b.update(raw, scan)
    assert b.known[0, 0] == 1
    exploit = find_action(env, lambda a: a.is_exploit())
    assert not b.action_mask()[exploit]
    raw[0, b.base + 3] = -50
    b.update(raw, exploit)
    assert b.memory[0, b.base + 3] == -50
    b.update(np.zeros(b.shape, dtype=np.float32))
    assert b.memory[0, b.base + 3] == -50


def test_failed_stochastic_exploits_remain_retryable(env):
    env.reset(0)
    b = env.belief
    action = find_action(env, lambda a: a.is_exploit())
    raw = np.zeros(b.shape, dtype=np.float32)
    raw[-1, 3] = 1
    state = b.update(raw, action)
    assert state.mask[action]
    assert b.attempts[0, b.types[action]] == 1


def test_scan_edges_and_episode_memory_reset(env):
    env.reset(0)
    exploit = find_action(env, lambda a: a.is_exploit())
    succeed(env, exploit)
    scan = find_action(env, lambda a: a.is_subnet_scan())
    state = succeed(env, scan)
    assert state.edges[1, 0, 1] == 1
    assert state.edges[1, 0, 2] == 1
    assert state.edges[1, 1, 2] == 0
    assert not state.mask[scan]
    state = env.reset(1)
    assert not state.edges.any()
    assert not env.belief.attempts.any()
    assert not env.belief.known.any()


def test_graph_network_is_equivariant_to_host_row_permutation(env):
    seed_everything(0)
    env.reset(0)
    succeed(env, find_action(env, lambda a: a.is_exploit()))
    state = succeed(env, find_action(env, lambda a: a.is_subnet_scan()))
    agent = DQNAgent(env.belief, Config())
    x, edges, mask = as_batch([state])
    expected = agent.online(x, edges, mask)
    permutation = torch.tensor([2, 0, 1])
    inverse = permutation.argsort()
    permuted = GraphQNetwork(**agent.model_args)
    permuted.load_state_dict(agent.online.state_dict())
    permuted.targets.copy_(inverse[agent.online.targets])
    actual = permuted(x[:, permutation], edges[:, :, permutation][:, :, :, permutation], mask)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_edges_affect_predictions_and_receive_gradients(env):
    seed_everything(0)
    env.reset(0)
    succeed(env, find_action(env, lambda a: a.is_exploit()))
    state = succeed(env, find_action(env, lambda a: a.is_subnet_scan()))
    agent = DQNAgent(env.belief, Config())
    x, edges, mask = as_batch([state])
    q = agent.online(x, edges, mask)
    assert not torch.allclose(q, agent.online(x, torch.zeros_like(edges), mask))
    q.square().mean().backward()
    gradient = agent.online.messages[0].relations[1].weight.grad
    assert gradient is not None and gradient.abs().sum() > 0


def test_time_limits_bootstrap_and_goals_do_not():
    result = bootstrap_target(torch.tensor([1.0, 1.0]), torch.tensor([True, False]),
                              torch.tensor([5.0, 5.0]), 0.9)
    torch.testing.assert_close(result, torch.tensor([1.0, 5.5]))


def test_wrapper_reports_truncation_separately():
    env = GraphEnv("tiny", max_steps=1)
    try:
        env.reset(0)
        _, _, terminated, truncated = env.step(0)
        assert truncated and not terminated
    finally:
        env.close()


def test_evaluation_reproducibility_and_rng_isolation():
    np.random.seed(77)
    before = np.random.get_state()
    first = evaluate("masked-random", "tiny", episodes=3, max_steps=50, seed_start=123)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    second = evaluate("masked-random", "tiny", episodes=3, max_steps=50, seed_start=123)
    assert first == second


def test_replay_overwrites_oldest():
    replay = ReplayBuffer(3)
    for item in range(5):
        replay.append(item)
    assert len(replay) == 3
    assert sorted(replay.items) == [2, 3, 4]


def test_learning_and_checkpoint_roundtrip(env, tmp_path):
    seed_everything(0)
    state = env.reset(0)
    config = Config(batch_size=2, warmup=2, target_every=1)
    agent = DQNAgent(env.belief, config)
    for _ in range(2):
        action = agent.act(state, epsilon=1)
        next_state, reward, terminated, _ = env.step(action)
        agent.replay.append((state, action, reward, next_state, terminated))
        state = next_state
    before = agent.online.encoder[0].weight.detach().clone()
    loss = agent.learn()
    assert np.isfinite(loss)
    assert not torch.equal(agent.online.encoder[0].weight, before)
    torch.testing.assert_close(agent.online.encoder[0].weight, agent.target.encoder[0].weight)
    path = tmp_path / "policy.pt"
    agent.save(path, 2, {"success_rate": 0.0})
    policy, checkpoint = load_policy(path)
    assert policy(state) == agent.act(state)
    assert checkpoint["step"] == 2


def test_training_writes_evaluable_artifacts_and_refuses_overwrite(tmp_path):
    config = Config(steps=40, max_steps=20, eval_episodes=2, eval_every=40,
                    warmup=8, batch_size=8)
    output = tmp_path / "run"
    summary = train(config, output)
    assert summary["completed_steps"] == 40
    policy, _ = load_policy(output / "best.pt")
    assert evaluate(policy, "tiny", episodes=2, max_steps=20)["episodes"] == 2
    with pytest.raises(ValueError, match="empty"):
        train(config, output)


def test_fully_observable_mode():
    env = GraphEnv("small", fully_obs=True)
    try:
        state = env.reset(0)
        assert state.x.shape[0] == 8
        assert env.belief.known[:, 0].all()
        assert not env.belief.scan_links.any()
    finally:
        env.close()


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"batch_size": 100, "replay_size": 10},
                                     {"gamma": 1.5}, {"epsilon_end": -0.1},
                                     {"warmup": 501, "replay_size": 500}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)
