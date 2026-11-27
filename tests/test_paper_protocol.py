import copy
import json

import numpy as np
import pytest
import torch

from nasim_gnn.agent import Config, DQNAgent, load_policy, seed_everything
from nasim_gnn.env import GraphEnv
from nasim_gnn.experiment import train
from nasim_gnn.model import q_batch
from nasim_gnn.ppo import PPOAgent
from nasim_gnn.scenario import encode, load_scenario
from nasim_gnn.suite import (NetworkSuite, certify_witness, create_suite, evaluate_suite,
                            generate_network, structural_fingerprint)
from nasim_gnn.temporal import temporal_batch, temporal_forward


@pytest.fixture
def suite(tmp_path):
    return NetworkSuite(create_suite(tmp_path / "suite", 2, 2, 1, 1))


def test_splits_hashes_witnesses_and_reserved_tests(suite, tmp_path):
    entries = [entry for split in suite.data["splits"].values() for entry in split]
    assert len({e["structural_fingerprint"] for e in entries}) == len(entries)
    for entry in entries:
        scenario, _ = load_scenario(suite.path.parent / entry["file"], "paper-suite")
        assert certify_witness(scenario) == entry["witness"]
    with pytest.raises(ValueError, match="reserved"):
        evaluate_suite("masked-random", suite.path, "test_iid")
    data = copy.deepcopy(suite.data)
    data["splits"]["validation"][0] = data["splits"]["train"][0]
    overlap = tmp_path / "overlap.json"
    overlap.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="overlap"):
        NetworkSuite(overlap)
    path = suite.path.parent / entries[0]["file"]
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="SHA256"):
        suite.environment(entries[0])


@pytest.mark.parametrize("family", ["tree", "dense", "chain", "bottleneck"])
def test_generation_is_reproducible_and_has_a_witness(family):
    a, metadata = generate_network(44, 17, family)
    b, _ = generate_network(44, 17, family)
    assert encode(a.scenario_dict) == encode(b.scenario_dict)
    assert metadata["hosts"] == 17 and certify_witness(a)


@pytest.mark.parametrize("backbone,algorithm,layers", [
    ("mean", "dqn", 0), ("mean", "dqn", 2), ("gatv2", "dqn", 2), ("nbfnet", "dqn", 2),
    ("mean", "ppo", 0), ("gatv2", "ppo", 2), ("gru", "ppo", 2),
    ("tgn-no-memory", "ppo", 2), ("tgn", "ppo", 2),
])
def test_padding_dynamic_actions_and_checkpoint_round_trip(suite, tmp_path, backbone, algorithm, layers):
    seed_everything(12)
    environments = [suite.environment(suite.data["splits"][split][0])
                    for split in ("train", "dev_size")]
    states = [env.reset(0) for env in environments]
    config = Config(backbone=backbone, algorithm=algorithm, layers=layers, hidden=8,
                    feature_mode="portable", batch_size=4, sequence_length=2)
    agent = (DQNAgent if algorithm == "dqn" else PPOAgent)(environments[0].belief, config)
    if algorithm == "dqn":
        together = agent.online(*q_batch(states))
        for i, state in enumerate(states):
            alone = agent.online(*q_batch([state]))[0]
            torch.testing.assert_close(together[i, :len(state.mask)], alone, atol=2e-6, rtol=1e-5)
    else:
        inputs = temporal_batch(states)
        memory = agent.online.initial_memory(2, inputs[0].shape[1])
        together = temporal_forward(agent.online, inputs, memory)[0]
        for i, state in enumerate(states):
            alone = temporal_forward(agent.online, temporal_batch([state]),
                                     agent.online.initial_memory(1, len(state.x)))[0][0]
            torch.testing.assert_close(together[i, :len(state.mask)], alone, atol=2e-6, rtol=1e-5)
        assert torch.isneginf(together[~inputs[2]]).all()
    path = tmp_path / "policy.pt"
    agent.save(path, 0, {})
    policy, _ = load_policy(path)
    for state in states:
        action = policy(state)
        assert state.mask[action]
    for env in environments:
        env.close()


@pytest.mark.parametrize("backbone", ["mean", "gatv2", "gru", "tgn-no-memory", "tgn"])
def test_ppo_learning_across_sizes_and_episode_resets(suite, backbone, tmp_path):
    config = Config(scenario="paper-suite", suite_file=str(suite.path), feature_mode="portable",
                    backbone=backbone, algorithm="ppo", hidden=8, steps=17,
                    max_steps=3, rollout_steps=7, eval_every=10, eval_episodes=1,
                    batch_size=4, sequence_length=2, ppo_epochs=1)
    output = tmp_path / "run"
    result = train(config, output)
    assert result["completed_steps"] == 17
    assert result["optimizer_updates"] > 0
    policy, checkpoint = load_policy(output / "best.pt")
    assert checkpoint["scenario_sha256"] == suite.sha256
    np.random.seed(99)
    before = np.random.get_state()
    first = evaluate_suite(policy, suite.path, "dev_size", 1, max_steps=4)
    actual = np.random.random(4)
    np.random.set_state(before)
    np.testing.assert_array_equal(actual, np.random.random(4))
    assert first == evaluate_suite(policy, suite.path, "dev_size", 1, max_steps=4)


def test_recurrence_and_edge_removal_are_real_ablation_controls(suite):
    env = suite.environment(suite.data["splits"]["train"][0])
    state = env.reset(0)
    inputs = temporal_batch([state])
    for backbone in ("mean", "gru", "tgn-no-memory"):
        agent = PPOAgent(env.belief, Config(backbone=backbone, algorithm="ppo", hidden=8, layers=0))
        memory = agent.online.initial_memory(1, len(state.x))
        original = temporal_forward(agent.online, inputs, memory)
        changed_memory = temporal_forward(agent.online, inputs, torch.randn_like(memory))
        if backbone != "gru":
            torch.testing.assert_close(original[0], changed_memory[0])
            assert not original[2].any()
        else:
            assert not torch.allclose(original[2], changed_memory[2])
        if backbone in ("mean", "gru"):
            altered = list(inputs)
            altered[1] = torch.ones_like(inputs[1])
            torch.testing.assert_close(original[0], temporal_forward(agent.online, altered, memory)[0])
    env.close()


def test_alternating_nasim_schemas_preserves_live_episode(suite):
    small = suite.environment(suite.data["splits"]["train"][0])
    control = suite.environment(suite.data["splits"]["train"][0])
    large = suite.environment(suite.data["splits"]["dev_size"][0])
    small.reset(1)
    control.reset(1)
    actions = [i for i, a in enumerate(small.belief.actions) if a.name == "service_scan"][:4]
    for i, action in enumerate(actions):
        large.reset(22)
        large.step(int(np.flatnonzero(large.belief.action_mask())[0]))
        np.random.seed(i)
        expected = control.step(action)
        np.random.seed(i)
        actual = small.step(action)
        np.testing.assert_array_equal(expected[0].x, actual[0].x)
        np.testing.assert_array_equal(expected[0].mask, actual[0].mask)
        assert expected[1:] == actual[1:]
    for env in (small, control, large):
        env.close()


def test_dqn_replay_can_mix_network_sizes(suite):
    seed_everything(0)
    small = suite.environment(suite.data["splits"]["train"][0])
    large = suite.environment(suite.data["splits"]["dev_size"][0])
    agent = DQNAgent(small.belief, Config(feature_mode="portable", batch_size=2, warmup=2, hidden=8))
    for env in (small, large):
        state = env.reset(0)
        action = agent.act(state, 1)
        next_state, reward, terminated, _ = env.step(action)
        agent.replay.append((state, action, reward, next_state, terminated))
    assert np.isfinite(agent.learn()) and agent.updates == 1
    small.close()
    large.close()


def test_true_address_relabeling_preserves_portable_policy(suite, tmp_path):
    entry = suite.data["splits"]["train"][0]
    original, _ = load_scenario(suite.path.parent / entry["file"], "paper-suite")
    data = copy.deepcopy(original.scenario_dict)
    count = len(data["subnets"])
    permutation = [0, *range(count - 1, 0, -1)]
    mapping = {address: (permutation[address[0]], data["subnets"][address[0]] - address[1] - 1)
               for address in data["host"]}
    data["subnets"] = [data["subnets"][i] for i in permutation]
    data["topology"] = np.asarray(data["topology"])[permutation][:, permutation].tolist()
    data["firewall"] = {(permutation[a], permutation[b]): value for (a, b), value in data["firewall"].items()}
    data["sensitive_hosts"] = {mapping[a]: value for a, value in data["sensitive_hosts"].items()}
    for address, host in data["host"].items():
        host.address = mapping[address]
    data["host"] = dict(sorted((mapping[a], host) for a, host in data["host"].items()))
    from nasim.scenarios import Scenario
    relabeled = Scenario(data, name="paper-suite", generated=True)
    assert structural_fingerprint(original) == structural_fingerprint(relabeled)
    path = tmp_path / "relabeled.json"
    path.write_text(json.dumps({"format_version": 1, "benchmark": "paper-suite",
                                "generated": True, "scenario_dict": encode(data)}))
    first = suite.environment(entry)
    second = GraphEnv("paper-suite", scenario_file=str(path), feature_mode="portable")
    a, b = first.reset(7), second.reset(7)
    agent = DQNAgent(first.belief, Config(backbone="gatv2", feature_mode="portable", hidden=8))
    action_map = {(action.target, action.name): i for i, action in enumerate(second.belief.actions)}
    indices = [action_map[mapping[action.target], action.name] for action in first.belief.actions]
    qa, qb = agent.online(*q_batch([a]))[0], agent.online(*q_batch([b]))[0]
    torch.testing.assert_close(qa, qb[indices], atol=2e-6, rtol=1e-5)
    first.close()
    second.close()


def test_static_ppo_and_dqn_use_identical_graph_encoders(suite):
    env = suite.environment(suite.data["splits"]["train"][0])
    for backbone, layers in (("mean", 0), ("mean", 2), ("gatv2", 2)):
        q = DQNAgent(env.belief, Config(backbone=backbone, layers=layers, hidden=8)).online
        p = PPOAgent(env.belief, Config(backbone=backbone, layers=layers, hidden=8, algorithm="ppo")).online
        assert {k: v.shape for k, v in q.encoder.state_dict().items()} == {
            k: v.shape for k, v in p.encoder.state_dict().items()}
        assert {k: v.shape for k, v in q.messages.state_dict().items()} == {
            k: v.shape for k, v in p.messages.state_dict().items()}
        p.encoder.load_state_dict(q.encoder.state_dict())
        p.messages.load_state_dict(q.messages.state_dict())
        inputs = q_batch([env.reset(0)])
        x, edges = inputs[:2]
        a, b = q.encoder(x), p.encoder(x)
        for q_layer, p_layer in zip(q.messages, p.messages):
            a, b = q_layer(a, edges), p_layer(b, edges)
        torch.testing.assert_close(a, b)
    env.close()


def test_ppo_sequence_log_probabilities_match_mixed_size_collection(suite):
    seed_everything(6)
    environments = [suite.environment(suite.data["splits"][split][0], max_steps=2)
                    for split in ("train", "dev_size")]
    agent = PPOAgent(environments[0].belief, Config(backbone="tgn", algorithm="ppo", hidden=8))
    observations, old_logs, actions = [], [], []
    for env in environments:
        state = env.reset(0)
        agent.reset()
        for _ in range(2):
            action, log_prob, _, _ = agent.act(state)
            observations.append(state)
            old_logs.append(log_prob)
            actions.append(action)
            state, _, _, _ = env.step(action)
    inputs = temporal_batch(observations)
    memory = agent.online.initial_memory(1, inputs[0].shape[1])
    from torch.distributions import Categorical
    for i in range(4):
        if i == 2:
            memory = torch.zeros_like(memory)
        logits, _, memory = temporal_forward(agent.online, tuple(item[i:i + 1] for item in inputs), memory)
        actual = Categorical(logits=logits).log_prob(torch.tensor([actions[i]])).item()
        assert actual == pytest.approx(old_logs[i], abs=2e-6)
    for env in environments:
        env.close()
