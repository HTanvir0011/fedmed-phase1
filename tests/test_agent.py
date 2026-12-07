"""The server-side aggregation agent: agreeing sites earn the full 1/pi_c weight, disagreeing sites none."""
import torch

from train import AggregationAgent, annotation_weights


def _round(agent, old, push):
    """One round in which site k moves every tensor by push[k] (a direction vector per site)."""
    states = [{n: v + push[k][:v.numel()].reshape(v.shape) for n, v in old.items()} for k in range(len(push))]
    return agent.observe(old, states)


def test_agent_gates():
    label_sets = {'a': {1, 2}, 'b': {1}, 'c': {1, 3}}
    samples = {'a': 50, 'b': 30, 'c': 20}
    full = annotation_weights(label_sets, samples, 3)
    old = {'class_tokens': torch.zeros(4, 8), 'lora.A': torch.zeros(16)}
    agent = AggregationAgent(full, label_sets, sorted(samples), beta=0.5)
    assert torch.allclose(agent.weights()[1:], torch.ones(3))  # starts without reweighting
    same = torch.ones(32)
    for _ in range(20):
        _round(agent, old, [same, same, same])
    assert torch.allclose(agent.weights(), full, atol=1e-4)  # full agreement: the full 1/pi_c weights
    agent2 = AggregationAgent(full, label_sets, sorted(samples), beta=0.5)
    for _ in range(20):
        _round(agent2, old, [same, -same, same])  # site b disagrees with a and c everywhere
    assert agent2.shared < 0
    w = agent2.weights()
    assert torch.allclose(w[2], torch.tensor(1.0)) and torch.allclose(w[3], torch.tensor(1.0))  # one-site classes: shared agreement < 0
    assert torch.allclose(w[1], torch.tensor(1.0))  # class 1 annotated by a, b, c: mean pairwise cosine -1/3 -> gate 0
    restored = AggregationAgent(full, label_sets, sorted(samples), beta=0.5, state=agent.state())
    assert torch.allclose(restored.weights(), agent.weights())
