"""fedmed_lora.partial3d: marginal loss inputs, ConDistFL's conditional KL and FedAvg's running average."""
import torch
import torch.nn.functional as F

from fedmed_lora.partial3d import Averager, condist_kl, lookup, marginal_logits


def test_marginal_logits_merge_unannotated_into_background():
    torch.manual_seed(0)
    logits, keep = torch.randn(2, 6, 3, 4, 5), torch.tensor([2, 4])
    m = marginal_logits(logits, keep)
    p, q = logits.softmax(1), m.softmax(1)
    assert m.shape == (2, 3, 3, 4, 5)
    assert torch.allclose(q[:, 0], p[:, [0, 1, 3, 5]].sum(1), atol=1e-6)  # background + classes 1, 3, 5
    assert torch.allclose(q[:, 1:], p[:, [2, 4]], atol=1e-6)
    target = torch.tensor([0, 1, 2, 3, 4, 5])
    assert lookup(keep, 6)[target].tolist() == [0, 0, 1, 0, 2, 0]
    full = torch.arange(1, 6)  # a site that annotates everything: the ordinary softmax
    assert torch.allclose(marginal_logits(logits, full).softmax(1), p, atol=1e-6)


def test_condist_kl_zero_for_equal_models_and_only_on_background():
    torch.manual_seed(0)
    s, cond = torch.randn(2, 5, 4, 4, 4, requires_grad=True), torch.tensor([0, 3, 4])
    bg = torch.zeros(2, 1, 4, 4, 4, dtype=torch.bool)
    bg[:, :, :2] = True
    assert condist_kl(s, s.detach(), bg, cond).abs() < 1e-6
    t = s.detach().clone()
    t[:, :, 2:] += 5 * torch.randn(2, 5, 2, 4, 4)  # differs only off the background voxels
    assert condist_kl(s, t, bg, cond).abs() < 1e-6
    t = torch.randn(2, 5, 4, 4, 4)
    kl = condist_kl(s, t, bg, cond)
    ref = F.kl_div(F.log_softmax(s[:, cond], 1), F.log_softmax(t[:, cond], 1), log_target=True, reduction='none').sum(1)
    assert torch.allclose(kl, ref[:, :2].mean(), atol=1e-5) and kl > 0
    kl.backward()
    assert s.grad[:, [1, 2]].abs().sum() == 0  # annotated classes get no distillation gradient
    assert torch.allclose(condist_kl(s, t[:, cond], bg, cond), kl)  # a teacher given over `cond` only
    g = torch.Generator().manual_seed(0)  # at most 20 of the 64 background voxels per sample: close to the full mean
    est = torch.stack([condist_kl(s, t, bg, cond, max_voxels=20, generator=g) for _ in range(400)]).mean()
    assert abs(float(est - kl)) < 0.05 * float(kl)


def test_averager_weighted_mean_keeps_counters():
    a = {'w': torch.tensor([1.0, 2.0]), 'h': torch.tensor([0.0], dtype=torch.float16), 'n': torch.tensor(7)}
    b = {'w': torch.tensor([3.0, 6.0]), 'h': torch.tensor([4.0], dtype=torch.float16), 'n': torch.tensor(9)}
    avg = Averager()
    avg.add(a, 1)
    avg.add(b, 3)
    r = avg.result()
    assert torch.equal(r['w'], torch.tensor([2.5, 5.0])) and r['h'].dtype == torch.float16 and float(r['h']) == 3.0
    assert int(r['n']) == 7
