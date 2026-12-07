"""phase2_grad.align: noise-corrected cross-site gradient alignment."""
import torch

from phase2_grad import align


def test_alignment_is_one_for_a_shared_expected_gradient_and_lower_otherwise():
    torch.manual_seed(0)
    d, noise = 20000, 3.0
    mu, other = torch.randn(d), torch.randn(d)
    half = lambda m: (m + noise * torch.randn(d), m + noise * torch.randn(d))  # noqa: E731  half-means: mean + noise
    same = align({'a': half(mu), 'b': half(mu)})[0]
    assert same['cross'] < 0.2 and abs(same['alignment'] - 1) < 0.1  # noisy cosines, corrected back to ~1
    mixed = align({'a': half(mu), 'b': half((mu + other) / 2 ** 0.5)})[0]  # half the direction site-specific
    assert abs(mixed['alignment'] - 2 ** -0.5) < 0.1 and mixed['site_a'] == 'a' and mixed['site_b'] == 'b'
    assert len(align({'a': half(mu), 'b': half(mu), 'c': half(mu)})) == 3  # every site pair
