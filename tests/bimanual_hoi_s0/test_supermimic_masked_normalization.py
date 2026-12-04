import torch

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm


def test_masked_normalizer_matches_filtered_updates_with_count_cap():
    eager = RunningNorm(3, max_count=5)
    masked = RunningNorm(3, max_count=5)
    first = torch.tensor([[1., 2., 3.], [4., 5., 6.], [float("nan"), 1., 3.], [7., 8., 9.]])
    next_batch = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    for x, valid in ((first, torch.tensor([True, False, True, True])),
                     (next_batch, torch.tensor([False, False, False, False, False])),
                     (next_batch, torch.tensor([False, True, True, True, True]))):
        eager.update(x[valid])
        masked.update_masked(x, valid)
        for key, values in eager.state_dict().items():
            torch.testing.assert_close(values, masked.state_dict()[key], rtol=1e-6, atol=1e-6)
    masked.update(next_batch)
    assert masked.count.item() == 5


def test_masked_normalizer_all_invalid_preserves_initial_state():
    masked = RunningNorm(3)
    masked.update_masked(torch.full((12, 3), float("nan")), torch.ones(12, dtype=torch.bool))
    torch.testing.assert_close(masked.mean, torch.zeros(3))
    torch.testing.assert_close(masked.var, torch.ones(3))
    assert masked.count.item() == 0
