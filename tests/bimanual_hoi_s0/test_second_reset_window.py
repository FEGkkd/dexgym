"""DEXGYM_RESET_FOCUS_2: two windows of practice starts, each with its own share of the resets."""
import pytest
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train import _with_second_window

STARTS = torch.arange(0, 2000, 2)


def test_each_window_gets_its_share():
    focus = STARTS[(STARTS >= 650) & (STARTS <= 1636)]
    table, probability = _with_second_window(STARTS, focus, .4, [90., 170., .15])
    assert probability == pytest.approx(.55)
    late = (table >= 650) & (table <= 1636)
    early = (table >= 90) & (table <= 170)
    assert bool((late | early).all())
    assert late.float().mean().item() * probability == pytest.approx(.4, abs=1e-4)
    assert early.float().mean().item() * probability == pytest.approx(.15, abs=1e-4)
    assert len(table[early].unique()) == 41 and len(table[late].unique()) == len(focus)
    counts = table[early].unique(return_counts=True)[1]
    assert counts.max() - counts.min() <= 1


def test_without_the_switch_nothing_changes():
    focus = STARTS[:10]
    assert _with_second_window(STARTS, focus, .4) == (focus, .4)


def test_shares_must_fit():
    with pytest.raises(ValueError):
        _with_second_window(STARTS, STARTS[:10], .9, [90., 170., .2])
    with pytest.raises(ValueError):
        _with_second_window(STARTS, STARTS[:10], .4, [1., 1., .1])
