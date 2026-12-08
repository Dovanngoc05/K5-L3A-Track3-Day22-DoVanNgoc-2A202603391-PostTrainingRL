"""Unit tests and worked hand-calculated examples for Bonus S4 objective variants."""

import math

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_is_loss,
)


def test_dr_grpo_advantages_worked_example():
    # Hand calculation 1: rewards = [1, 0, 0, 1], G = 4 -> mean = 0.5
    # Dr. GRPO removes division by std: A = [0.5, -0.5, -0.5, 0.5].
    adv_dr, frac_dr = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert adv_dr == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert frac_dr == 0.0

    # Hand calculation 2 (difficulty bias comparison):
    # Low-variance group [1.0, 0.9, 1.0, 1.0], mean = 0.975, sample std = 0.05.
    # Standard GRPO inflates the 0.9 sample to (-0.075 / 0.0501) = -1.497 (larger
    # magnitude than a completely wrong 0.0 sample in [1, 0, 0, 1] which is -0.866!).
    # Dr. GRPO keeps exact reward gap: [+0.025, -0.075, +0.025, +0.025].
    low_var = [1.0, 0.9, 1.0, 1.0]
    adv_grpo_low, _ = group_advantages(low_var, G=4, scale="group")
    adv_grpo_mid, _ = group_advantages([1.0, 0.0, 0.0, 1.0], G=4, scale="group")
    adv_dr_low, _ = dr_grpo_advantages(low_var, G=4)

    assert abs(adv_grpo_low[1]) > abs(adv_grpo_mid[1])  # GRPO difficulty bias
    assert adv_dr_low == pytest.approx([0.025, -0.075, 0.025, 0.025])
    assert abs(adv_dr_low[1]) < abs(adv_dr[1])  # Dr. GRPO preserves true reward scale


def test_dr_grpo_aggregate_loss_worked_example():
    # Hand calculation on the CP2 toy batch:
    # per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    # mask      = [[1],    [1,   1,   1,   0]]
    # Kept tokens: [-1.0] and [1.0, 1.0, 1.0] -> total sum = 2.0
    # - GRPO:    ((-1)/1 + (1+1+1)/3) / 2 = 0.0
    # - DAPO:    (-1 + 1 + 1 + 1) / 4     = 0.5
    # - Dr.GRPO (max_len=4): (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)

    # Empty batch and fully masked rows
    assert dr_grpo_aggregate_loss([], [], max_len=4) == 0.0
    assert dr_grpo_aggregate_loss([[3.0], []], [[0], []], max_len=4) == 0.0


def test_sequence_is_loss_worked_examples():
    # Hand calculation 1:
    # Completion 1: log_ratios = [ln(2), ln(0.5)], mask = [1, 1], adv = +1.0
    #   mean_log_ratio = (ln 2 + ln 0.5) / 2 = 0 -> seq_ratio = exp(0) = 1.0
    #   clipped to [0.8, 1.2] -> 1.0 -> loss_1 = -min(1.0, 1.0) = -1.0
    #   (Contrast with token-level GRPO where token 1 clips at 1.2 -> (-1.2 - 0.5)/2 = -0.85.)
    # Completion 2: log_ratios = [ln(1.44), ln(1.0), ln(99.0)], mask = [1, 1, 0], adv = +1.0
    #   masked token ln(99.0) ignored -> mean_log_ratio = ln(1.44)/2 = ln(1.2) -> seq_ratio = 1.2
    #   loss_2 = -1.2
    # Batch mean = (-1.0 + -1.2) / 2 = -1.1
    log_ratios = [
        [math.log(2.0), math.log(0.5)],
        [math.log(1.44), math.log(1.0), math.log(99.0)],
    ]
    mask = [[1, 1], [1, 1, 0]]
    advantages = [1.0, 1.0]
    assert sequence_is_loss(log_ratios, mask, advantages, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.1)

    # Hand calculation 2 (Clip-Higher on sequence ratio):
    # log_ratios = [ln(2.25), ln(1.0)] -> seq_ratio = sqrt(2.25) = 1.5, adv = +1.0
    # - symmetric [0.8, 1.2]: loss = -1.2
    # - Clip-Higher [0.8, 1.28]: loss = -1.28
    assert sequence_is_loss([[math.log(2.25), 0.0]], [[1, 1]], [1.0], eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert sequence_is_loss([[math.log(2.25), 0.0]], [[1, 1]], [1.0], eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)

    # Hand calculation 3 (negative advantage & lower clip):
    # log_ratios = [ln(0.5625), 0.0] -> seq_ratio = sqrt(0.5625) = 0.75, adv = -1.0
    # clipped = 0.8 -> -min(0.75 * -1, 0.8 * -1) = -(-0.8) = +0.8
    assert sequence_is_loss([[math.log(0.5625), 0.0]], [[1, 1]], [-1.0], eps_low=0.2) == pytest.approx(0.8)

    # Empty / fully masked completion contributes 0.0 to batch mean
    assert sequence_is_loss([[0.0], []], [[1], []], [1.0, 1.0]) == pytest.approx(-0.5)
    assert sequence_is_loss([], [], []) == 0.0


def test_objective_variants_validation():
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[True]], max_len=4)
    with pytest.raises(ValueError):
        sequence_is_loss([[0.0]], [[1]], [1.0, 2.0])
    with pytest.raises(ValueError):
        sequence_is_loss([[float("nan")]], [[1]], [1.0])
    with pytest.raises(ValueError):
        sequence_is_loss([[0.0]], [[1]], [True])
