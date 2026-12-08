"""Bonus S4: RLVR objective variants (Dr. GRPO & Sequence-Level Importance Sampling).

Implements two pure-Python objective variants for comparison against GRPO and DAPO:
1. Dr. GRPO (Liu et al., 2025): removes group-std division (eliminating difficulty bias)
   and normalizes summed masked token loss by a constant `B * max_len` (eliminating
   response-length bias).
2. Sequence-Level Importance Sampling / GSPO-style (Zheng et al., 2025): computes the
   length-normalized geometric-mean sequence ratio `exp(mean_t log_ratio_t)` over active
   tokens and applies PPO/Clip-Higher clipping at the sequence level.
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO unbiased advantages `r_i - mean(r_group)` without std division."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int = 128,
) -> float:
    """Aggregate masked token losses using Dr. GRPO constant normalization `1 / (B * max_len)`."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, (list, tuple)) or not isinstance(mask, (list, tuple)):
        raise ValueError("per_token và mask phải là list lồng nhau.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải có cùng số hàng.")

    total_loss = 0.0
    for row_loss, row_mask in zip(per_token, mask):
        if not isinstance(row_loss, (list, tuple)) or not isinstance(row_mask, (list, tuple)):
            raise ValueError("Mỗi hàng phải là list.")
        if len(row_loss) != len(row_mask):
            raise ValueError("Hàng per_token và mask phải cùng độ dài.")
        for val, m in zip(row_loss, row_mask):
            if not _is_finite_number(val):
                raise ValueError(f"Token loss không hợp lệ: {val!r}")
            if type(m) is not int or m not in (0, 1):
                raise ValueError(f"Mask phải là int 0 hoặc 1: {m!r}")
            if m == 1:
                total_loss += float(val)

    if not per_token:
        return 0.0
    return total_loss / (len(per_token) * max_len)


def sequence_is_loss(
    log_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Compute sequence-level importance-sampled clipped surrogate loss (GSPO-style).

    For each completion i with active tokens (mask == 1):
        s_i = exp( (1 / |y_i|) * sum_{t: mask=1} log_ratio_{i,t} )
        loss_i = -min(s_i * adv_i, clip(s_i, 1 - eps_low, 1 + eps_high) * adv_i)
    Empty or fully masked completions contribute 0.0. Returns the batch mean.
    """
    if (not isinstance(log_ratios, (list, tuple))
            or not isinstance(mask, (list, tuple))
            or not isinstance(advantages, (list, tuple))):
        raise ValueError("log_ratios, mask và advantages phải là list.")
    if not (len(log_ratios) == len(mask) == len(advantages)):
        raise ValueError("log_ratios, mask và advantages phải cùng số completion.")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    eh = eps_low if eps_high is None else eps_high
    if not _is_finite_number(eh) or eh < 0:
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    seq_losses: list[float] = []
    for row_lr, row_mask, adv in zip(log_ratios, mask, advantages):
        if not isinstance(row_lr, (list, tuple)) or not isinstance(row_mask, (list, tuple)):
            raise ValueError("Mỗi hàng của log_ratios và mask phải là list.")
        if len(row_lr) != len(row_mask):
            raise ValueError("Mỗi hàng log_ratios và mask phải cùng độ dài.")
        if not _is_finite_number(adv):
            raise ValueError(f"Advantage không hợp lệ: {adv!r}")
        kept: list[float] = []
        for lr, m in zip(row_lr, row_mask):
            if not _is_finite_number(lr):
                raise ValueError(f"log_ratio không hợp lệ: {lr!r}")
            if type(m) is not int or m not in (0, 1):
                raise ValueError(f"Mask phải là int 0 hoặc 1: {m!r}")
            if m == 1:
                kept.append(float(lr))
        if not kept:
            seq_losses.append(0.0)
        else:
            seq_ratio = math.exp(sum(kept) / len(kept))
            seq_losses.append(clipped_token_loss(seq_ratio, float(adv), eps_low, eh))

    if not seq_losses:
        return 0.0
    return sum(seq_losses) / len(seq_losses)
