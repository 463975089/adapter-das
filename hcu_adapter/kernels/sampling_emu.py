# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Sampling kernels for the pinned tilelang_ops fused_sample / random_sampling contracts.

Anchors: deepinfer tilelang_ops/fused_sample.py::fused_sample_ref and
random_sampling.py::{random_sampling_ref, rejection_sampling_ref} @53934847.
Device-only: no host reads.
"""

from dataclasses import dataclass
import torch

DRAFT_PROB_PENALTY = 5e-5
DRAFT_POS_HASH_MUL = 10000019
_GOLDEN = -7046029254386353131  # i64(0x9E3779B97F4A7C15)
_MUL1 = -4658895280553007687     # i64(0xBF58476D1CE4E5B9)
_MUL2 = -7723592293110705685     # i64(0x94D049BB133111EB)


@dataclass(frozen=True)
class SamplingDebugConfig:
    """Test configuration matching tilelang_ops/cuda/random_sampling.py."""

    vocab_size: int = 512
    threads: int = 64
    bd: int = 128
    scale_bits: int = 14

    def __post_init__(self) -> None:
        if self.vocab_size <= 0 or not (32 <= self.threads <= 1024) or (self.threads & (self.threads - 1)):
            raise ValueError("Invalid SamplingDebugConfig threads or vocab_size")
        if self.bd <= 0 or (self.bd & (self.bd - 1)) or not (1 <= self.scale_bits <= 31):
            raise ValueError("Invalid SamplingDebugConfig bd or scale_bits")

    @property
    def scale(self) -> int:
        return 1 << self.scale_bits


@dataclass(frozen=True)
class SamplingConfig:
    """Layout configuration matching tilelang_ops/cuda/random_sampling.py::Config."""

    vocab_size: int
    threads: int
    bd: int
    scale_bits: int = 31

    @property
    def acc_slots(self) -> int:
        return self.bd

    @property
    def n_chunks(self) -> int:
        return (self.vocab_size + self.bd - 1) // self.bd

    @property
    def n_slots(self) -> int:
        return self.n_chunks

    @property
    def scale(self) -> float:
        return float(1 << self.scale_bits)


def sampling_debug_config() -> SamplingDebugConfig:
    return SamplingDebugConfig()


def sampling_config(vocab_size: int, debug_config: SamplingDebugConfig | None = None) -> SamplingConfig:
    if debug_config is not None:
        if vocab_size != debug_config.vocab_size:
            raise ValueError("SamplingDebugConfig vocab_size mismatch")
        return SamplingConfig(vocab_size, debug_config.threads, debug_config.bd, scale_bits=debug_config.scale_bits)
    if vocab_size >= 8192:
        return SamplingConfig(vocab_size, 256, 2048)
    bd = 1 << (vocab_size - 1).bit_length()
    return SamplingConfig(vocab_size, max(32, min(128, bd)), bd)


def _urshift(x, n):
    return torch.bitwise_right_shift(x, n) & ((1 << (64 - n)) - 1)


def hash_to_uniform(seed):
    """SplitMix64(seed) -> uniform float64 in [0, 1); int64 arithmetic wraps like uint64."""
    z = seed.to(torch.int64) + _GOLDEN
    z = (z ^ _urshift(z, 30)) * _MUL1
    z = (z ^ _urshift(z, 27)) * _MUL2
    z = z ^ _urshift(z, 31)
    return _urshift(z, 11).to(torch.float64) * (1.0 / (1 << 53))


def float_to_fixed(probs, scale_bits=31):
    return torch.floor(probs * (1 << scale_bits)).to(torch.int64).clamp_max((1 << 31) - 1)


_SAMPLE_CHUNK_ELEMENTS = 1 << 26  # bound the FP64 CDF per row chunk (also keeps HIP grids in range)


def random_sampling(probs, seq_seeds, sample_positions=None, is_nextn_predict=False, *, mode="seed", debug_config=None):
    rows, vocab = probs.shape
    out = torch.empty(rows, dtype=torch.int32, device=probs.device)
    if not rows:
        return out
    if mode == "rng":
        scale_bits = 31 if debug_config is None else debug_config.scale_bits
        target = seq_seeds.to(torch.int64).unsqueeze(-1)
        step = max(1, _SAMPLE_CHUNK_ELEMENTS // max(1, vocab))
        for r0 in range(0, rows, step):
            r1 = min(rows, r0 + step)
            cdf = float_to_fixed(probs[r0:r1], scale_bits).cumsum(dim=-1)
            out[r0:r1] = (cdf > target[r0:r1]).to(torch.uint8).argmax(dim=-1).to(torch.int32)
        return out
    if mode != "seed":
        raise ValueError(f"Unsupported random_sampling mode: {mode!r}")
    sample_case = 1 if is_nextn_predict else 0
    seq = (sample_positions.to(torch.int64) * 3 + sample_case) * _GOLDEN
    combined = seq_seeds.to(torch.int64) + (seq ^ (seq * (1 << 13)))
    u = hash_to_uniform(combined).unsqueeze(-1)
    step = max(1, _SAMPLE_CHUNK_ELEMENTS // max(1, vocab))
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        cdf = probs[r0:r1].double().cumsum(dim=-1)
        out[r0:r1] = (cdf > u[r0:r1] * cdf[:, -1:]).to(torch.uint8).argmax(dim=-1).to(torch.int32)
    return out


def rejection_sampling(probs, draft_probs, draft_token_ids, seq_seeds, sample_positions=None,
                       draft_outside_mass=None, *, mode="seed", debug_config=None):
    n, vocab_size = probs.shape
    if not n:
        return torch.empty(0, dtype=torch.int32, device=probs.device)
    cfg = sampling_config(vocab_size, debug_config)
    groups = cfg.acc_slots
    p = float_to_fixed(probs, cfg.scale_bits)
    q = float_to_fixed(draft_probs, cfg.scale_bits)
    slots = 1 << (((vocab_size + groups - 1) // groups) - 1).bit_length()
    size = groups * slots
    outside = (torch.zeros(n, dtype=torch.int64, device=p.device)
               if draft_outside_mass is None else draft_outside_mass.to(torch.int64))
    zp, zq = p.sum(dim=-1), q.sum(dim=-1) + outside
    x = draft_token_ids.long()
    safe_x = x.clamp_min(0)
    p_star = zq * torch.where(x < 0, 0, p.gather(1, safe_x[:, None]).squeeze(1))
    q_star = zp * torch.where(x < 0, outside, q.gather(1, safe_x[:, None]).squeeze(1))
    if mode == "seed":
        verify_seq = sample_positions.to(torch.int64) * 3 + 2
        u = hash_to_uniform(seq_seeds.to(torch.int64) ^ (verify_seq * _GOLDEN))
        s = torch.floor(u * q_star.clamp_min(1).to(torch.float64)).to(torch.int64)
        s = torch.where(q_star > 0, s.clamp(min=0) % q_star.clamp_min(1), 0)
    elif mode == "rng":
        s = seq_seeds.to(torch.int64)
    else:
        raise ValueError(f"Unsupported rejection_sampling mode: {mode!r}")
    accepted = (x >= 0) & (s < p_star)

    p_ordered = torch.nn.functional.pad(p, (0, size - vocab_size)).reshape(n, slots, groups).transpose(1, 2).reshape(n, size)
    q_ordered = torch.nn.functional.pad(q, (0, size - vocab_size)).reshape(n, slots, groups).transpose(1, 2).reshape(n, size)
    heights = zq[:, None] * p_ordered.cumsum(dim=-1) - zp[:, None] * q_ordered.cumsum(dim=-1)
    has_outside = draft_outside_mass is not None
    heights = torch.nn.functional.pad(heights, (1, int(has_outside)))
    tree_size = size * (2 if has_outside else 1)
    leaf = torch.where(x < 0, size, (x % groups) * slots + x // groups)
    h = heights.gather(1, (leaf + 1).clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1) + (s - p_star)
    lo, hi = leaf.clone(), leaf + 1
    found = accepted.clone()
    levels = tree_size.bit_length() - 1
    for level in range(levels):
        width = 1 << level
        left = leaf // (2 * width) * (2 * width)
        is_left = (leaf & width) == 0
        outer = torch.where(is_left, left + 2 * width, left)
        endpoint = heights.gather(1, outer.clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1)
        match = ~found & torch.where(is_left, endpoint > h, endpoint <= h)
        lo = torch.where(match, torch.where(is_left, left + width, left), lo)
        hi = torch.where(match, torch.where(is_left, left + 2 * width, left + width), hi)
        found = found | match
    for _ in range(levels):
        active = ~accepted & (hi - lo > 1)
        mid = (lo + hi) // 2
        above = heights.gather(1, mid.clamp_max(heights.shape[1] - 1)[:, None]).squeeze(1) > h
        hi = torch.where(active & above, mid, hi)
        lo = torch.where(active & ~above, mid, lo)
    selected = (lo // slots) + (lo % slots) * groups
    return torch.where(accepted, x, selected).clamp(0, vocab_size - 1).int()


def _apply_top_p_top_k(logits, top_p, top_k):
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True, stable=True)
    sorted_remove = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p.unsqueeze(1)
    remove = torch.zeros_like(sorted_remove).scatter_(1, sorted_idx, sorted_remove)
    logits = logits.masked_fill(remove, float("-inf"))
    vocab = logits.shape[1]
    order = torch.argsort(logits, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order).scatter_(1, order, torch.arange(vocab, device=logits.device).expand_as(order))
    remove = (top_k >= 0).unsqueeze(1) & (ranks >= top_k.clamp(max=vocab).unsqueeze(1))
    return logits.masked_fill(remove, float("-inf"))


def fused_sample(logits, temperatures, top_ps, top_ks, sample_positions, sample_position_offsets,
                 sample_position_delta, seq_seeds, is_verify, logprobs, candidate_token_ids, token_index,
                 last_nextn_token_logprobs, mtp_info_read_rows, last_next_n_token_ids,
                 accept_result_verify, draft_selected_logprobs, seed_offset, lse_workspace,
                 draft_outside_mass, *, do_sample, do_reject_sampling):
    del lse_workspace
    work = logits.float() * (1.0 / temperatures).unsqueeze(1)  # logits are read-only
    work = _apply_top_p_top_k(work, top_ps, top_ks)
    lp = torch.log_softmax(work, dim=-1)
    logprobs.copy_(lp)
    if not do_sample:
        return
    probs = lp.exp()
    eff_positions = sample_positions.to(torch.int64) + int(sample_position_delta) * DRAFT_POS_HASH_MUL
    if sample_position_offsets is not None:
        eff_positions = eff_positions + sample_position_offsets.to(torch.int64)
    seed_block = seq_seeds.to(torch.int64) + seed_offset
    sample = random_sampling(probs, seed_block, eff_positions)
    if do_reject_sampling:
        rows = mtp_info_read_rows.long()
        draft_lp = last_nextn_token_logprobs.index_select(0, rows)
        draft_ids = last_next_n_token_ids.index_select(0, rows)
        sentinel = draft_ids < 0
        safe_ids = draft_ids.clamp(min=0).long()
        draft_token_lp = draft_lp.gather(1, safe_ids[:, None]).squeeze(1)
        draft_selected_logprobs.copy_(draft_token_lp.masked_fill(sentinel, float("-inf")))
        # Guard ~is_verify rows with valid placeholders so device-only rejection stays in bounds without host sync.
        fallback_tid = probs.argmax(dim=-1).to(torch.int32)
        safe_tid = torch.where(is_verify, draft_ids, fallback_tid)
        safe_q = torch.where(is_verify.unsqueeze(-1), draft_lp.exp(), probs)
        safe_outside = None if draft_outside_mass is None else torch.where(
            is_verify, draft_outside_mass.to(torch.int64), 0)
        verified = rejection_sampling(
            probs, safe_q, safe_tid, seed_block, eff_positions, safe_outside, mode="seed")
        verdict = torch.where(is_verify, ~sentinel & (verified == draft_ids), True)
        sample = torch.where(is_verify, verified, sample)
        accept_result_verify.copy_(verdict)
    if token_index is not None:
        sample = token_index.gather(1, sample.clamp(0, token_index.shape[1] - 1).long()[:, None]).squeeze(1).to(torch.int32)
    candidate_token_ids.copy_(sample)
