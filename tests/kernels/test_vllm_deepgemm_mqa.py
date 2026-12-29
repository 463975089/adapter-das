# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check DeepGEMM prefill windows in absolute KV coordinates on gfx938."""

import pytest
import torch


pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip),
                                reason="requires HCU")


def _inputs(heads, column_scale, step):
    # Signed, exactly representable operands make both sign loss and a
    # misplaced per-key scale visible without relying on vendor rounding.
    gen = torch.Generator().manual_seed(1938 + step)
    q = torch.randint(-3, 4, (64, heads, 128), generator=gen).float() / 4
    # Exercise both an aligned row and a partial final tile.
    n = 528 if column_scale else 512
    k = torch.randint(-3, 4, (n, 128), generator=gen).float() / 4
    scale = torch.randint(1, 16, (n,), generator=gen).float() / 16
    weights = torch.randint(-8, 9, (64, heads), generator=gen).float() / 16
    starts = torch.tensor([0, 110 + step, 230 + step, 354 + step],
                          dtype=torch.int32).repeat_interleave(16)
    lengths = torch.tensor([0, 1, 3, 4, 7, 8, 9, 15, 16, 31, 32, 63, 64, 65, 94, 97],
                           dtype=torch.int32)
    lengths[:step + 1] = 0
    ends = starts + lengths.repeat(4)
    ends[-1] = k.shape[0]
    return (q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn),
            scale[:, None] if column_scale else scale, weights, starts, ends)


def _check(outputs, inputs):
    logits, indices = outputs
    q, k, scale, weights, starts, ends = inputs
    # Compute dense absolute scores independently on CPU, including the
    # nonzero starts and empty windows that expose a stale replay mask.
    scores = torch.einsum("mhd,nd->mhn", q.float(), k.float()).relu()
    expected = (scores * weights[:, :, None]).sum(1) * scale.reshape(1, -1)
    pos = torch.arange(k.shape[0])
    outside = (pos < starts[:, None]) | (pos >= ends[:, None])
    expected.masked_fill_(outside, -torch.inf)
    assert logits.is_cuda and logits.dtype == torch.float32
    actual = logits.cpu()
    assert torch.isneginf(actual[outside]).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)
    # Equal scores may yield different indices. Check the ordered reference
    # values at the selected absolute columns, including short and empty rows.
    torch.testing.assert_close(expected.gather(1, indices.cpu()), expected.topk(8).values,
                               rtol=0, atol=0)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("column_scale", [False, True], ids=["flat", "column"])
@torch.inference_mode()
def test_deepgemm_prefill_replay(monkeypatch, heads, column_scale):
    from hcu_adapter.bridges.vllm_prefill_mqa import OP, fp8_mqa_logits
    from hcu_adapter.infra import hcu_config

    monkeypatch.setitem(hcu_config.load()["ops"], OP, "deepgemm")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)

    def unexpected(q, kv, weights, starts, ends):
        pytest.fail("DeepGEMM prefill fell back to the reference scorer")

    initial = _inputs(heads, column_scale, 0)
    buffers = tuple(x.cuda() for x in initial)
    if column_scale:
        # DTK accepts space between weight rows. Poison the gap so an
        # accidental dense read is visible on the first call and replays.
        padded = torch.nn.functional.pad(buffers[3], (0, 7), value=float("nan"))
        buffers = (*buffers[:3], padded[:, :heads], *buffers[4:])
    if torch.cuda.get_device_properties(buffers[0].device).gcnArchName.split(":")[0] != "gfx938":
        # Other architectures must keep their original scorer even when a
        # configuration file requesting DeepGEMM is shared across the fleet.
        q, k, scale, weights, starts, ends = buffers
        marker = object()
        assert fp8_mqa_logits(q, (k, scale), weights, starts, ends,
                              fallback=lambda *args: marker) is marker
        return

    def run():
        q, k, scale, weights, starts, ends = buffers
        logits = fp8_mqa_logits(q, (k, scale), weights, starts, ends, fallback=unexpected)
        return logits, logits.topk(8).indices

    _check(run(), initial)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side):
        for _ in range(3):
            run()
        with torch.cuda.graph(graph, stream=side):
            captured = run()
    torch.cuda.current_stream().wait_stream(side)
    for step in (1, 2, 3):
        fresh = _inputs(heads, column_scale, step)
        for dst, src in zip(buffers, fresh):
            dst.copy_(src)
        graph.replay()
        _check(captured, fresh)
