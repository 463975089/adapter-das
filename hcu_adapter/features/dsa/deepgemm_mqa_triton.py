# SPDX-License-Identifier: Apache-2.0
"""Expand DTK's row-relative MQA output without reading undefined padding."""
import triton
import triton.language as tl


@triton.jit
def _restore(scores, starts, ends, out, width, stride, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lo = tl.maximum(0, tl.load(starts + row))
    hi = tl.minimum(width, tl.load(ends + row))
    valid = (col >= lo) & (col < hi)
    value = tl.load(scores + row * stride + (col - lo), mask=valid, other=-float("inf"))
    tl.store(out + row * width + col, value, mask=col < width)


def restore_columns(scores, starts, ends, out):
    m, n = out.shape
    _restore[(m, triton.cdiv(n, 512))](
        scores, starts, ends, out, n, scores.stride(0), BLOCK=512,
    )
