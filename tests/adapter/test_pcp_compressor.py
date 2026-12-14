# SPDX-License-Identifier: Apache-2.0
"""Check the gfx938 PCP compressor against an independent FP32 projection."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hcu_adapter.kernels import pcp_fork

torch = pytest.importorskip("torch")


@pytest.mark.skipif(
    not torch.cuda.is_available() or
    getattr(torch.cuda.get_device_properties(0), "gcnArchName", "").split(":")[0] != "gfx938",
    reason="requires gfx938",
)
@torch.inference_mode()
def test_pcp_compressor_channels():
    pytest.importorskip("vllm.models.deepseek_v41.attention")
    cls = pcp_fork.build_classes()["attention"]
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.aux_stream_list = None
    torch.manual_seed(29)
    x = torch.randn(4096, 5120, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, 5120, device=x.device, dtype=x.dtype)
    layer.compressor = SimpleNamespace(fused_wkv_wgate=SimpleNamespace(weight=w))
    layer._fused_wqa_wkv_gemm = lambda hidden: hidden
    layer.indexer = SimpleNamespace(weights_proj=lambda hidden: (hidden[:, :1], None))
    qr, score, idx = layer._run_parallel_input_projections(x)
    assert qr is x and score.is_contiguous() and score.dtype == torch.float32
    torch.testing.assert_close(idx, x[:, :1])
    torch.testing.assert_close(score, x.float() @ w.float().T, atol=2e-3, rtol=2e-5)
    with patch.object(cls.__base__, "_run_parallel_input_projections") as original:
        for other in (x[:257], x[:, ::2]):
            assert layer._run_parallel_input_projections(other) is original.return_value
        layer.aux_stream_list = []
        assert layer._run_parallel_input_projections(x) is original.return_value
        layer.aux_stream_list = None
        layer.compressor = None
        assert layer._run_parallel_input_projections(x) is original.return_value
        assert original.call_count == 4
