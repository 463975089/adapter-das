# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Real CT parse, Linear constructors/loaders and INT8 postprocess on CPU.

Only hardware admission and nonempty quantization/GEMM use explicit doubles.
Empty inputs must never reach either compute double. No plugin is required.
"""
from functools import partial, wraps

import pytest

import torch
from hcu_adapter.features.dsv41 import dsv41_int8_linear as owned
from vllm import _custom_ops as ops
from vllm.model_executor import parameter
from vllm.model_executor.kernels.linear import (
    AiterInt8LinearKernel,
    Int8LinearLayerConfig,
    TritonInt8LinearKernel,
)
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors as ct
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_w8a8_int8 as int8,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
    CompressedTensorsW8A8Int8,
)

K, N = 16, 6
CALLS = []


def ct_description(strategy="channel", static=False, symmetric=True):
    """A real compressed-tensors checkpoint schema, not a hand-built scheme."""
    weight = {"num_bits": 8, "type": "int", "symmetric": True, "dynamic": False, "strategy": strategy}
    act = {
        "num_bits": 8, "type": "int", "symmetric": symmetric, "dynamic": not static,
        "strategy": "tensor" if static else "token",
    }
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "linear": {"targets": ["Linear"], "format": "int-quantized", "weights": weight, "input_activations": act},
        },
        "ignore": [r"re:.*\.ignored$"],
    }


class _OwnedCT(ct.CompressedTensorsConfig):
    """Real CT parse and scheme construction; only the INT8 selector is ours.

    Hardware availability is doubled; the real CT method owns weight creation,
    loading and postprocess for every supported Linear class.
    """

    def get_quant_method(self, layer, prefix):
        method = super().get_quant_method(layer, prefix)
        if (
            isinstance(layer, linear.LinearBase)
            and type(method) is CompressedTensorsLinearMethod
            and type(getattr(layer, "scheme", None)) is CompressedTensorsW8A8Int8
        ):
            return owned.HcuDSV41Int8LinearMethod(self)
        return method


def config(**kwargs):
    return _OwnedCT.from_config(ct_description(**kwargs))


def select_kernel(kernel_cls=TritonInt8LinearKernel, **kwargs):
    layer_config = Int8LinearLayerConfig(
        is_channelwise=kwargs["is_channelwise"],
        is_static_input_scheme=kwargs["is_static_input_scheme"],
        input_symmetric=kwargs["input_symmetric"],
        is_fused_module=kwargs.get("is_fused_module", False),
    )
    return kernel_cls(layer_config, ["weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj"])


def quantize(x, scale=None, azp=None, symmetric=True):
    rows = x.numel() // x.shape[-1]
    if rows == 0:
        raise RuntimeError("empty input reached native quantization")
    CALLS.append("quant")
    data = x.reshape(rows, x.shape[-1]).to(torch.int8)
    scales = torch.ones((rows, 1), dtype=torch.float32) if scale is None else scale
    if not symmetric and azp is None:
        azp = torch.arange(1, rows + 1, dtype=torch.int32).reshape(rows, 1)
    return data, scales, azp


def gemm(x, w, xs, ws, out_dtype, bias=None, azp_adj=None, azp=None):
    if x.shape[0] == 0:
        raise RuntimeError("empty input reached native GEMM")
    CALLS.append("gemm")
    out = x.float() @ w.float()
    if azp_adj is not None:
        # Core folds a static zero point into the adjustment during loading.
        out -= azp_adj if azp is None else azp * azp_adj
    out = out * xs * ws.reshape(1, -1)
    return (out if bias is None else out + bias).to(out_dtype)


def build(kind="column", cfg=None, k=K, n=N, finalize=True, **kwargs):
    cfg = config() if cfg is None else cfg
    common = dict(
        quant_config=cfg, params_dtype=torch.bfloat16, bias=False,
        prefix="model.layers.0.wkv", disable_tp=True,
    )
    common.update(kwargs)
    if kind == "merged":
        obj = linear.MergedColumnParallelLinear(k, [n // 2, n - n // 2], **common)
    elif kind == "replicated":
        obj = linear.ReplicatedLinear(k, n, **common)
    elif kind == "row":
        obj = linear.RowParallelLinear(k, n, **common)
    else:
        obj = linear.ColumnParallelLinear(k, n, **common)
    # Real CT layout: the loader hands (N, K) rows and native finalization transposes.
    weight = torch.arange(n * k, dtype=torch.int32).remainder(17).reshape(n, k).to(torch.int8)
    scales = torch.arange(1, n + 1, dtype=torch.float32).reshape(n, 1)
    if kind == "merged":
        for shard, width in enumerate(obj.output_partition_sizes):
            start = sum(obj.output_partition_sizes[:shard])
            obj.weight.weight_loader(obj.weight, weight[start:start + width], shard)
            shard_scale = scales[start:start + width] if obj.scheme.strategy == "channel" else torch.tensor(float(shard + 1))
            obj.weight_scale.weight_loader(obj.weight_scale, shard_scale, shard)
    else:
        obj.weight.weight_loader(obj.weight, weight)
        obj.weight_scale.weight_loader(
            obj.weight_scale, scales if obj.scheme.strategy == "channel" else torch.tensor(2.0)
        )
    if obj.input_scale is not None:
        obj.input_scale.weight_loader(obj.input_scale, torch.tensor([0.5]))
    if obj.input_zero_point is not None:
        obj.input_zero_point.weight_loader(obj.input_zero_point, torch.tensor([1], dtype=torch.int8))
    if finalize:
        obj.quant_method.process_weights_after_loading(obj)
    return obj, weight, scales



@pytest.fixture(autouse=True)
def native_cpu_contract(monkeypatch):
    monkeypatch.setattr(ct.CompressedTensorsConfig, '_check_scheme_supported', lambda *a, **kw: True)
    for cls in (TritonInt8LinearKernel, AiterInt8LinearKernel):
        monkeypatch.setattr(cls, 'is_supported', lambda *a: (True, None))
    monkeypatch.setattr(int8, 'init_int8_linear_kernel', select_kernel)
    for module in (parameter, linear):
        monkeypatch.setattr(module, 'get_tensor_model_parallel_rank', lambda: 0)
        monkeypatch.setattr(module, 'get_tensor_model_parallel_world_size', lambda: 1)
    monkeypatch.setattr(ops, 'scaled_int8_quant', quantize)
    monkeypatch.setattr(torch.ops.vllm, 'int8_scaled_mm_func', gemm)


@pytest.mark.parametrize('kind', ['replicated', 'row', 'column', 'merged'])
@pytest.mark.parametrize('shape', [(0, K), (2, 0, K), (0, 3, K)])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
def test_empty_real_linear_layers(kind, shape, dtype):
    obj, _, _ = build(kind)
    if kind == 'replicated':
        assert not hasattr(obj, 'input_size_per_partition')
        assert not hasattr(obj, 'output_size_per_partition')
    before = len(CALLS)
    out, _ = obj(torch.empty(shape, dtype=dtype))
    assert out.shape == (*shape[:-1], N)
    assert out.dtype == dtype and out.device.type == 'cpu'
    assert len(CALLS) == before


@pytest.mark.parametrize('kind', ['replicated', 'row', 'column', 'merged'])
@pytest.mark.parametrize('dimension', ['input', 'output'])
def test_mismatched_layer_dimensions_still_rejected(kind, dimension, monkeypatch):
    obj, _, _ = build(kind)
    attr = dimension + ('_size' if kind == 'replicated' else '_size_per_partition')
    monkeypatch.setattr(obj, attr, getattr(obj, attr) + 1)
    with pytest.raises(ValueError, match='dimensions must match local partitions'):
        obj(torch.empty((0, K), dtype=torch.bfloat16))


def test_nonempty_replicated_still_delegates_native():
    obj, weight, scales = build('replicated')
    x = torch.ones((2, K), dtype=torch.bfloat16)
    before = len(CALLS)
    out, _ = obj(x)
    expected = ((x.float() @ weight.float().t()) * scales.t()).to(x.dtype)
    assert torch.equal(out, expected)
    assert CALLS[before:] == ['quant', 'gemm']


def test_empty_aiter_after_native_postprocess(monkeypatch):
    monkeypatch.setattr(int8, 'init_int8_linear_kernel', partial(select_kernel, AiterInt8LinearKernel))
    obj, _, _ = build(n=16)
    assert type(obj.scheme.kernel) is AiterInt8LinearKernel
    before = len(CALLS)
    out, _ = obj(torch.empty((2, 0, K), dtype=torch.bfloat16))
    assert out.shape == (2, 0, 16) and out.dtype == torch.bfloat16
    assert len(CALLS) == before


def test_empty_binding_is_local_and_preserves_batched_nonempty():
    forward = linear.ColumnParallelLinear.forward
    flatten = linear.apply_flattened
    obj, weight, scales = build()
    assert linear.ColumnParallelLinear.forward is forward
    assert linear.apply_flattened is flatten
    x = torch.ones((2, 3, K), dtype=torch.bfloat16)
    out, _ = obj(x)
    expected = ((x.float() @ weight.float().t()) * scales.t()).to(x.dtype)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("policy", ["master_off", "op_off", "fixed_core", "legacy_core"])
def test_int8_binding_obeys_empty_linear_policy(monkeypatch, policy):
    from hcu_adapter.bridges import vllm_empty_linear

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if policy == "master_off" else "1")
    monkeypatch.setenv("HCU_DISABLE_OPS", "vllm_empty_linear" if policy == "op_off" else "")
    probes = []

    def flatten(fn, x):
        if x.device.type == "meta":
            probes.append(x.shape)
        if x.ndim <= 2:
            return fn(x)
        out = fn(x.view(-1, x.shape[-1]))
        return out.view(*x.shape[:-1], out.shape[-1] if policy == "fixed_core" else -1)

    monkeypatch.setattr(linear, "apply_flattened", flatten)
    if policy != "legacy_core":
        assert not vllm_empty_linear.install()
    before = len(CALLS)
    for kind in ("column", "row", "replicated", "merged"):
        obj, _, _ = build(kind)
        assert ("forward" in vars(obj)) == (policy == "legacy_core")
        assert linear.apply_flattened is flatten
        out, _ = obj(torch.empty((0, K), dtype=torch.bfloat16))
        assert out.shape == (0, N)
        if policy in ("fixed_core", "legacy_core"):
            out, _ = obj(torch.empty((2, 0, K), dtype=torch.bfloat16))
            assert out.shape == (2, 0, N)
    assert len(CALLS) == before
    assert len(probes) == (1 if policy in ("fixed_core", "legacy_core") else 0)


@pytest.mark.parametrize("kind,owner", [
    ("replicated", linear.ReplicatedLinear),
    ("merged", linear.ColumnParallelLinear),
    ("row", linear.RowParallelLinear),
])
@pytest.mark.parametrize("wrap_first", [True, False])
@pytest.mark.parametrize("copy_metadata", [True, False])
@pytest.mark.parametrize("startup_bridge", [False, True])
def test_class_forward_wrapper_survives_int8_binding(
    monkeypatch, kind, owner, wrap_first, copy_metadata, startup_bridge,
):
    # The test process itself may have installed the generic startup bridge.
    if getattr(linear.apply_flattened, "_hcu_empty_linear", False):
        monkeypatch.setattr(linear, "apply_flattened", linear.apply_flattened.__wrapped__)
    if startup_bridge:
        # Mirror 0.36 startup. Its existing empty-batch bridge handles wrapped
        # methods without binding a second copy of Core forward per instance.
        from hcu_adapter.bridges import vllm_empty_linear

        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
        monkeypatch.delenv("HCU_DISABLE_OPS", raising=False)
        monkeypatch.setattr(linear, "apply_flattened", linear.apply_flattened)
        vllm_empty_linear.install()
    original = owner.forward
    calls = []

    def instrumented(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    if copy_metadata:
        instrumented = wraps(original)(instrumented)
    with monkeypatch.context() as patch:
        if wrap_first:
            patch.setattr(owner, "forward", instrumented)
        obj, weight, scales = build(kind)
        if startup_bridge:
            assert "forward" not in vars(obj)
        if not wrap_first:
            patch.setattr(owner, "forward", instrumented)
        assert owner.forward is instrumented
        if startup_bridge:
            assert obj.forward.__func__ is instrumented
        x = torch.ones((2, 3, K), dtype=torch.bfloat16)
        before = len(CALLS)
        out, _ = obj(x)
        assert calls == [obj]
        assert CALLS[before:] == ["quant", "gemm"]
        assert torch.equal(out, ((x.float() @ weight.float().t()) * scales.t()).to(x.dtype))
        key = "x" if kind == "replicated" else "input_"
        out, _ = obj(**{key: torch.empty((2, 0, K), dtype=torch.bfloat16)})
        assert out.shape == (2, 0, N)
        assert calls == [obj, obj]
        assert CALLS[before:] == ["quant", "gemm"]

    out, _ = obj(torch.empty((2, 0, K), dtype=torch.bfloat16))
    assert out.shape == (2, 0, N)
    assert calls == [obj, obj]
    assert CALLS[before:] == ["quant", "gemm"]


def test_wrapped_column_renamed_keyword_without_startup_bridge(monkeypatch):
    if getattr(linear.apply_flattened, "_hcu_empty_linear", False):
        monkeypatch.setattr(linear, "apply_flattened", linear.apply_flattened.__wrapped__)
    original = linear.ColumnParallelLinear.forward

    def wrapped(self, x):
        return original(self, x)

    monkeypatch.setattr(linear.ColumnParallelLinear, "forward", wrapped)
    obj, _, _ = build("column")
    out, _ = obj(x=torch.empty((2, 0, K), dtype=torch.bfloat16))
    assert out.shape == (2, 0, N)


@pytest.mark.parametrize("return_bias", [False, True])
def test_wrapped_replicated_empty_without_startup_bridge(monkeypatch, return_bias):
    if getattr(linear.apply_flattened, "_hcu_empty_linear", False):
        monkeypatch.setattr(linear, "apply_flattened", linear.apply_flattened.__wrapped__)
    original = linear.ReplicatedLinear.forward
    calls = []

    def wrapped(self, x):
        calls.append(self)
        return original(self, x)

    monkeypatch.setattr(linear.ReplicatedLinear, "forward", wrapped)
    obj, _, _ = build("replicated", k=4, n=16, bias=True, skip_bias_add=True, return_bias=return_bias)
    before = len(CALLS)
    result = obj(torch.empty((2, 0, 4), dtype=torch.bfloat16))
    if return_bias:
        result, bias = result
        assert bias is obj.bias
    assert result.shape == (2, 0, 16)
    assert calls == [obj] and len(CALLS) == before
    with pytest.raises(ValueError, match="positive K"):
        obj(torch.empty((2, 0, 0), dtype=torch.bfloat16))
    assert calls == [obj, obj] and len(CALLS) == before


@pytest.mark.parametrize('static', [False, True])
def test_native_asymmetric_zero_point_correction(static):
    obj, weight, scales = build(cfg=config(static=static, symmetric=False))
    x = torch.full((2, K), 3, dtype=torch.bfloat16)
    before = len(CALLS)
    out, _ = obj(x)
    zero = 1 if static else torch.tensor([[1], [2]])
    expected = ((x.float() - zero) @ weight.float().t()) * scales.t() * (0.5 if static else 1)
    assert torch.equal(out, expected.to(x.dtype))
    assert CALLS[before:] == ['quant', 'gemm']
