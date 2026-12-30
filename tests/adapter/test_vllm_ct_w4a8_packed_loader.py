# SPDX-License-Identifier: Apache-2.0
"""Verify raw CT checkpoint storage separately from backend-specific tiles."""

import pytest
import torch


@pytest.fixture
def loader():
    # Other framework lanes collect the module before applying host skips.
    from hcu_adapter.features.ct_w4a8 import ct_w4a8_packed_loader

    return ct_w4a8_packed_loader


@pytest.mark.parametrize("hidden,width", [(2048, 128), (768, 64), (512, 8)])
def test_raw_ct_shards_do_not_inherit_packed_tiles(loader, hidden, width):
    layer = torch.nn.Module()
    params = loader.RawCTParameters(layer, 2, hidden, width, lambda p, v: p.copy_(v))
    assert layer.w13_weight_packed.shape == (2, 2 * width, hidden // 8)
    assert layer.w2_weight_packed.shape == (2, hidden, width // 8)
    assert layer.w13_weight_scale.shape == (2, 2 * width, 1)
    assert layer.w2_weight_scale.shape == (2, hidden, 1)
    weight = layer.w2_weight_packed
    codes = torch.full_like(weight, -1)
    weight.weight_loader(weight, codes)
    assert torch.equal(weight, codes)
    params.state = "ready"
    with pytest.raises(RuntimeError, match="reload"):
        weight.weight_loader(weight, codes)
    with pytest.raises(ValueError, match="512.*256"):
        loader.PackedCTParameters(torch.nn.Module(), 2, hidden, width, lambda: None)


@pytest.mark.parametrize("hidden,width", [(513, 128), (512, 127), (0, 8), (True, 8)])
def test_reject_partial_words_before_registering_parameters(loader, hidden, width):
    layer = torch.nn.Module()
    with pytest.raises(ValueError):
        loader.RawCTParameters(layer, 1, hidden, width, lambda: None)
    assert not list(layer.parameters())


def test_packed_tile_contract(loader):
    layer = torch.nn.Module()
    packed = loader.PackedCTParameters(layer, 1, 512, 256, lambda: None)
    assert len(packed.signature()) == 4
    assert layer.w2_weight_packed.shape == (1, 512, 32)
