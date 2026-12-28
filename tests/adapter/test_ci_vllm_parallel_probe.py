# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from tools import vllm_parallel_probe as probe
from tools.vllm_parallel_profile import check_layerwise_startup


def startup(**args):
    base = dict(model="m", speculative_config=dict(method="mtp", num_speculative_tokens=3),
                cudagraph_metrics=True)
    return "[startup.py:96] non-default args: " + repr({**base, **args}) + "\n"


@pytest.mark.parametrize("layout,axis,backend,manager,engines", [
    ("tp", "tensor_parallel_size", None, None, 1),
    ("pcp", "prefill_context_parallel_size", "deepep_high_throughput", "DeepEPHT", 1),
    ("dp", "data_parallel_size", "deepep_low_latency", "DeepEPLL", 8),
])
def test_independent_layouts(layout, axis, backend, manager, engines):
    kw = {axis: 8}
    line = ""
    if backend:
        kw.update(enable_expert_parallel=True, all2all_backend=backend)
        line = f"Using {manager}All2AllManager all2all manager.\n"
        with pytest.raises(ValueError, match="manager"):
            probe.check_layout(startup(**kw), "m", layout, 8, 3)
    log = startup(**kw) + line
    assert probe.check_layout(log, "m", layout, 8, 3) == engines
    for extra in (dict(pipeline_parallel_size=2), dict(enforce_eager=True),
                  dict(kv_transfer_config={"kv_role": "kv_producer"}),
                  dict(enable_expert_parallel=not bool(backend)),
                  dict(speculative_config={"method": "mtp", "num_speculative_tokens": 1})):
        with pytest.raises(ValueError):
            probe.check_layout(startup(**{**kw, **extra}) + line, "m", layout, 8, 3)
    with pytest.raises(ValueError, match="one vLLM"):
        probe.check_layout(log + log, "m", layout, 8, 3)


def test_replay_binds_graph_window_to_same_server(monkeypatch, tmp_path):
    log = startup(tensor_parallel_size=8)
    (tmp_path / "checkpoint.json").write_text(json.dumps(probe.log_checkpoint(log)))
    calls = []
    monkeypatch.setattr(probe, "inspect_speculative", lambda paths, **kw: calls.append(kw) or {})
    monkeypatch.setattr(probe, "graph_evidence", lambda *a, **kw: {"verdict": "PASS"})
    probe.verify(log + "dispatch", tmp_path, "m", "tp", 8, 3)
    assert calls[0]["require_all_draft_positions"] and calls[0]["require_active_decode_engines"]
    with pytest.raises(ValueError, match="changed"):
        probe.verify("new\n" + log, tmp_path, "m", "tp", 8, 3)
    monkeypatch.setattr(probe, "graph_evidence", lambda *a, **kw: {"verdict": "FAIL"})
    with pytest.raises(ValueError, match="dispatch"):
        probe.verify(log, tmp_path, "m", "tp", 8, 3)


@pytest.mark.parametrize("side,axis,rank,backend,manager,role", [
    ("prefill", "prefill_context_parallel_size", "PCP", "deepep_high_throughput", "DeepEPHT", "kv_producer"),
    ("decode", "data_parallel_size", "DP", "deepep_low_latency", "DeepEPLL", "kv_consumer"),
])
def test_layerwise_mtp_requires_all_workers_and_correct_role(side, axis, rank, backend, manager, role):
    extra = dict(device_name="hca0", transfer_mode="layerwise")
    config = (f"KVTransferConfig(kv_connector='MooncakeConnector', kv_role='{role}', "
              f"kv_connector_extra_config={extra!r}, kv_connector_module_path=None)")
    log = startup(**{axis: 2}, enable_expert_parallel=True, all2all_backend=backend,
                  kv_transfer_config="fixture").replace("'fixture'", config)
    log += f"Using {manager}All2AllManager all2all manager.\n"
    log += "".join(f"(Worker_{rank}{i}_EP{i} pid={10+i}) INFO [mooncake_connector.py:2419] "
                   f"Initializing Mooncake Transfer Engine worker id{i}\n" for i in range(2))
    assert check_layerwise_startup(log, "m", side, 2, 3, "hca0") == (1 if side == "prefill" else 2)
    with pytest.raises(ValueError):
        probe.check_layout(log, "m", rank.lower(), 2, 3)
    module = "kv_connector_module_path=None"
    for old, new in [(role, "kv_both"), (backend, "auto"), (manager, "Other"),
                     ("layerwise", "request"), ("hca0", "hca1"), ("Worker_", "Worker_TP"),
                     ("_EP1", "_EP0"), ("MooncakeConnector", "MultiConnector"),
                     ("KVTransferConfig(", "untrusted("), ("module_path=None", "module_path='x'"),
                     (module, "kv_connector_module_path=fn()"), (module, "**opts"),
                     (module, f"kv_role='{role}'")]:
        assert old in log
        with pytest.raises(ValueError):
            check_layerwise_startup(log.replace(old, new), "m", side, 2, 3, "hca0")
    with pytest.raises(ValueError):
        check_layerwise_startup(log.rsplit("\n", 2)[0], "m", side, 2, 3, "hca0")
