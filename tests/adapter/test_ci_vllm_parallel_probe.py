# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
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
    ("ifb", "data_parallel_size", "allgather_reducescatter", "AgRs", 8),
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


@pytest.mark.parametrize("backend", [None, "auto", "allgather_reducescatter"])
def test_ifb_requires_resolved_manager_independent_of_moe(backend):
    options = dict(data_parallel_size=4, enable_expert_parallel=True)
    if backend is not None:
        options["all2all_backend"] = backend
    agrs = "Using AgRsAll2AllManager all2all manager.\n"
    ll = "Using DeepEPLLAll2AllManager all2all manager.\n"
    for moe in ("auto", "deep_gemm"):
        log = startup(**options, moe_backend=moe)
        assert probe.check_layout(log + agrs * 2, "m", "ifb", 4, 3) == 4
        for wrong in ("", ll, agrs + ll):
            with pytest.raises(ValueError, match="manager"):
                probe.check_layout(log + wrong, "m", "ifb", 4, 3)
        with pytest.raises(ValueError, match="manager"):
            probe.check_layout(log + agrs, "m", "dp", 4, 3)
        with pytest.raises(ValueError, match="manager"):
            probe.resolve_graph_mode(log + agrs, log + agrs + ll, "ifb", 4)


@pytest.mark.parametrize("backend", ["deepep_low_latency", "deepep_auto", "deepep_high_throughput"])
def test_ifb_rejects_explicit_deepep_even_with_agrs_log(backend):
    log = startup(data_parallel_size=8, enable_expert_parallel=True, all2all_backend=backend)
    with pytest.raises(ValueError, match="manager"):
        probe.check_layout(log + "Using AgRsAll2AllManager all2all manager.\n", "m", "ifb", 8, 3)


def test_replay_binds_graph_window_to_same_server(monkeypatch, tmp_path):
    log = startup(tensor_parallel_size=8)
    (tmp_path / "checkpoint.json").write_text(json.dumps(probe.log_checkpoint(log)))
    path = tmp_path / "answers.json"

    def rows(indices):
        return [dict(index=i, output=probe.log_checkpoint(str(316782 + i)), finish="stop",
                     prompt_tokens=10 + i, completion_tokens=12) for i in indices]

    measured_log = log + "dispatch"
    samples = {"before": b"metrics before\n", "after": b"metrics after\n"}
    for key, value in samples.items():
        (tmp_path / key).write_bytes(value)
    answers = dict(checkpoint=probe.log_checkpoint(log), end=probe.log_checkpoint(measured_log),
                   metrics_sha256={k: hashlib.sha256(v).hexdigest() for k, v in samples.items()},
                   warmup=rows([51, 52]),
                   measured=rows(range(4)))
    path.write_text(json.dumps(answers))
    calls = []
    monkeypatch.setattr(probe, "inspect_speculative", lambda paths, **kw: calls.append(kw) or {})
    windows = []

    def capture(text, *, previous_log, expected_mode):
        windows.append((previous_log, text))
        return {"verdict": "PASS"}

    monkeypatch.setattr(probe, "graph_evidence", capture)
    report = probe.verify(measured_log + "later dispatch", tmp_path, "m", "tp", 8, 3)
    assert windows == [(log, measured_log)]
    assert report["requests"] == 4 and report["longest_prompt"] == 13
    assert calls[0]["require_all_draft_positions"] and calls[0]["require_active_decode_engines"]
    for name, data in samples.items():
        (tmp_path / name).write_bytes(data.replace(b"\n", b"\r\n"))
        with pytest.raises(ValueError, match="metric"):
            probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
        (tmp_path / name).write_bytes(data)
    path.write_text(json.dumps({k: v for k, v in answers.items() if k != "metrics_sha256"}))
    with pytest.raises(ValueError, match="metric"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(answers))
    for changed in (log, log + "dispAtch", log + "dispatc"):
        with pytest.raises(ValueError, match="changed"):
            probe.verify(changed, tmp_path, "m", "tp", 8, 3)
    with pytest.raises(ValueError, match="changed"):
        probe.verify("new\n" + log, tmp_path, "m", "tp", 8, 3)
    for bad in (dict(answers, checkpoint=probe.log_checkpoint("other")), dict(answers, warmup=[]),
                {k: v for k, v in answers.items() if k != "end"},
                dict(answers, end=probe.log_checkpoint(log)), dict(answers, end={"length": True}),
                dict(answers, measured=rows([0, 1, 2, 2])),
                dict(answers, measured=[dict(a, finish="length") for a in rows(range(4))]),
                dict(answers, measured=[dict(a, prompt_tokens=True) for a in rows(range(4))])):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)
    path.write_text(json.dumps(answers))
    monkeypatch.setattr(probe, "graph_evidence", lambda *a, **kw: {"verdict": "FAIL"})
    with pytest.raises(ValueError, match="dispatch"):
        probe.verify(measured_log, tmp_path, "m", "tp", 8, 3)


@pytest.mark.parametrize("missing_metrics", [False, True])
def test_wrong_dp_answer_keeps_evidence_and_fails_replay(monkeypatch, tmp_path, missing_metrics):
    def reply(base, route, body, timeout):
        i = body["seed"] - 42
        answer = "wrong" if i in (14, 52) else f" {316782 + i}\n"
        message = dict(content=answer, reasoning="private trace")
        return dict(choices=[dict(finish_reason="stop", message=message)],
                    usage=dict(prompt_tokens=100, completion_tokens=13))

    class Opener:
        def open(self, url, timeout):
            if (tmp_path / "before").exists():
                if missing_metrics:
                    raise TimeoutError("final metrics")
                log.write_text("prefix dispatch")
            return io.BytesIO(b"metrics")

    log = tmp_path / "log"
    log.write_text("prefix")
    monkeypatch.setattr(probe, "http_json", reply)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(probe.urllib.request, "build_opener", lambda _: Opener())
    if missing_metrics:
        with pytest.raises(TimeoutError, match="final metrics"):
            probe.measure("test", log, tmp_path, "m", 8)
        answers = json.loads((tmp_path / "answers.json").read_text())
        assert len(answers["measured"]) == 24 and "end" not in answers
        with pytest.raises(ValueError, match="boundaries"):
            probe.verify("prefix dispatch", tmp_path, "m", "dp", 8, 3)
        return
    probe.measure("test", log, tmp_path, "m", 8)
    raw = (tmp_path / "answers.json").read_text()
    assert json.loads(raw)["end"] == probe.log_checkpoint("prefix dispatch")
    assert json.loads(raw)["metrics_sha256"] == {
        name: hashlib.sha256(b"metrics").hexdigest() for name in ("before", "after")
    }
    assert not any(value in raw for value in ("wrong", "private trace", '"316782"'))
    assert len(json.loads(raw)["measured"]) == 24
    for name in ("before", "after"):
        assert (tmp_path / name).read_bytes() == b"metrics"
    with pytest.raises(ValueError, match=r"probes \[52, 14\]"):
        probe._verify_answers(json.loads(raw), probe.log_checkpoint("prefix"), 8)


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


@pytest.mark.parametrize("failed", [51, 1, "before"])
def test_timeout_saves_other_receipts_and_rejects_replay(monkeypatch, tmp_path, failed):
    log = tmp_path / "log"
    prefix = startup(tensor_parallel_size=8)
    log.write_text(prefix)
    calls = []

    def reply(base, route, body, timeout):
        i = body["seed"] - 42
        calls.append(i)
        if i == failed:
            raise TimeoutError("private request details")
        return dict(choices=[dict(finish_reason="stop", message=dict(content=str(316782 + i)))],
                    usage=dict(prompt_tokens=10, completion_tokens=2))

    class Opener:
        def open(self, url, timeout):
            if failed == "before":
                raise TimeoutError("initial metrics")
            if (tmp_path / "before").exists():
                log.write_text(prefix + "dispatch")
                return io.BytesIO(b"end")
            return io.BytesIO(b"start")

    monkeypatch.setattr(probe, "http_json", reply)
    monkeypatch.setattr(probe.time, "sleep", lambda _: None)
    monkeypatch.setattr(probe.urllib.request, "build_opener", lambda _: Opener())
    if failed == "before":
        with pytest.raises(TimeoutError, match="initial metrics"):
            probe.measure("test", log, tmp_path, "m", 1)
        answers = json.loads((tmp_path / "answers.json").read_text())
        assert [row["index"] for row in answers["warmup"]] == [51, 52]
        assert sorted(calls) == [51, 52] and not answers.get("measured")
        assert "end" not in answers and not (tmp_path / "checkpoint.json").exists()
        return
    probe.measure("test", log, tmp_path, "m", 1)
    raw = (tmp_path / "answers.json").read_text()
    answers = json.loads(raw)
    assert "private" not in raw and sorted(calls) == [0, 1, 2, 3, 51, 52]
    rows = answers["warmup"] + answers["measured"]
    assert [row["index"] for row in rows] == [51, 52, 0, 1, 2, 3]
    for row in rows:
        i = row["index"]
        if i == failed:
            assert row == {"index": i, "error": "TimeoutError"}
        else:
            assert row["output"] == probe.log_checkpoint(str(316782 + i))
    assert answers["end"] == probe.log_checkpoint(prefix + "dispatch")
    assert answers["metrics_sha256"] == {k: hashlib.sha256(v).hexdigest()
                                         for k, v in (("before", b"start"), ("after", b"end"))}
    with pytest.raises(ValueError, match="answer receipt"):
        probe.verify(log.read_text(), tmp_path, "m", "tp", 8, 3)
    # Even apparently complete evidence cannot rehabilitate an errored request.
    row = next(row for row in rows if row["index"] == failed)
    row.update(finish="stop", output=probe.log_checkpoint(str(316782 + failed)),
               prompt_tokens=10, completion_tokens=2)
    with pytest.raises(ValueError, match="answer receipt"):
        probe._verify_answers(answers, probe.log_checkpoint(prefix), 1)
