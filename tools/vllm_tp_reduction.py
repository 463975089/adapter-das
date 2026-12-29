# SPDX-License-Identifier: Apache-2.0
"""Check TP4 BF16 sums, padding and CUDA graph replay without loading weights.

python -m torch.distributed.run --standalone --nproc-per-node=4 \
    -m tools.vllm_tp_reduction --hidden-size 2560 --rounds 8

To check AITER, select HCU_AITER_AR=1 before torchrun and add --backend aiter.
The probe does not override the Adapter policy or Core's platform checks.
"""

import argparse
import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from unittest.mock import patch


def within_roundoff(actual, reference, magnitude):
    # Four BF16 inputs, at most three rounded additions. gamma_3 = 3u/(1-3u)
    # for u=2^-8. Use the sum of magnitudes, including near cancellation.
    return abs(actual - reference) <= magnitude * (3 / 253)


def _backend(fixed, aiter):
    if aiter:
        if fixed:
            raise ValueError("AITER does not support VLLM_BATCH_INVARIANT")
        return "AITER_CUSTOM"
    return "all_reduce_batch_invariant" if fixed else "PYNCCL"


def _require_aiter(state, disabled):
    if not (state.installed and state.available is True and state.selected):
        raise RuntimeError("Select AITER AR with HCU_AITER_AR=1 and a compatible Adapter/provider")
    if disabled:
        raise RuntimeError("Core disabled custom all-reduce on this platform")


def summarize(ranks, rounds, fixed, hidden_size, *, aiter=False):
    if len(ranks) != 4 or sorted(r["rank"] for r in ranks) != [0, 1, 2, 3]:
        raise ValueError("Expected ranks 0..3 exactly once")
    backend = _backend(fixed, aiter)
    # Three warmups and one capture per size, then three eager calls per round.
    cycles = rounds + 1  # One extra exact-sum control, after the random inputs.
    if any(r["backend"] != backend or type(r["calls"]) is not int or r["calls"] != 8 + 3 * cycles
           or (aiter and (type(r.get("pynccl_calls")) is not int or r["pynccl_calls"] != 0))
           or r["replays"] != {"5": cycles, "8": 2 * cycles} for r in ranks):
        raise ValueError("Incomplete TP capture, replay or backend evidence")

    # Both modes reduce 5, 8 and 8 rows. Only row 0 and (when present)
    # row 5 carry sentinels. Shape and tail checks use the five live rows.
    live = 5 * hidden_size * cycles
    expected = dict(
        exact_sum=42 * hidden_size, random_sum=42 * hidden_size * rounds,
        sentinels=10 * cycles, eager_vs_graph_five=live,
        eager_vs_graph_zero=8 * hidden_size * cycles,
        eager_vs_graph_changed=8 * hidden_size * cycles,
        eager_5_vs_8=live, graph_5_vs_8=live, eager_tail_change=live, graph_tail_change=live,
    )
    for rank in ranks:
        digest = rank.get("output_sha256")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid TP output SHA256")
        if not isinstance(rank.get("checks"), dict):
            raise ValueError("Missing TP comparisons")
        for name, count in expected.items():
            stat = rank["checks"].get(name, {})
            if (not isinstance(stat, dict)
                    or type(stat.get("elements")) is not int or stat["elements"] != count
                    or type(stat.get("unequal")) is not int or not 0 <= stat["unequal"] <= count):
                raise ValueError(f"Invalid TP comparison counts for {name}")

    def equal(*names):
        return all(r["checks"][name]["unequal"] == 0 for r in ranks for name in names)

    result = dict(
        numerics_ok=equal("exact_sum", "random_sum", "sentinels"),
        rank_consistent=len({r["output_sha256"] for r in ranks}) == 1,
        replay_equal=equal("eager_vs_graph_five", "eager_vs_graph_zero", "eager_vs_graph_changed"),
        tail_independent=equal("eager_tail_change", "graph_tail_change"),
    )
    shape_invariant = equal("eager_5_vs_8", "graph_5_vs_8")
    passed = all(result.values()) and (not (fixed or aiter) or shape_invariant)
    return dict(**result, shape_invariant=shape_invariant, passed=passed,
                backend=backend, rounds=rounds, exact_rounds=1, ranks=ranks)


@contextmanager
def _trace(tp, owner, method, *, aiter):
    """Observe Core's dispatch without replacing the collective or its admission test."""
    original = getattr(owner, method)
    evidence = {"calls": 0}

    def traced(*args, **kwargs):
        result = original(*args, **kwargs)
        if result is not None:
            evidence["calls"] += 1
        return result

    def reduce(x):
        before = evidence["calls"]
        out = tp.all_reduce(x)
        if evidence["calls"] != before + 1:
            raise RuntimeError(f"TP all_reduce did not dispatch once to {method}")
        return out

    def reject_fallback(*args, **kwargs):
        evidence["pynccl_calls"] += 1
        raise RuntimeError("AITER probe fell back to PyNCCL")

    with ExitStack() as stack:
        stack.enter_context(patch.object(owner, method, traced))
        if aiter:
            evidence["pynccl_calls"] = 0
            fallback = tp.device_communicator.pynccl_comm
            if fallback is not None:
                stack.enter_context(patch.object(fallback, "all_reduce", reject_fallback))
        yield reduce, evidence


def probe(torch, tp, width, rounds, fixed, *, aiter=False):
    from vllm.distributed.parallel_state import graph_capture

    backend = _backend(fixed, aiter)
    if aiter:
        from vllm.distributed.device_communicators.aiter_custom_all_reduce import AiterCustomAllreduce

        comm = tp.device_communicator
        owner, method = comm.aiter_ar_comm, "custom_all_reduce"
        if not comm.use_aiter_allreduce or not isinstance(owner, AiterCustomAllreduce) or owner.disabled:
            raise RuntimeError("An enabled vLLM AITER communicator is required for TP4")
    elif fixed:
        from vllm.model_executor.determinism import batch_invariant

        owner, method = batch_invariant, "all_reduce_batch_invariant"
    else:
        owner, method = tp.device_communicator.pynccl_comm, "all_reduce"
        if owner is None or owner.disabled:
            raise RuntimeError("An enabled PyNCCL communicator is required")

    def capture(rows):
        x = torch.zeros((rows, width), dtype=torch.bfloat16, device=tp.device)
        graph = torch.cuda.CUDAGraph()
        with graph_capture(tp.device) as context:
            for _ in range(3):
                reduce(x)
            torch.cuda.synchronize(tp.device)
            with torch.cuda.graph(graph, stream=context.stream):
                y = reduce(x)
        torch.cuda.synchronize(tp.device)
        return graph, x, y

    checks = {}

    def compare(name, a, b, magnitude=None):
        # Bit comparisons include signed zero. Only random non-fixed sums have
        # an error budget; it never applies to rank, replay or padding checks.
        if magnitude is None:
            mismatch = a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)
        else:
            mismatch = ~within_roundoff(a.double(), b, magnitude)
        stat = checks.setdefault(name, dict(elements=0, unequal=0, max_abs=0.0))
        stat["elements"] += a.numel()
        stat["unequal"] += mismatch.sum().item()
        stat["max_abs"] = max(stat["max_abs"], (a.double() - b.double()).abs().max().item())

    digest = hashlib.sha256()
    replays = {"5": 0, "8": 0}
    generator = torch.Generator(device="cpu").manual_seed(2530)
    with _trace(tp, owner, method, aiter=aiter) as (reduce, evidence):
        graphs = {n: capture(n) for n in (5, 8)}
        for step in range(rounds + 1):
            exact = step == rounds
            if exact:
                # Every partial sum of these dyadic inputs is exact in BF16.
                src = torch.randint(-32, 33, (4, 8, width), generator=generator).bfloat16() / 32
            else:
                src = torch.randn(4, 8, width, generator=generator).bfloat16()
            src[:, 0, 0] = torch.arange(1, 5) + step % 16
            src[:, 5, 0] = torch.arange(1, 5)
            reduced = {}
            for label, n in (("five", 5), ("zero", 8), ("changed", 8)):
                inputs = src[:, :n]
                if label == "zero":
                    inputs = inputs.clone()
                    inputs[:, 5:].zero_()
                # Match Core's fixed-order kernel: rank order in FP32, round once.
                ordered = torch.zeros_like(inputs[0], dtype=torch.float32)
                for part in inputs:
                    ordered.add_(part)
                expected = ordered.bfloat16()
                graph, x, y = graphs[n]
                x.copy_(inputs[tp.rank_in_group])
                eager = reduce(x).cpu()
                graph.replay()
                replays[str(n)] += 1
                replay = y.cpu()  # Snapshot before changing the captured buffers.
                for mode, result in (("eager", eager), ("graph", replay)):
                    if (result.shape != expected.shape or result.dtype != torch.bfloat16
                            or not torch.isfinite(result).all()):
                        raise RuntimeError("Invalid TP reduction output")
                    # All ranks traverse the same (step, label, mode) order.
                    digest.update(result.contiguous().view(torch.uint8).numpy().tobytes())
                    compare("sentinels", result[::5, 0], expected[::5, 0])
                    if exact or fixed:
                        compare("exact_sum" if exact else "random_sum", result, expected)
                    else:
                        compare("random_sum", result, inputs.double().sum(0),
                                inputs.double().abs().sum(0))
                    reduced[mode, label] = result[:5]
                compare(f"eager_vs_graph_{label}", eager, replay)
            for mode in ("eager", "graph"):
                compare(f"{mode}_5_vs_8", reduced[mode, "five"], reduced[mode, "zero"])
                compare(f"{mode}_tail_change", reduced[mode, "zero"], reduced[mode, "changed"])

    return dict(rank=tp.rank_in_group, checks=checks, output_sha256=digest.hexdigest(),
                backend=backend, replays=replays, **evidence)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-size", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--backend", choices=("default", "aiter"), default="default",
                        help="Default isolates PyNCCL or batch-invariant sums. AITER requires Adapter opt-in.")
    args = parser.parse_args(argv)
    if args.hidden_size <= 0 or args.rounds < 2:
        parser.error("Require positive hidden size and at least two rounds")
    if os.getenv("WORLD_SIZE") != "4" or os.getenv("LOCAL_WORLD_SIZE") != "4":
        parser.error("Launch four processes on one node")

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    import vllm
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    from vllm import envs
    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    fixed = envs.VLLM_BATCH_INVARIANT
    aiter = args.backend == "aiter"
    if aiter and fixed:
        parser.error("--backend aiter cannot be combined with VLLM_BATCH_INVARIANT")
    parallel = ParallelConfig(tensor_parallel_size=4, distributed_executor_backend="mp",
                              enable_expert_parallel=True, disable_custom_all_reduce=not aiter)
    if aiter:
        from hcu_adapter.bridges import vllm_allreduce

        _require_aiter(vllm_allreduce.state(), parallel.disable_custom_all_reduce)
    with set_current_vllm_config(VllmConfig(parallel_config=parallel)):
        try:
            ps.set_custom_all_reduce(not parallel.disable_custom_all_reduce)
            ps.init_distributed_environment(
                world_size=4, rank=int(os.environ["RANK"]), local_rank=local_rank,
                distributed_init_method="env://", backend="nccl", timeout=timedelta(minutes=5),
            )
            ps.initialize_model_parallel(tensor_model_parallel_size=4)
            tp = ps.get_tp_group()
            local = probe(torch, tp, args.hidden_size, args.rounds, fixed, aiter=aiter)
            ranks = [None] * 4
            dist.all_gather_object(ranks, local, group=tp.cpu_group)
            summary = summarize(ranks, args.rounds, fixed, args.hidden_size, aiter=aiter)
            if tp.rank_in_group == 0:
                summary.update(vllm=vllm.__version__, torch=torch.__version__, hip=torch.version.hip,
                               dtype="bf16", hidden_size=args.hidden_size, seed=2530)
                print("TP_REDUCTION " + json.dumps(summary, allow_nan=False), flush=True)
            return 0 if summary["passed"] else 1
        finally:
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()


if __name__ == "__main__":
    raise SystemExit(main())
