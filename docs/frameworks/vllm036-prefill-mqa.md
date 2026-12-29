# vLLM 0.36 FP8 MQA 预填充与分页评分

## 选择后端

默认保留 Core 或调用方原有的评分函数。要在 gfx938 上试用本地
`deepgemm.mqa_logits`，在启动目录的 `hcu_adapter.yaml` 中加入以下配置。
若已指定 `HCU_CONFIG`，则修改该文件。重启服务后生效，无需新增服务参数。

```yaml
version: 1
ops:
  vllm_prefill_mqa_logits: deepgemm
```

删掉该项或改成 `core` 即恢复默认。`--moe-backend` 只控制 MoE。
关闭自定义算子或单独关闭 `vllm_prefill_mqa_logits` 也会保留原评分函数。
首次成功执行后，Worker 会在 INFO 级别记录
`HCU MQA prefill executed deepgemm.mqa_logits`。仅凭配置或服务就绪无法确认命中。

## 复用接口

```python
from hcu_adapter.bridges.vllm_prefill_mqa import fp8_mqa_logits

scores = fp8_mqa_logits(q, (keys, scales), weights, starts, ends)
```

调用方只需传入已收集的键和每个查询的绝对起止位置。可通过
`fallback=original_scorer` 保留同签名的原实现。默认 Core 路径对逐头临时张量
按行分块，默认预算 16 MiB，至少计算一行。输出矩阵仍占用 `4*M*N` 字节。

| 输入 | 当前 DeepGEMM 接受的格式 |
|---|---|
| q、keys | 同卡连续 E4M3FN，形状分别为 [M,H,128]、[N,128]，H 为 32 或 64 |
| scales | 每个键一个 FP32，连续 [N] 或 [N,1] |
| weights | FP32 [M,H]，行内连续，允许行间填充 |
| starts、ends | 连续 INT32 [M]，每行满足 0 ≤ start ≤ end ≤ N |
| scores | FP32 [M,N]，使用绝对列，区间 [start,end) 以外为负无穷 |

DTK 返回的每行从该行起点开始紧凑排列。公共实现还原绝对列后再交给上层
TopK。缺包、接口不兼容、设备或输入不匹配时，在启动前回到原路径。
算子启动后的异常和异常输出会向上传递。

GLM 的非分页评分和 DeepSeek V4.1 的 FP8 分块评分直接复用此入口。
DeepSeek V4 C4 仅替换 Core 的 Torch 回退，保留官方已选的原生后端。
依赖 `prefill_logits_provider` 的 LightOp 路径独立判定。分页解码、
SHUFFLE、MX 和 `ops.vllm_paged_mqa_logits` 均不受此项控制。

## 回归

在安装 CPU 测试依赖与 Node.js 的仓库环境检查分派、UI 和测试归属。

```bash
python -m pytest -q tests/adapter/test_prefill_mqa_cpu.py \
  tests/adapter/test_paged_mqa_aiter_dispatch.py tests/adapter/test_ci_vllm_lane.py
python tools/gen_tier_matrix.py --check
```

在有 HCU 的 vLLM 0.36 环境执行设备检查。

```bash
python -m pytest -q tests/kernels/test_vllm_deepgemm_mqa.py
python -m pytest -q tests/adapter/test_deepseek_v4_dp_indexer.py -k test_tp_c4_graph
```

gfx938 的第一条测试禁止回退，逐项核对绝对列、掩码、FP32 参考值、
TopK 和三次变输入图重放。其他架构验证保留原实现。第二条独立检查 C4 图。
Core 对部分点积使用 BF16，真实输入的 TopK 边界可能发生变化。
切换部署默认值前需对同一模型、权重、请求和服务参数分别评测准确率与性能。

## Page64

分页评分沿用 `hcu_adapter.bridges.vllm_paged_mqa.get_paged_mqa_provider()`。
默认 AITER。只有已确认写入布局的调用方才能选择下面的配置。若同时配置预填充，
将两个键写在同一个 `ops` 下。

```yaml
version: 1
ops:
  vllm_paged_mqa_logits: deepgemm
```

适用于 gfx936 和 gfx938，每页先按行写入 64 × 128 字节的 E4M3FN 键，再写
64 个 FP32 缩放值。仅凭张量形状不能识别实际写入顺序，不能传入 SHUFFLE、
逐 token 交错的缩放或 MX 数据。此配置不会改变 GLM 的 SHUFFLE 解码路径。
请求的查询形状为 [B,1,H,128]，H 为 32 或 64，评分宽度按 64 对齐。
DTK 的 `get_paged_mqa_logits_metadata` 和 `fp8_fp4_paged_mqa_logits`
在同一张图中执行。输出为独立的 FP32 张量，超出行有效长度的列填零。
这里不会调用旧的 `paged_mqa_logits`。

关闭总控、缺少该接口或原生约束不满足时，沿用现有 Triton 入口的能力判断。
显式禁用分页算子时，沿用该入口原有的启动拒绝行为。使用以下命令验证。

```bash
python -m pytest -q tests/adapter/test_paged_deepgemm_cpu.py
python -m pytest -q tests/kernels/test_vllm_deepgemm_paged_mqa.py
python -m pytest -q tests/kernels/test_vllm_paged_mqa_fp32.py
```
