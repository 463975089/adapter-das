# 海光 HCU 联编 vLLM 0.36.0 和 Rust 前端

在 Adapter 仓库根目录执行以下命令。`--with-vllm` 先构建 vLLM，
验证随包的 `vllm-rs`、原生扩展和设备架构，再构建互锁的
`sgl-kernel` 与 `hcu-adapter`。三个 wheel 各自安装，不嵌套打包。
Plugin 单独构建。省略联编参数时保持原来的双包构建。

## 1. 检查编译环境

示例使用 Python 3.12、带 HIP 的海光 PyTorch 2.13、DTK 26.10 和 AI LLVM 22。
需要 Git、CMake、Ninja、C/C++ 编译器、Make、Perl、pkg-config、rustup 和
匹配的 vLLM 运行依赖。使用全新工作目录，避免把旧 wheel 当成本次产物。
先确认五个架构都能由本机编译器处理。旧版编译器可能不识别 gfx946。

```bash
source /opt/dtk/env.sh
export ROCM_PATH=/opt/dtk
/opt/dtk/aillvm/bin/clang++ --version
c++ -print-file-name=librocm_smi64.so
unset PYTHONPATH
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
export PYTHON="$VIRTUAL_ENV/bin/python"
python -m pip show wheel >/dev/null || python -m pip install --no-deps "wheel==0.45.1"
python -m pip show setuptools-scm >/dev/null || python -m pip install --no-deps setuptools-scm
python -m pip show setuptools-rust >/dev/null || python -m pip install --no-deps setuptools-rust
python -m pip show ninja >/dev/null || python -m pip install --no-deps ninja
python -c 'import torch; print(torch.__version__, torch.version.hip); assert torch.version.hip'
cmake --version
ninja --version
```

在 DTK 26.10 镜像中，确认上面的 C++ 命令返回库文件路径，例如
`/opt/hyhal/lib/librocm_smi64.so`。若它只返回文件名，先核实镜像的
HyHAL 开发包和 DTK 环境初始化。链接器通过 `LIBRARY_PATH` 找库，
编译器通过 `CPLUS_INCLUDE_PATH` 找头文件。只设置运行时动态库路径仍可能链接失败。

## 2. 准备 Rust 和编译参数

首次联编需要下载锁文件中的 Cargo 依赖。离线节点需提前准备相同工具链、
Cargo 缓存或 vendor 源，以及 CMake 所需的依赖。根据主机内存调整并发数。

```bash
rustup toolchain install 1.95.0 --profile minimal
export RUSTUP_TOOLCHAIN=1.95.0
rustc --version
cargo --version
export DAS_DTK_TAG=2610
export AMDGPU_TARGETS='gfx928;gfx92a;gfx936;gfx938;gfx946'
export MAX_JOBS=16
export CARGO_BUILD_JOBS=8
```

## 3. 选择一种源码获取方式

**联网构建** 需要有 GitHub 和 OpenDAS 的读权限。私有仓库请预先配置 Git 凭据助手。
联编子进程只接收明确列出的变量。Git 取源、Cargo 和编译工具均不继承
任意 CI 变量或临时 Git 请求头。使用独立构建账户和无凭据的依赖缓存，
避免在构建节点配置发布权限。仅支持环境变量认证时，先在独立取源步骤准备下方镜像。
AI LLVM 需要 `lib/clang/<版本>/include` 下唯一一份 HIP 运行时包装头文件。
脚本在临时目录拉取上游 tag，按 [line card](../../ci/line_card.json) 校验提交，
再取 [OpenDAS](https://developer.sourcefind.cn/codes/OpenDAS/vllm/-/tree/v0.36.0)
固定提交。仅在临时目录应用二进制差异并比较完整 Git tree。校验失败时停止。

```bash
bash packaging/build.sh --with-vllm
```

**本地镜像构建** 可以在有网络的机器上先准备一个 Git 仓库。已有包含两个提交的本地仓库可跳过以下三行。

```bash
git init ../vllm-mirror
git -C ../vllm-mirror fetch --depth=1 https://github.com/vllm-project/vllm.git refs/tags/v0.36.0:refs/tags/v0.36.0
git -C ../vllm-mirror fetch --depth=1 https://developer.sourcefind.cn/codes/OpenDAS/vllm.git 81aafaab7aba123375a6f265da6d44631377726d:refs/heads/hcu-036
```

将整个镜像目录连同隐藏的 `.git` 复制到编译节点，确认两个提交都能读取。只使用镜像中的提交对象，不读取其未提交改动。

```bash
git -C ../vllm-mirror cat-file -t 770a0d5eab903ce8c34f7fd24334cb190dabae94
git -C ../vllm-mirror cat-file -t 81aafaab7aba123375a6f265da6d44631377726d
bash packaging/build.sh --with-vllm --vllm-mirror="$PWD/../vllm-mirror"
```

从无 Git 元数据的 Adapter 源码归档构建时，在构建命令末尾加 `--no-stamp`。
此参数只去掉 Adapter 和配套内核的时间与提交后缀。Rust 前端与 vLLM 共用 DTK 和 PyTorch 版本标签。

## 4. 验证产物并安装

以下命令假设同级目录已有 [vllm-plugin-das](https://github.com/HYGON-AI/vllm-plugin-das)
的配套源码。在刚创建的虚拟环境中操作。先让 pip 根据四个 wheel 的
`Requires-Dist` 离线检查当前镜像，检查过程不下载、不安装任何包。

```bash
python tools/vllm_wheel_targets.py --targets "$AMDGPU_TARGETS" dist/vllm-*.whl dist/sgl_kernel-*.whl
python -m pip wheel --no-deps --no-build-isolation ../vllm-plugin-das/adapter_extension -w dist
sha256sum dist/*.whl
python -m pip install --dry-run --no-index dist/*.whl
```

**检查成功就跳过补包步骤。** 保留镜像中现有的包。若检查报错，先确认包是否存在。
例如旧版 0.33 镜像缺少 `meteorjson` 时，服务会在导入 API 路由时失败。
以下命令仅在缺包时从已配置的软件源安装到虚拟环境，不改动其他包。
离线时在 `pip install` 后加 `--no-index --find-links=/path/to/wheelhouse`。

```bash
python -m pip show meteorjson >/dev/null || python -m pip install --no-deps "meteorjson>=3.13.0,<4"
python -m pip install --dry-run --no-index dist/*.whl
```

已有包版本冲突与缺包分开处理。例如 0.36.0 要求 `xgrammar==0.2.9`、
`compressed-tensors==0.20.1` 和 OpenTelemetry API、SDK、OTLP exporter
`>=1.45.1`。遇到版本冲突时记录差异，使用已匹配的环境验证，不自动升级镜像。
保留配套的海光 PyTorch 和 Triton。运行依赖检查通过后，
只在新虚拟环境安装本次四个产物。即使镜像已有同版本号的旧构建，也能验证实际导入路径。

```bash
python -m pip install --no-index --no-deps --ignore-installed dist/*.whl
cd ..
python -c 'import pathlib, sys, vllm; print(vllm.__file__); assert pathlib.Path(vllm.__file__).resolve().is_relative_to(sys.prefix)'
vllm --version
vllm serve --help
python -c 'import pathlib, subprocess, vllm; subprocess.run([pathlib.Path(vllm.__file__).with_name("vllm-rs"), "--version"], check=True)'
```

确认导入路径属于新环境。在空闲 HCU 上核对 BF16 结果。

```bash
python - <<'PY'
import torch
import vllm._C
print(vllm._C.__file__)
x = torch.randn(32, 4096, dtype=torch.bfloat16, device="cuda")
w = torch.randn(4096, dtype=x.dtype, device=x.device)
out = torch.empty_like(x)
torch.ops._C.rms_norm(out, x, w, 1e-6)
ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
torch.testing.assert_close(out, (ref * w.float()).to(x.dtype))
print("rms_norm PASS")
PY
```

## 5. 用 Rust 前端发送一次真实请求

按挂载路径替换模型。第一个终端启动服务。

```bash
VLLM_USE_RUST_FRONTEND=1 vllm serve /models/Qwen3-8B --served-model-name smoke --host 127.0.0.1
```

第二个终端等待健康检查通过，再确认返回内容。完成后在第一个终端按 Ctrl+C 退出。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"smoke","messages":[{"role":"user","content":"只回答数字，1+1 等于几？"}],"temperature":0,"max_tokens":128,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 升级与 CI

仅运行 L1.5 上游测试时需要 `tblib`。镜像中缺少它时执行
`python -m pip show tblib >/dev/null || python -m pip install --no-deps tblib`。
正常服务不需要额外安装该测试依赖。

变更基线时先审查 OpenDAS 与官方 tag 的差异，再更新 line card 和
[build.py](build.py) 的两个提交。CPU 测试在 Adapter 根目录运行，不需要远端访问。
设备验收单独记录架构、Python 和 Rust 版本、扩展数值、模型请求结果。

```bash
python -m pytest -q tests/adapter/test_ci_vllm_third_party.py tests/adapter/test_ci_vllm_wheel_targets.py
```
