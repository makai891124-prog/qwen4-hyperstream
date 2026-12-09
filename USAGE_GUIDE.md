# Qwen4-HyperStream 本地全量大模型与开源 Agent 实战使用指引报告

> **适用环境**：Windows 11 / Linux 工作站（本机实测基线：NVIDIA RTX 4070 Ti SUPER 16GB `sm_89` + Intel Core i7-14650HX 16核24线程 AVX2/FMA + 32GB DDR5-5600 + 4TB PCIe 4.0 NVMe SSD）
> **开源仓库**：https://github.com/makai891124-prog/qwen4-hyperstream
> **核心模型**：官方全量 `Qwen/Qwen4-35B-A3B-FP8`（56.034 GiB / 33 分片 / 40 层 / 10,240 路由专家 / 20.48B N-gram PLE）及官方无损 BF16（105.85 GiB）、本地 GGUF 极速兼容模式。

---

## 一、实测能力与吞吐速度全景（真实 56.034 GiB 硬件数据）

所有以下数据均采集自本机常驻运行的 `http://127.0.0.1:8789` 服务（原始 JSON 证据见 [verification_artifacts/live_agent_showcase_report.json](verification_artifacts/live_agent_showcase_report.json)）：

### 1. 冷启动 → 热缓存稳态吞吐与资源爬坡曲线（`--vram-expert-mb 8000`）

| 运行阶段 | 累计生成 Token | VRAM 缓存热专家数 | Tier 0 VRAM 命中率 | 整卡显存占用 | 实时 / 累计解码速度 | GPU‖CPU 并发重叠节省 |
|---|---:|---:|---:|---:|---:|---:|
| **冷挂载完成**（33 分片 / 56.03 GiB） | 0 | 0 | 0% | 6,994 / 16,376 MiB（热核心仅 **4.32 GiB**） | 启动耗时 **2.88–2.93 s** | — |
| **冷态首轮**（Scenario A Turn 1） | 28 | 752 | 0.65% | 11,979 / 16,376 MiB | 1.51 tok/s（首次触发 NVMe 页缓存） | 0.17 s |
| **升温期**（Scenario A 结束） | 452 | 1,333（满载） | 23.99% | ~14,800 / 16,376 MiB | **3.87 tok/s** | 34.87 s / 37.34 s |
| **稳态期**（Scenario B 结束） | 2,073 | 1,333 | 30.50% | 14,832 / 16,376 MiB | **4.78 tok/s** | 103.28 s / 114.33 s |
| **热稳态（初版基线）**（Scenario C & D，2,625 tok） | **2,625** | **1,333**（13% 专家占 31.35% 路由） | **31.35%** | **14,832 / 16,376 MiB**（零 OOM，余量 1.54 GiB） | **4.96 tok/s**（实时 SSE 逐字 **4.41 tok/s**，间隔 **215–225 ms/tok**，**TTFT 2.07 s**） | **128.38 s / 142.64 s（90.0% 重叠率）** |
| **升级后热稳态**（纯位运算 AVX2 FP8 + 24T 行并行 + 频率排序抗抖动 LFU） | **620+** | **1,333**（频率优先排序） | **56.82%** | **~14,900–15,186 / 16,376 MiB**（零 OOM） | **6.42 tok/s（刚热身）→ 9.63–10.84 tok/s（DDR5 页缓存全热）**，间隔 **90.7–152 ms/tok**，短 Prompt **TTFT 1.06–1.60 s** | GPU‖CPU 几乎完美平衡（`3.04 s` vs `3.80 s`） |
| **对比：本地 GGUF 极速兼容模式**（7B Q4_K_M） | 132 | 全显存常驻 | 100% | 9,253 / 16,376 MiB | **36.61 tok/s** | — |

> **关键破限亮点**：20.48B N-gram PLE / Engram 查表（128 个分片，原表 19.07 GiB）在 246,432 次查表过程中总计仅读取 **30.08 MiB**，**显存占用严格为 0 字节**；全量 10,240 个 FP8 专家的预解析缩放表仅占 **7.50 MiB** 内存。

### 2. 四大实战场景功能验证结果

| 场景 | 自主调用的本地工具 | 实测表现 |
|---|---|---|
| **A. 硬件感知 + 本地项目探索** | `hardware_telemetry` → `workspace_explore` | 3 轮全自动完成，精准输出本机 RTX 4070 Ti SUPER 实时显存/功耗、Rust 三级存储指标及 `d:\manhua` 开源项目目录报表 |
| **B. 形式化证明 + CUDA 算力实测** | `lean4_verify` → `python_cuda_eval` | Lean 4.35 严格零 `sorry` 门禁 2.21s 证明 `quat_norm_two`；自主编写并执行 PyTorch CUDA BF16 2048×2048 矩阵乘，实测 **67.29 TFLOPS（0.26 ms）**（在 35B 模型同卡驻留时零 OOM 并发运行！） |
| **C. 35B 在线快权重改写** | `ttt_fast_weight_write` | 1.97s 将新验证事实写入 Rank-32 局部余弦门控适配器（`loss: 1.9432 → 1.7783`, `rev 1`），冻结 56GB 主权重且对无关对话零遗忘 |
| **D. 实时逐字 SSE 流式输出** | OpenAI Streaming SSE (`stream=True`) | 首字延迟 **TTFT = 2,068.5 ms**，逐 token 流畅刷出（到达间隔稳定 `215–235 ms/tok`），中文技术总结与 Rust `RingBuffer<T>` 代码生成一次成型 |

---

## 二、服务启动与核心调优参数手册

### 1. 日常推荐启动命令（全量 56.05 GiB 官方 FP8）

```powershell
& d:\manhua\qwen4-hyperstream\target\release\qwen4-hyperstream.exe `
  --model-dir "d:\manhua\models\Qwen4-35B-A3B-FP8" `
  --tokenizer "d:\manhua\models\Qwen4-35B-A3B-FP8\tokenizer-compat\tokenizer.json" `
  --vram-expert-mb 8000 `
  --ram-expert-mb 0 `
  --reasoning-effort off `
  --bind 127.0.0.1:8789
```

### 2. 参数调优速查表（按场景定制）

| CLI 参数 | 推荐值 | 说明与调优建议 |
|---|---:|---|
| `--vram-expert-mb` | `7200` ~ `8500` | Tier 0 GPU 显存热专家预算（MiB）。本机 16GB 显存扣除桌面(~2.3 GiB)与 40 层热核心(4.32 GiB)后剩 ~9.4 GiB：日常联调 CUDA 沙箱推荐 **`7200–8000`**（保留 1.5–2.3 GiB 给 PyTorch）；纯对话追求极限命中率可设 **`8500`**（若桌面应用较少） |
| `--ram-expert-mb` | `0`（推荐） | **`0` 代表零拷贝直算 OS 页缓存模式**：CPU 直接在 `memmap2` 映射地址上用 AVX2/FMA 计算，Windows 自动把最热 ~15–20 GiB 专家页留在 DDR5 物理内存中，彻底避免双倍内存拷贝。仅在 64GB+ 内存机器上才需要设正值显式堆锁定 |
| `--reasoning-effort` | `off` / `low` / `high` | Qwen4 原生思考深度开关：`off` 预填 `<think></think>` 响应最快，最适合高频工具调用 Agent；复杂数学/代码架构推理可在请求 JSON 中单次传 `"reasoning_effort": "low"` 或 `"high"`（响应自动分离 `reasoning_content` 字段） |
| `--dispatch` | `hybrid` | `hybrid`（默认）：GPU 与 24 线程 CPU `rayon::join` 同步并发；`gpu-prefer`：更激进晋升热专家；`cpu-offload`：极低显存模式（整模型仅占 ~4.5 GiB 显存！） |
| `--cpu-threads` | `0`（全核 24T） | Rayon CPU 并行线程池大小，默认自动使用 i7-14650HX 全部 24 逻辑线程；若同时运行重型前台编译可设为 `16` |
| `--ttt-rank` | `32` | 在线 In-Place TTT 低秩适配器秩（借鉴 `H2Q-MicroStream` 低秩本质主义） |
| `--gguf` | 本地 `.gguf` 路径 | 切换到极速 GGUF 兼容后端（如 `d:\manhua\models\sages\qwen2.5-coder-7b-instruct-q4_k_m.gguf`，可达 **36+ tok/s**），共享同一套 API、UI、TTT 与 Agent 工具链 |

### 3. 命令行自检与离线工具模式

```powershell
# 查看官方 BF16 / FP8 精确三级内存预算核算
& d:\manhua\qwen4-hyperstream\target\release\qwen4-hyperstream.exe --inspect-budget

# 对本地权重跑 32 步三级并发压测（不启动 HTTP 服务）
& d:\manhua\qwen4-hyperstream\target\release\qwen4-hyperstream.exe `
  --model-dir "d:\manhua\models\Qwen4-35B-A3B-FP8" --vram-expert-mb 8000 --benchmark-steps 32
```

---

## 三、Web 实时监控与交互控制台 (`http://127.0.0.1:8789/`)

服务启动后，在浏览器直接打开 **`http://127.0.0.1:8789/`**：
1. **左侧「3-Tier Parallel Telemetry」面板**（每 2 秒自动刷新）：
   - 实时展示当前设备、后端类型、累计生成 Token、平均解码速度 (`tok/s`)、映射磁盘容量 (`56.03 GiB`)；
   - 实时监控 **Tier 0 VRAM 热专家数与占用**、**VRAM / RAM / NVMe 命中分布**、**VRAM 命中率** 与 **GPU‖CPU 并发重叠节省时间**；
   - 实时显示 **SU(2) 四元数驱逐记忆吸收数与最大范数缺陷**，以及 **In-Place TTT 当前版本号与活跃词表项**。
2. **左下角「In-Place TTT Live Rewrite」面板**：
   - 输入 `Prompt context`（触发语境）与 `Verified truth`（经验证的新事实），点击 **Rewrite Fast Weights** 即可在 1–2 秒内将新知识无损写入 35B 模型的低秩快权重适配器。
   - 点击 **Reset KV/State** 可一键清空当前会话 KV Cache、DeltaNet 递归状态与四元数状态。
3. **右侧「Local OpenAI-Compatible Console」**：已开启**全链路实时逐字 SSE 打字机流式输出**（`stream: true`），发送后立即显示 `⏳ 正在预填充 Prompt...`，首字到达即逐词刷出并实时显示 **TTFT** 与 **`tok/s`** 速度（内置中文 UTF-8 跨 BPE token 防乱码缓冲）。

---

## 四、内置开源 ReAct + RLM 本地 Agent 实战使用指南

### 1. 启动交互式 Agent REPL 或单次自主任务

```powershell
# 交互式多轮自主代理（可直接用自然语言调度所有本地工具）
python d:\manhua\qwen4-hyperstream\agent\local_agent.py

# 单次命令行自主执行并保存完整可审计 JSON 轨迹
python d:\manhua\qwen4-hyperstream\agent\local_agent.py `
  --task "检查 RTX 4070 Ti SUPER 当前显存，搜索 DAS-AGI 中的四元数证明，并用 Lean 4 验证一条测试引理" `
  --out my_agent_trace.json
```

### 2. 已内置的 6 大本地工具与使用范例

| 工具名 | 底层桥接资源 | 典型提问方式（直接对 Agent 说即可） |
|---|---|---|
| `hardware_telemetry` | `nvidia-smi` + PyTorch CUDA + Rust `/v1/telemetry` | “查一下现在显卡显存用了多少、热专家命中率和解码速度是多少？” |
| `workspace_explore` | 本地 `d:\manhua` 与 `d:\H2Q-MicroStream`（`list` / `read` / `search`） | “列出 `quat-qft-sim/qcuda` 目录并搜索里面的 `CUDA` 核函数定义。” |
| `python_cuda_eval` | 本地 Python 3.10 + PyTorch 2.5.1+cu121（自动挂载 `DAS-AGI`、`quat-qft-sim`、`H2Q-Transformer`、`hyperssm_massive_qsim`、`H2Q-MicroStream`） | “用 PyTorch CUDA 测一下 4096×4096 BF16 矩阵乘的 TFLOPS，或导入 `das_agi` 运行一次谱学习测试。” |
| `lean4_verify` | 本地 Lean 4.35（严格零 `sorry` / 零 `admit` / 零 `native_decide` / 零自定义 `axiom` 门禁） | “帮我写一个单位四元数范数守恒引理，并立刻用 Lean 4 严格验证。” |
| `ttt_fast_weight_write` | 本地 Rust 引擎 `POST /v1/ttt/rewrite` | “把刚才验证通过的新实验结论实时写入 35B 快权重记忆中。” |
| `rlm_recursive_subcall` | 融合 `makai891124-prog/rlm` 递归分治长文本自调用 | “读取这份超长报告，用 RLM 递归分块提取所有关键实验指标并汇总。” |

### 3. 自定义工作区范围与 Lean 路径（环境变量）

```powershell
# 自定义允许 Agent 访问的本地目录（Windows 用分号分隔，Linux 用冒号分隔）
$env:QWEN4_WORKSPACE_ROOTS = "d:\manhua;d:\H2Q-MicroStream;d:\my_new_project"
# 自定义 Lean 4 可执行文件路径
$env:QWEN4_LEAN_EXE = "d:\manhua\tools\lean-4.35.0-rc3-windows\bin\lean.exe"
# 自定义本地服务器地址
$env:QWEN4_SERVER_URL = "http://127.0.0.1:8789"
```

---

## 五、主流第三方开源 Agent 与 SDK 一键接入指南

本服务器暴露 100% 标准 OpenAI 协议接口：`http://127.0.0.1:8789/v1`（无需真实 API Key，任意占位字符串如 `"local"` 即可）。

### 1. Python 官方 `openai` SDK（含实时 SSE 流式与代理绕过）

```python
import httpx
from openai import OpenAI

# 重要：若本机开启了 Clash / VPN 系统代理，务必设置 trust_env=False 防止 127.0.0.1 被转发到代理导致 400 错误！
client = OpenAI(
    base_url="http://127.0.0.1:8789/v1",
    api_key="local",
    http_client=httpx.Client(trust_env=False, timeout=240.0),
)

# 实时逐字流式输出
stream = client.chat.completions.create(
    model="qwen4-hyperstream",
    messages=[{"role": "user", "content": "用 Rust 实现一个无锁环形队列"}],
    stream=True,
    temperature=0.3,
    max_tokens=512,
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

### 2. 接入你名下的 `makai891124-prog/rlm` (Recursive Language Models)

```python
import os
os.environ["NO_PROXY"] = "127.0.0.1,localhost"

from rlm import RLM
rlm = RLM(
    backend="openai",
    backend_kwargs={
        "model_name": "qwen4-hyperstream",
        "base_url": "http://127.0.0.1:8789/v1",
        "api_key": "local",
    },
    environment="local",
)
print(rlm.completion("递归分析 d:\\manhua\\DAS-AGI 下所有 Rust 算子的并行架构"))
```

### 3. 接入 Qwen-Agent / Aider / OpenHands / Cline / Continue.dev

- **Aider（终端开源编程 Agent）**：
  ```powershell
  $env:NO_PROXY = "127.0.0.1,localhost"
  $env:OPENAI_API_BASE = "http://127.0.0.1:8789/v1"
  $env:OPENAI_API_KEY  = "local"
  aider --model openai/qwen4-hyperstream
  ```
- **Qwen-Agent**：将 `llm.model_server` 设为 `"http://127.0.0.1:8789/v1"`、`model` 设为 `"qwen4-hyperstream"`。
- **Cline / Continue.dev / OpenHands**：Provider 选 `OpenAI Compatible`，Base URL 填 `http://127.0.0.1:8789/v1`，Model ID 填 `qwen4-hyperstream`，API Key 填 `local`。

---

## 六、HTTP API 端点参考

| 方法与路径 | 用途 | 示例 Body / 说明 |
|---|---|---|
| `GET /` | 嵌入式 Web 实时监控与对话控制台 | 浏览器直接打开 |
| `GET /health` | 服务健康检查 | 返回 `status`, `model`, `device` |
| `GET /v1/models` | OpenAI 模型列表 | 返回已挂载模型名与 `qwen4-hyperstream` 别名 |
| `GET /v1/telemetry` | 完整三级存储/热专家命中率/GPU‖CPU 重叠/PLE/Quat/TTT 遥测 | JSON 实时快照 |
| `POST /v1/chat/completions` | OpenAI 聊天补全（支持 `stream: true` 逐字 SSE、`tools` 原生工具调用、`reasoning_effort`） | 标准 OpenAI JSON |
| `POST /v1/ttt/rewrite` | 实时 In-Place TTT 快权重写入 | `{"prompt":"...","target_text":"...","lr":0.35,"steps":15}` |
| `POST /v1/ttt/snapshot` | 保存快权重快照 | `{"note":"before experiment"}` → 返回 `snapshot_id` |
| `POST /v1/ttt/rollback` | 一键回滚快权重至历史快照 | `{"id":"snap-rev-0"}` |
| `POST /v1/reset` | 重置 KV Cache、DeltaNet 状态、PLE 环缓冲与四元数记忆 | 无 Body |

---

## 七、性能优化与常见故障排查（实战避坑清单）

1. **开启 Clash / FlClash / VPN 时请求 `127.0.0.1:8789` 返回 `400 Bad Request`**：
   - **原因**：Windows 系统代理拦截了回环地址。
   - **解决**：本项目内置 `local_agent.py` 与 `local_tools.py` 已自动绕过代理；若使用第三方 CLI（Aider / curl / Python），请设置 `$env:NO_PROXY = "127.0.0.1,localhost"` 或在 `httpx.Client(trust_env=False)` 中关闭环境代理。
2. **首次提问前几十个 Token 较慢（3.5 tok/s），随后显著加速（6.4 → 10.84 tok/s）**：
   - **原因**：前 1–2 轮对话正在按命中频率将最热的 1,333 个 MoE 专家晋升至 Tier 0 GPU 显存（命中率爬升至 **56.82%**），并将常用冷专家页稳定在 Windows DDR5 Standby 缓存中。保持服务常驻即可长期维持 **6.4–10.8 tok/s** 的流畅逐字流式输出。
   - **长 Prompt Agent 提示**：开启 6 个工具 Schema 的 Agent 模式每轮输入约 1,200–1,800 tokens，预填充（Prefill）仍需约 26–32 秒后才会开始流式吐字；日常轻对话推荐直接使用 Web 控制台（短 Prompt 首字仅 **1.06–1.60 s**），追求毫秒级响应可随时用 `--gguf` 切换本地极速模式（**36.6 tok/s**）。
3. **显存不足或同时运行其他 CUDA 训练脚本时触发 OOM**：
   - 降低 `--vram-expert-mb`（例如从 `8000` 降至 `5000` 或极端情况下用 `--dispatch cpu-offload --vram-expert-mb 0`，整模型显存仅 ~4.5 GiB！）。
4. **如何离线重新编译 Release + CUDA `sm_89`**：
   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File d:\manhua\qwen4-hyperstream\scripts\build_windows_cuda.ps1 -Offline
   ```
5. **如何切换至原始无损 BF16（105.85 GiB）**：
   ```powershell
   python d:\manhua\qwen4-hyperstream\scripts\download_qwen4.py --variant bf16
   & d:\manhua\qwen4-hyperstream\target\release\qwen4-hyperstream.exe --model-dir "d:\manhua\models\Qwen4-35B-A3B" --vram-expert-mb 7500 --ram-expert-mb 0
   ```
