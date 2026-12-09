# 开源 Agent 代理对接配置指南 (`http://127.0.0.1:8789/v1`)

`qwen4-hyperstream` 暴露 100% 标准的 OpenAI Chat Completions + Streaming SSE + Function/Tool Calling 接口（`http://127.0.0.1:8789/v1`），可直接接入所有主流开源本地 Agent 框架：

## 1. 本项目内置开源 ReAct + RLM 双模本地代理（已集成 GPU / Lean 4 / DAS-AGI / H2Q / TTT）
```powershell
python d:\manhua\qwen4-hyperstream\agent\local_agent.py --task "检查本机 RTX 4070 Ti SUPER 显存和三级分层状态，并用 Lean 4 证明一个基础四元数定理"
```

## 2. 用户名下 `makai891124-prog/rlm` (Recursive Language Models)
```python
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
result = rlm.completion("递归分析 d:\\manhua\\DAS-AGI 下全部 Rust 源码的并行瓶颈并总结")
```

## 3. Qwen-Agent (`QwenLM/Qwen-Agent`)
```python
from qwen_agent.agents import Assistant
bot = Assistant(
    llm={
        "model": "qwen4-hyperstream",
        "model_server": "http://127.0.0.1:8789/v1",
        "api_key": "EMPTY",
        "generate_cfg": {"top_p": 0.9, "temperature": 0.35},
    },
    function_list=["code_interpreter"],
)
```

## 4. Aider (开源终端 AI 编程代理)
```powershell
$env:OPENAI_API_BASE = "http://127.0.0.1:8789/v1"
$env:OPENAI_API_KEY  = "local"
aider --model openai/qwen4-hyperstream
```

## 5. OpenHands / Cline / Continue.dev (VS Code)
在配置文件中将 Provider 设为 `OpenAI Compatible`：
- **Base URL**: `http://127.0.0.1:8789/v1`
- **API Key**: `local`
- **Model ID**: `qwen4-hyperstream`
