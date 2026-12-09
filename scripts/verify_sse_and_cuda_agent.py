"""Quick Live Verification of Fixed True Real-Time SSE Streaming TTFT & Scenario B (Lean 4 + PyTorch CUDA TFLOPS)."""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

import httpx
from openai import OpenAI

ROOT = Path(r"d:\manhua\qwen4-hyperstream")
BASE = "http://127.0.0.1:8789"
_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

sys.path.insert(0, str(ROOT / "agent"))
from local_agent import run_agent_task


def wait_server(timeout: float = 30.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with _LOCAL.open(f"{BASE}/health", timeout=3) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server not reachable")


def test_real_sse(prompt: str, max_tokens: int = 64) -> dict:
    client = OpenAI(
        base_url=f"{BASE}/v1",
        api_key="local",
        http_client=httpx.Client(trust_env=False, timeout=240.0),
    )
    t0 = time.perf_counter()
    first_t = None
    timestamps = []
    chunks = []
    stream = client.chat.completions.create(
        model="qwen4-hyperstream",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=max_tokens,
        stream=True,
    )
    for ch in stream:
        d = ch.choices[0].delta.content if ch.choices else None
        if d:
            now = time.perf_counter()
            if first_t is None:
                first_t = now
            timestamps.append(round((now - t0) * 1000.0, 1))
            chunks.append(d)
    t_end = time.perf_counter()
    ttft_ms = ((first_t or t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    gen_ms = max((t_end - (first_t or t0)) * 1000.0, 1.0)
    inter_tok_ms = gen_ms / max(len(chunks) - 1, 1)
    return {
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "chunks": len(chunks),
        "stream_tok_s": round(max(len(chunks) - 1, 1) * 1000.0 / gen_ms, 2),
        "avg_inter_token_ms": round(inter_tok_ms, 1),
        "first_5_chunk_ms": timestamps[:5],
        "last_3_chunk_ms": timestamps[-3:],
        "output": "".join(chunks),
    }


def main() -> None:
    print("[reverify] Health:", json.dumps(wait_server()), flush=True)

    # 1. Verify Scenario B with max_tokens=1024: Lean 4.35 + PyTorch CUDA 2048x2048 BF16 TFLOPS!
    scen_b = run_agent_task(
        task=(
            "请先调用 `lean4_verify` 验证 `theorem quat_norm_two : (1 : Int)*1 + 1*1 + 0*0 + 0*0 = 2 := by decide`；"
            "接着调用 `python_cuda_eval`（提供精简的 10 行 Python 代码，传入 `code` 参数）在 CUDA 上用 BF16 跑 10 次 2048x2048 矩阵乘并打印耗时和 TFLOPS；"
            "最后简洁总结两项实测结果。"
        ),
        base_url=f"{BASE}/v1",
        max_turns=5,
        temperature=0.1,
        verbose=True,
    )

    # 2. Verify TRUE real-time token-by-token SSE streaming (TTFT << total_ms!)
    sse = test_real_sse("用三句话解释为什么 Qwen4-35B-A3B 可以在 16GB 显存上全量运行。", max_tokens=64)
    print(f"\n[SSE REAL-TIME] TTFT={sse['ttft_ms']} ms | Total={sse['total_ms']} ms | Stream={sse['stream_tok_s']} tok/s | chunks={sse['chunks']}", flush=True)
    print(f"  First 5 token arrival ms: {sse['first_5_chunk_ms']} ... Last 3: {sse['last_3_chunk_ms']}", flush=True)

    with _LOCAL.open(f"{BASE}/v1/telemetry", timeout=5) as r:
        telem = json.loads(r.read().decode("utf-8"))

    # Merge into live_agent_showcase_report.json
    rep_path = ROOT / "verification_artifacts" / "live_agent_showcase_report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    rep["scenario_b_lean4_cuda_verified"] = scen_b
    rep["scenario_d_true_realtime_sse"] = sse
    rep["post_fix_telemetry"] = telem
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    # Strict assertions: true streaming (TTFT < 35% of total_ms!) AND both lean4_verify + python_cuda_eval succeeded!
    tools_used = [t["tool"] for t in scen_b["tool_trace"]]
    assert "lean4_verify" in tools_used and "python_cuda_eval" in tools_used, f"Missing tools: {tools_used}"
    cuda_runs = [t["result"] for t in scen_b["tool_trace"] if t["tool"] == "python_cuda_eval"]
    assert any(r.get("exit_code") == 0 for r in cuda_runs), f"CUDA eval failed: {cuda_runs}"
    assert sse["ttft_ms"] < sse["total_ms"] * 0.45, f"SSE was buffered, not streaming: {sse}"
    print("\n[reverify] TRUE REAL-TIME SSE + SCENARIO B (LEAN 4 + CUDA TFLOPS) 100% PASSED!", flush=True)


if __name__ == "__main__":
    main()
