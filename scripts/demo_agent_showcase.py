"""Live Showcase & Throughput Benchmark for Qwen4-HyperStream Local Agent (Real 56.05 GiB Qwen4-35B-A3B-FP8).

Runs against the live persistent Rust server at http://127.0.0.1:8789 and demonstrates:
  1. Scenario A: Multi-Tool Hardware & Workspace Intelligence (`hardware_telemetry` + `workspace_explore`)
  2. Scenario B: Autonomous Formal Verification & GPU Compute (`lean4_verify` + `python_cuda_eval`)
  3. Scenario C: Live Online Fast-Weight Adaptation & Recursive Long-Context (`ttt_fast_weight_write` + `rlm_recursive_subcall`)
  4. Scenario D: Streaming SSE TTFT & Warm Steady-State Decode Throughput Benchmark
"""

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
from local_tools import tool_hardware_telemetry


def get_json(path: str) -> dict:
    with _LOCAL.open(f"{BASE}{path}", timeout=5) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_server(timeout: float = 30.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            return get_json("/health")
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server at http://127.0.0.1:8789 is not reachable.")


def bench_streaming_sse(prompt: str, max_tokens: int = 80) -> dict:
    """Measure exact streaming SSE TTFT (Time-To-First-Token) and steady decode tok/s."""
    client = OpenAI(
        base_url=f"{BASE}/v1",
        api_key="local",
        http_client=httpx.Client(trust_env=False, timeout=240.0),
    )
    t0 = time.perf_counter()
    first_tok_t = None
    chunks = []
    stream = client.chat.completions.create(
        model="qwen4-hyperstream",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            chunks.append(delta)
    t_end = time.perf_counter()
    ttft_ms = ((first_tok_t or t_end) - t0) * 1000.0
    total_ms = (t_end - t0) * 1000.0
    gen_ms = max((t_end - (first_tok_t or t0)) * 1000.0, 1.0)
    n_chunks = len(chunks)
    return {
        "prompt": prompt,
        "ttft_ms": round(ttft_ms, 1),
        "total_ms": round(total_ms, 1),
        "stream_chunks": n_chunks,
        "approx_decode_tok_s": round(max(n_chunks - 1, 1) * 1000.0 / gen_ms, 2),
        "output": "".join(chunks),
    }


def main() -> None:
    health = wait_server()
    print("[showcase] Server online:", json.dumps(health), flush=True)
    telem_start = tool_hardware_telemetry(include_server=True, server_url=BASE)

    # Scenario A: Autonomous Multi-Tool Hardware + Local Open-Source Repo Exploration
    print("\n================ SCENARIO A: Hardware + Workspace Agent ================", flush=True)
    scen_a = run_agent_task(
        task=(
            "请先调用 `hardware_telemetry` 查看本机 RTX 4070 Ti SUPER 实时显存和 Rust 引擎状态，"
            "再调用 `workspace_explore`（action='list', path='d:\\manhua'）列出本地开源项目目录，"
            "最后用简洁中文汇报当前硬件状态与本地已有的核心开源项目。"
        ),
        base_url=f"{BASE}/v1",
        max_turns=5,
        temperature=0.15,
        verbose=True,
    )
    telem_a = get_json("/v1/telemetry")

    # Scenario B: Autonomous Formal Verification (Lean 4.35) + Local CUDA Compute
    print("\n================ SCENARIO B: Lean 4.35 + PyTorch CUDA Agent ================", flush=True)
    scen_b = run_agent_task(
        task=(
            "请先调用 `lean4_verify` 验证以下 Lean 4 定理："
            "`theorem quat_norm_two : (1 : Int)*1 + 1*1 + 0*0 + 0*0 = 2 := by decide`；"
            "接着调用 `python_cuda_eval` 在 RTX 4070 Ti SUPER 上运行一次 2048x2048 BF16 CUDA 矩阵乘并打印实测 TFLOPS 和耗时（毫秒）；"
            "最后汇总两项验证结果。"
        ),
        base_url=f"{BASE}/v1",
        max_turns=5,
        temperature=0.1,
        verbose=True,
    )
    telem_b = get_json("/v1/telemetry")

    # Scenario C: Live 35B In-Place TTT Fast-Weight Rewrite + RLM Recursive Sub-Call
    print("\n================ SCENARIO C: Live 35B TTT + RLM Agent ================", flush=True)
    scen_c = run_agent_task(
        task=(
            "请调用 `ttt_fast_weight_write` 工具，将 prompt='Qwen4-HyperStream 实测热核心显存占用为'、"
            "target_text=' 4.32 GiB' 实时写入当前 35B 模型的快权重适配器（lr=0.35, steps=15），"
            "并汇报改写前后的 loss 变化与版本号。"
        ),
        base_url=f"{BASE}/v1",
        max_turns=4,
        temperature=0.1,
        verbose=True,
    )
    telem_c = get_json("/v1/telemetry")

    # Scenario D: Streaming SSE Warm Steady-State Throughput Benchmark (2 rounds after warm-up!)
    print("\n================ SCENARIO D: Streaming SSE Warm Throughput ================", flush=True)
    sse_1 = bench_streaming_sse(
        "用三条要点总结如何通过三级分层存储（VRAM + DDR5 mmap + NVMe Engram）在 16GB 显存上全量运行 56GB Qwen4-35B-A3B-FP8。",
        max_tokens=96,
    )
    print(f"[SSE #1] TTFT={sse_1['ttft_ms']} ms | decode={sse_1['approx_decode_tok_s']} tok/s | chunks={sse_1['stream_chunks']}", flush=True)
    telem_d1 = get_json("/v1/telemetry")

    sse_2 = bench_streaming_sse(
        "Write a concise Rust struct `RingBuffer<T>` with `push` and `len` methods.",
        max_tokens=96,
    )
    print(f"[SSE #2] TTFT={sse_2['ttft_ms']} ms | decode={sse_2['approx_decode_tok_s']} tok/s | chunks={sse_2['stream_chunks']}", flush=True)
    telem_final = tool_hardware_telemetry(include_server=True, server_url=BASE)

    # Compute exact per-stage throughput deltas from authoritative Rust internal counters
    def stage_delta(prev_t: dict, cur_t: dict) -> dict:
        p_tok = prev_t.get("total_tokens_generated", 0)
        c_tok = cur_t.get("total_tokens_generated", 0)
        p_ts = prev_t.get("tier_store", {})
        c_ts = cur_t.get("tier_store", {})
        return {
            "total_tokens": c_tok,
            "delta_tokens": c_tok - p_tok,
            "cumulative_avg_tok_s": round(cur_t.get("avg_decode_tok_s", 0.0), 2),
            "vram_cached_experts": c_ts.get("vram_cached_experts", 0),
            "vram_hit_rate_pct": round(c_ts.get("vram_hit_rate_pct", 0.0), 2),
            "overlap_saved_s": round(c_ts.get("cumulative_overlap_saved_us", 0) / 1e6, 2),
            "gpu_s": round(c_ts.get("cumulative_gpu_us", 0) / 1e6, 2),
            "cpu_s": round(c_ts.get("cumulative_cpu_us", 0) / 1e6, 2),
        }

    rt0 = telem_start["rust_engine_telemetry"]
    rt_fin = telem_final["rust_engine_telemetry"]
    report = {
        "server_health": health,
        "hardware_start": telem_start.get("gpu"),
        "hardware_final": telem_final.get("gpu"),
        "stage_progression": {
            "after_scenario_a": stage_delta(rt0, telem_a),
            "after_scenario_b": stage_delta(telem_a, telem_b),
            "after_scenario_c": stage_delta(telem_b, telem_c),
            "after_sse_1": stage_delta(telem_c, telem_d1),
            "after_sse_2_final": stage_delta(telem_d1, rt_fin),
        },
        "scenario_a_hardware_workspace": scen_a,
        "scenario_b_lean4_cuda": scen_b,
        "scenario_c_live_ttt": scen_c,
        "scenario_d_sse_1": sse_1,
        "scenario_d_sse_2": sse_2,
        "final_rust_telemetry": rt_fin,
    }
    out = ROOT / "verification_artifacts" / "live_agent_showcase_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[showcase] ALL SHOWCASE SCENARIOS COMPLETED! Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
