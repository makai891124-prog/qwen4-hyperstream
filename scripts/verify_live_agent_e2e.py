"""End-to-End Live Verification of Local Rust Server + OpenAI Tool-Calling Agent + RLM + Lean 4 + CUDA + TTT."""

from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"d:\manhua\qwen4-hyperstream")
EXE = ROOT / "target" / "release" / "qwen4-hyperstream.exe"
GGUF = Path(r"d:\manhua\models\sages\qwen2.5-coder-7b-instruct-q4_k_m.gguf")
TOK = Path(r"d:\manhua\models\sages\coder_tokenizer.json")
PORT = 8791
BASE = f"http://127.0.0.1:{PORT}"

sys.path.insert(0, str(ROOT / "agent"))
from local_agent import run_agent_task
from local_tools import (
    tool_hardware_telemetry,
    tool_lean4_verify,
    tool_python_cuda_eval,
    tool_rlm_recursive_subcall,
    tool_ttt_fast_weight_write,
)


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_ready(timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with _LOCAL_OPENER.open(f"{BASE}/health", timeout=2) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            time.sleep(0.5)
    raise RuntimeError(f"Server did not become ready within {timeout}s: {last_err}")


def main() -> None:
    assert EXE.exists(), f"Missing binary {EXE}"
    assert GGUF.exists(), f"Missing local GGUF {GGUF}"

    print(f"[e2e] Starting local Rust server on {BASE} ...")
    srv = subprocess.Popen(
        [
            str(EXE),
            "--gguf",
            str(GGUF),
            "--tokenizer",
            str(TOK),
            "--bind",
            f"127.0.0.1:{PORT}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        health = wait_ready()
        print("[e2e] Server ready:", json.dumps(health))

        # 1. Direct verification of all local resource bridges (GPU/CUDA, Lean 4.35, Live TTT, RLM)
        hw = tool_hardware_telemetry(include_server=True, server_url=BASE)
        lean_res = tool_lean4_verify(
            "theorem qwen4_hyperstream_unit_norm : (1 : Int) * 1 + 0 * 0 + 0 * 0 + 0 * 0 = 1 := by decide\n"
        )
        cuda_res = tool_python_cuda_eval(
            "import torch; a=torch.randn(512,512,device='cuda',dtype=torch.bfloat16); "
            "b=torch.randn(512,512,device='cuda',dtype=torch.bfloat16); "
            "c=(a@b).norm().item(); print(f'CUDA_BF16_MATMUL_OK norm={c:.2f} dev={torch.cuda.get_device_name(0)}')"
        )
        ttt_res = tool_ttt_fast_weight_write(
            prompt="The local Rust 3-tier loader for Qwen4-35B-A3B is named",
            target_text=" qwen4-hyperstream",
            lr=0.35,
            steps=25,
            server_url=BASE,
        )
        feas_txt = (ROOT / "FEASIBILITY_ANALYSIS.md").read_text(encoding="utf-8")
        rlm_res = tool_rlm_recursive_subcall(
            context_text=feas_txt[:3200],
            sub_question="List the exact total GiB of official Qwen4-35B-A3B BF16 and FP8 models.",
            chunk_chars=1600,
            server_url=BASE,
        )

        # 2. Autonomous OpenAI Tool-Calling Agent loop via official `openai` SDK!
        agent_res = run_agent_task(
            task=(
                "Call the `hardware_telemetry` tool right now to inspect our live RTX 4070 Ti SUPER GPU "
                "and Rust server telemetry, then concisely summarize the GPU name, VRAM usage, and decode speed."
            ),
            base_url=f"{BASE}/v1",
            model="qwen4-hyperstream",
            max_turns=4,
            temperature=0.1,
            verbose=True,
        )

        report = {
            "server_health": health,
            "hardware_telemetry": hw,
            "lean4_verification": lean_res,
            "cuda_sandbox_eval": cuda_res,
            "live_ttt_rewrite": ttt_res,
            "rlm_recursive_subcall": rlm_res,
            "autonomous_tool_agent": agent_res,
        }
        out_path = ROOT / "verification_artifacts" / "live_agent_e2e_report.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        assert lean_res.get("strict_gate_passed") is True, f"Lean 4 gate failed: {lean_res}"
        assert cuda_res.get("exit_code") == 0 and "CUDA_BF16_MATMUL_OK" in cuda_res.get("stdout", ""), cuda_res
        assert ttt_res.get("ok") is True and ttt_res["stats"]["loss_after"] < ttt_res["stats"]["loss_before"], ttt_res
        assert rlm_res["rlm_chunks_processed"] >= 2, rlm_res
        assert len(agent_res["tool_trace"]) >= 1, f"Agent did not invoke tool: {agent_res}"

        print(f"\n[e2e] ALL LIVE SERVER + AGENT + LEAN4 + CUDA + TTT + RLM CHECKS PASSED! Saved: {out_path}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()


if __name__ == "__main__":
    main()
