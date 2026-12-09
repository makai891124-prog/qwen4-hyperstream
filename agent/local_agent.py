"""Open-Source Standard OpenAI Tool-Calling ReAct + RLM Local Agent Client.

Talks to the local Rust `qwen4-hyperstream` OpenAI-compatible server (`http://127.0.0.1:8789/v1`)
via the official `openai` Python SDK and autonomously orchestrates:
  - RTX 4070 Ti SUPER GPU + 24-thread CPU hardware telemetry
  - Workspace exploration across user's open-source repos (`DAS-AGI`, `H2Q-MicroStream`, `quat-qft-sim`, ...)
  - Local PyTorch CUDA 12.1 sandbox execution
  - Local Lean 4.35 formal proof verification
  - Live In-Place TTT fast-weight knowledge distillation
  - RLM (Recursive Language Model) divide-and-conquer sub-calls
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_tools import OPENAI_TOOL_SCHEMAS, dispatch_tool

SYSTEM_PROMPT = (
    "You are Qwen4-HyperStream Local Autonomous Agent running 100% locally on the user's workstation "
    "(Intel i7-14650HX 16C/24T, 32GB DDR5, RTX 4070 Ti SUPER 16GB, 4TB PCIe 4.0 NVMe). "
    "Use the provided tools whenever factual local telemetry, workspace files, CUDA computation, "
    "Lean 4 verification, RLM recursive decomposition, or live TTT memory writes are needed. "
    "Always report exact observed tool outputs truthfully."
)


def run_agent_task(
    task: str,
    base_url: str = "http://127.0.0.1:8789/v1",
    model: str = "qwen4-hyperstream",
    max_turns: int = 6,
    temperature: float = 0.2,
    verbose: bool = True,
) -> Dict[str, Any]:
    client = OpenAI(
        base_url=base_url,
        api_key="local-no-key-required",
        http_client=httpx.Client(trust_env=False, timeout=180.0),
    )
    server_root = base_url.rstrip("/")
    if server_root.endswith("/v1"):
        server_root = server_root[:-3]

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]
    trace: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for turn in range(1, max_turns + 1):
        t_turn = time.perf_counter()
        if verbose:
            print(f"\n[Turn {turn}] ⏳ Prefilling...", end="", flush=True)

        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=OPENAI_TOOL_SCHEMAS,
            temperature=temperature,
            max_tokens=1024,
            stream=True,
        )

        content_parts: List[str] = []
        tc_accum: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        first_tok_t = None
        tok_count = 0

        for chunk in stream:
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            if ch.finish_reason:
                finish_reason = ch.finish_reason
            delta = ch.delta
            if delta and delta.content:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                    if verbose:
                        ttft = first_tok_t - t_turn
                        print(f" (TTFT {ttft:.2f}s)\n  Assistant: ", end="", flush=True)
                tok_count += 1
                content_parts.append(delta.content)
                if verbose:
                    print(delta.content, end="", flush=True)
            if delta and delta.tool_calls:
                for tc_d in delta.tool_calls:
                    idx = tc_d.index if tc_d.index is not None else 0
                    slot = tc_accum.setdefault(
                        idx,
                        {"id": f"call_qwen4_{idx+1}", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tc_d.id:
                        slot["id"] = tc_d.id
                    if tc_d.function:
                        if tc_d.function.name:
                            slot["function"]["name"] += tc_d.function.name
                        if tc_d.function.arguments:
                            slot["function"]["arguments"] += tc_d.function.arguments

        full_content = "".join(content_parts)
        tool_calls = [tc_accum[i] for i in sorted(tc_accum.keys())]

        if verbose:
            elapsed_s = time.perf_counter() - t_turn
            if first_tok_t is not None and tok_count > 1:
                tps = (tok_count - 1) / max(time.perf_counter() - first_tok_t, 1e-3)
                print(f"\n  [finish={finish_reason} | tool_calls={len(tool_calls)} | {tps:.2f} tok/s | {elapsed_s:.2f}s]", flush=True)
            else:
                print(f"\n  [finish={finish_reason} | tool_calls={len(tool_calls)} | {elapsed_s:.2f}s]", flush=True)

        assistant_entry: Dict[str, Any] = {"role": "assistant", "content": full_content}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        if not tool_calls:
            return {
                "task": task,
                "turns": turn,
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                "final_answer": full_content,
                "tool_trace": trace,
            }

        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            if verbose:
                print(f"  -> Calling local tool `{name}`({json.dumps(args, ensure_ascii=False)[:180]})", flush=True)
            result = dispatch_tool(name, args, server_url=server_root)
            res_str = json.dumps(result, ensure_ascii=False)
            if verbose:
                print(f"  <- Tool result: {res_str[:280]}{'...' if len(res_str) > 280 else ''}", flush=True)
            trace.append({"turn": turn, "tool": name, "args": args, "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": name,
                    "content": res_str[:3500],
                }
            )

    return {
        "task": task,
        "turns": max_turns,
        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        "final_answer": messages[-1].get("content", ""),
        "tool_trace": trace,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Qwen4-HyperStream OpenAI Tool-Calling Local Agent")
    parser.add_argument("--base-url", default="http://127.0.0.1:8789/v1")
    parser.add_argument("--model", default="qwen4-hyperstream")
    parser.add_argument("--task", help="Single task to execute autonomously")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--out", help="Optional JSON path to save full agent trace")
    args = parser.parse_args()

    if args.task:
        res = run_agent_task(args.task, base_url=args.base_url, model=args.model, max_turns=args.max_turns)
        if args.out:
            Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    print("Qwen4-HyperStream Interactive Local Agent (streaming enabled; type 'exit' to quit)")
    while True:
        try:
            q = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        run_agent_task(q, base_url=args.base_url, model=args.model, max_turns=args.max_turns)


if __name__ == "__main__":
    main()
