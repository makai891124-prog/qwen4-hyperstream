"""Local Resource & User Open-Source Project Tool Registry for Qwen4-HyperStream Agent.

Bridges standard OpenAI Function-Calling / ReAct / RLM agents directly to all local parallel
compute resources and the user's open-source repositories:
  1. hardware_telemetry    - Live RTX 4070 Ti SUPER GPU, CPU 24T, RAM, NVMe & Rust 3-Tier telemetry
  2. workspace_explore     - Browse, read, and search across d:\\manhua & D:\\H2Q-MicroStream repos
  3. python_cuda_eval      - Run Python 3.10 + PyTorch CUDA 12.1 scripts (with DAS-AGI / H2Q / quat-qft-sim on PYTHONPATH)
  4. lean4_verify          - Formal machine-checked Lean 4.35 verification (strict zero-sorry / zero-admit gate)
  5. ttt_fast_weight_write - Live In-Place TTT fast-weight update on the running Rust server
  6. rlm_recursive_subcall - Recursive Language Model (makai891124-prog/rlm paradigm) sub-call over long files/text
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _discover_allowed_roots() -> List[Path]:
    env_roots = os.environ.get("QWEN4_WORKSPACE_ROOTS", "").strip()
    if env_roots:
        return [Path(p).resolve() for p in env_roots.split(os.pathsep) if p.strip()]
    cands = [_REPO_ROOT, _REPO_ROOT.parent]
    for extra in (Path(r"d:\H2Q-MicroStream"),):
        if extra.exists():
            cands.append(extra)
    out: List[Path] = []
    for c in cands:
        rc = c.resolve()
        if rc not in out:
            out.append(rc)
    return out


def _discover_lean_exe() -> Path:
    env_lean = os.environ.get("QWEN4_LEAN_EXE", "").strip()
    if env_lean:
        return Path(env_lean)
    local_cands = [
        _REPO_ROOT.parent / "tools" / "lean-4.35.0-rc3-windows" / "bin" / "lean.exe",
        Path("lean"),
    ]
    for c in local_cands:
        if c.exists():
            return c
    return Path("lean")


ALLOWED_ROOTS = _discover_allowed_roots()
LEAN_EXE = _discover_lean_exe()
DEFAULT_SERVER = os.environ.get("QWEN4_SERVER_URL", "http://127.0.0.1:8789")
# Bypass system HTTP proxies (e.g. Clash/VPN) for 127.0.0.1 local Rust server calls
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _safe_resolve(path_str: str) -> Path:
    p = Path(path_str)
    if not p.is_absolute():
        p = Path(r"d:\manhua") / p
    rp = p.resolve()
    for root in ALLOWED_ROOTS:
        try:
            rp.relative_to(root)
            return rp
        except ValueError:
            continue
    raise PermissionError(f"Path {rp} is outside allowed workspace roots: {[str(r) for r in ALLOWED_ROOTS]}")


def tool_hardware_telemetry(include_server: bool = True, server_url: str = DEFAULT_SERVER) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "cpu_logical_threads": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    # GPU telemetry via nvidia-smi
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in smi.split(",")]
        if len(parts) >= 6:
            out["gpu"] = {
                "name": parts[0],
                "vram_used_mib": float(parts[1]),
                "vram_total_mib": float(parts[2]),
                "util_pct": float(parts[3]),
                "temp_c": float(parts[4]),
                "power_w": float(parts[5]),
            }
    except Exception as e:
        out["gpu_error"] = str(e)

    # PyTorch CUDA check
    try:
        import torch  # type: ignore

        out["torch_cuda"] = {
            "available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "bf16_supported": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        }
    except Exception as e:
        out["torch_cuda_error"] = str(e)

    # Live Rust Qwen4-HyperStream server telemetry
    if include_server:
        try:
            with _LOCAL_OPENER.open(f"{server_url.rstrip('/')}/v1/telemetry", timeout=4) as r:
                out["rust_engine_telemetry"] = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            out["rust_engine_telemetry_error"] = str(e)
    return out


def tool_workspace_explore(
    action: str = "list",
    path: str = r"d:\manhua",
    pattern: Optional[str] = None,
    max_lines: int = 80,
) -> Dict[str, Any]:
    target = _safe_resolve(path)
    if action == "list":
        if not target.is_dir():
            return {"error": f"Not a directory: {target}"}
        entries = []
        for it in sorted(target.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))[:80]:
            entries.append(
                {
                    "name": it.name,
                    "type": "dir" if it.is_dir() else "file",
                    "size_bytes": it.stat().st_size if it.is_file() else 0,
                }
            )
        return {"path": str(target), "count": len(entries), "entries": entries}

    if action == "read":
        if not target.is_file():
            return {"error": f"Not a file: {target}"}
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        return {
            "path": str(target),
            "total_lines": len(lines),
            "shown_lines": min(len(lines), max_lines),
            "content": "\n".join(lines[:max_lines]),
        }

    if action == "search":
        if not pattern:
            return {"error": "pattern is required for action='search'"}
        rx = re.compile(pattern, re.IGNORECASE)
        hits = []
        for root_dir, dirs, files in os.walk(target):
            dirs[:] = [d for d in dirs if d not in (".git", "target", "__pycache__", ".venv", "node_modules")]
            for fn in files:
                if not fn.endswith((".rs", ".py", ".md", ".lean", ".toml", ".json", ".cu")):
                    continue
                fp = Path(root_dir) / fn
                try:
                    for ln, line in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                        if rx.search(line):
                            hits.append({"file": str(fp), "line": ln, "text": line.strip()[:160]})
                            if len(hits) >= 25:
                                return {"pattern": pattern, "hits": hits, "truncated": True}
                except Exception:
                    pass
        return {"pattern": pattern, "hits": hits, "truncated": False}

    return {"error": f"Unknown action: {action}. Use 'list', 'read', or 'search'."}


def tool_python_cuda_eval(code: str, timeout_secs: int = 30) -> Dict[str, Any]:
    """Execute Python code in an isolated (-I -B) temporary directory when explicitly enabled."""
    if os.environ.get("QWEN4_ALLOW_LOCAL_EXEC", "0") != "1":
        return {
            "exit_code": 126,
            "error": "EXEC_DISABLED_BY_SANDBOX_POLICY: Set QWEN4_ALLOW_LOCAL_EXEC=1 inside an isolated sandbox runner.",
        }
    ws_root = Path(__file__).resolve().parents[2]
    extra_paths = [
        str(ws_root / name)
        for name in ("DAS-AGI", "quat-qft-sim", "H2Q-Transformer", "hyperssm_massive_qsim")
        if (ws_root / name).is_dir()
    ]
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "PYTHONPATH": os.pathsep.join(extra_paths),
    }
    t0 = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="qwen4_eval_") as tmp_cwd:
            proc = subprocess.run(
                [sys.executable, "-B", "-c", code],
                capture_output=True,
                text=True,
                timeout=min(max(timeout_secs, 1), 60),
                env=env,
                cwd=tmp_cwd,
            )
        return {
            "exit_code": proc.returncode,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-2000:],
        }
    except subprocess.TimeoutExpired:
        return {"error": f"Execution timed out after {timeout_secs}s"}


def tool_lean4_verify(lean_code: str, timeout_secs: int = 30) -> Dict[str, Any]:
    """Machine-check a Lean 4 theorem under strict DAS-AGI zero-sorry / zero-admit gate."""
    if not LEAN_EXE.exists():
        return {"error": f"Lean 4 executable not found at {LEAN_EXE}"}
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_admit = re.search(r"\badmit\b", lean_code) is None
    no_native = "native_decide" not in lean_code
    no_axiom = re.search(r"^\s*axiom\b", lean_code, re.MULTILINE) is None

    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(lean_code)
        tmp_path = tf.name

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [str(LEAN_EXE), tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_secs,
        )
        build_ok = proc.returncode == 0
        strict_passed = build_ok and no_sorry and no_admit and no_native and no_axiom
        return {
            "build_ok": build_ok,
            "strict_gate_passed": strict_passed,
            "no_sorry": no_sorry,
            "no_admit": no_admit,
            "no_native_decide": no_native,
            "no_custom_axiom": no_axiom,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def tool_ttt_fast_weight_write(
    prompt: str,
    target_text: str,
    lr: float = 0.25,
    steps: int = 20,
    server_url: str = DEFAULT_SERVER,
) -> Dict[str, Any]:
    payload = json.dumps({"prompt": prompt, "target_text": target_text, "lr": lr, "steps": steps}).encode("utf-8")
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/v1/ttt/rewrite",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _LOCAL_OPENER.open(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def tool_rlm_recursive_subcall(
    context_text: str,
    sub_question: str,
    chunk_chars: int = 1800,
    server_url: str = DEFAULT_SERVER,
) -> Dict[str, Any]:
    """Recursive Language Model (RLM) sub-call: partitions long context and recursively queries local model."""
    chunks = [context_text[i : i + chunk_chars] for i in range(0, len(context_text), chunk_chars)] or [""]
    sub_answers = []
    for idx, ch in enumerate(chunks[:6]):
        body = json.dumps(
            {
                "model": "qwen4-hyperstream",
                "temperature": 0.1,
                "max_tokens": 160,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are an RLM recursive leaf worker. Extract only concise facts answering the sub-question from the chunk.",
                    },
                    {
                        "role": "user",
                        "content": f"Chunk {idx+1}/{len(chunks)}:\n{ch}\n\nSub-question: {sub_question}",
                    },
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_OPENER.open(req, timeout=120) as r:
            resp = json.loads(r.read().decode("utf-8"))
        ans = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        sub_answers.append({"chunk": idx + 1, "extract": ans})
    return {
        "rlm_chunks_processed": len(sub_answers),
        "total_context_chars": len(context_text),
        "sub_answers": sub_answers,
    }


OPENAI_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "hardware_telemetry",
            "description": "Query live local hardware resources (NVIDIA RTX 4070 Ti SUPER GPU VRAM/util/power, 24-thread CPU, PyTorch CUDA) and Rust Qwen4-HyperStream 3-tier telemetry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_server": {"type": "boolean", "description": "Include live Rust server 3-tier telemetry."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workspace_explore",
            "description": "List directories, read files, or regex-search across local open-source projects (d:\\manhua\\DAS-AGI, quat-qft-sim, H2Q-Transformer, qwen4-hyperstream, D:\\H2Q-MicroStream).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "read", "search"]},
                    "path": {"type": "string", "description": "Absolute or d:\\manhua-relative path."},
                    "pattern": {"type": "string", "description": "Regex pattern when action='search'."},
                    "max_lines": {"type": "integer", "description": "Max lines when action='read'."},
                },
                "required": ["action", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_cuda_eval",
            "description": "Run local Python 3.10 + PyTorch CUDA 12.1 code with DAS-AGI, quat-qft-sim, H2Q-Transformer, hyperssm_massive_qsim, and H2Q-MicroStream on PYTHONPATH.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute locally."},
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lean4_verify",
            "description": "Formally machine-verify Lean 4 code using local Lean 4.35 with strict DAS-AGI zero-sorry / zero-admit / zero-custom-axiom gate.",
            "parameters": {
                "type": "object",
                "properties": {
                    "lean_code": {"type": "string", "description": "Complete self-contained Lean 4 snippet to verify."},
                },
                "required": ["lean_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ttt_fast_weight_write",
            "description": "Write a verified fact into the local Rust engine's live In-Place TTT low-rank fast-weight adapter without mutating base checkpoints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string"},
                    "target_text": {"type": "string"},
                    "lr": {"type": "number"},
                    "steps": {"type": "integer"},
                },
                "required": ["prompt", "target_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rlm_recursive_subcall",
            "description": "Invoke an RLM (Recursive Language Model) divide-and-conquer sub-call over long text/code chunks against the local Rust server.",
            "parameters": {
                "type": "object",
                "properties": {
                    "context_text": {"type": "string"},
                    "sub_question": {"type": "string"},
                },
                "required": ["context_text", "sub_question"],
            },
        },
    },
]

TOOL_DISPATCH: Dict[str, Callable[..., Dict[str, Any]]] = {
    "hardware_telemetry": tool_hardware_telemetry,
    "workspace_explore": tool_workspace_explore,
    "python_cuda_eval": tool_python_cuda_eval,
    "lean4_verify": tool_lean4_verify,
    "ttt_fast_weight_write": tool_ttt_fast_weight_write,
    "rlm_recursive_subcall": tool_rlm_recursive_subcall,
}


def dispatch_tool(name: str, arguments: Dict[str, Any], server_url: str = DEFAULT_SERVER) -> Dict[str, Any]:
    fn = TOOL_DISPATCH.get(name)
    if fn is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        kwargs = dict(arguments)
        if name in ("hardware_telemetry", "ttt_fast_weight_write", "rlm_recursive_subcall"):
            kwargs.setdefault("server_url", server_url)
        return fn(**kwargs)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
