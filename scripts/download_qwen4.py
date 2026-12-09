"""High-Speed Resumable Downloader for Official Qwen4-35B-A3B Weights (ModelScope Direct & Hugging Face).

Supports:
  --source modelscope  (Default, blazing-fast direct CDN bypassing local HTTP proxies; official Alibaba Qwen repo)
  --source hf          (Hugging Face Hub native `hf_xet` downloader)

Variants:
  fp8      (56.05 GiB, Recommended): Qwen/Qwen4-35B-A3B-FP8
  bf16    (105.85 GiB, Lossless):    Qwen/Qwen4-35B-A3B
  gguf-q4  (~33 GiB, Fast 4-bit):    unsloth/Qwen4-35B-A3B-GGUF (HF only)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import httpx

VARIANTS = {
    "fp8": ("Qwen/Qwen4-35B-A3B-FP8", Path(r"d:\manhua\models\Qwen4-35B-A3B-FP8")),
    "bf16": ("Qwen/Qwen4-35B-A3B", Path(r"d:\manhua\models\Qwen4-35B-A3B")),
}


def list_modelscope_files(repo_id: str) -> List[Tuple[str, int]]:
    """Fetch exact recursive file list and byte sizes from ModelScope API (direct, no proxy)."""
    url = f"https://modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True"
    with httpx.Client(trust_env=False, follow_redirects=True, timeout=30.0) as client:
        r = client.get(url, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        data = r.json()
    files_raw = data.get("Data", {}).get("Files", [])
    out: List[Tuple[str, int]] = []
    for f in files_raw:
        if f.get("Type") == "blob":
            path = f.get("Path") or f.get("Name")
            size = int(f.get("Size") or 0)
            if path:
                out.append((path, size))
    # Download small config/tokenizer files first, then shards in order
    out.sort(key=lambda x: (x[0].endswith(".safetensors"), x[0]))
    return out


def download_one_modelscope(
    repo_id: str,
    rel_path: str,
    expected_size: int,
    dest_dir: Path,
    progress_state: Dict[str, float],
    lock: threading.Lock,
    max_retries: int = 12,
) -> None:
    final_path = dest_dir / rel_path
    final_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = final_path.with_suffix(final_path.suffix + ".part")

    if final_path.exists() and (expected_size <= 0 or final_path.stat().st_size == expected_size):
        with lock:
            progress_state["done_files"] += 1
            progress_state["done_bytes"] += final_path.stat().st_size
        return

    url = f"https://modelscope.cn/models/{repo_id}/resolve/master/{rel_path}"

    for attempt in range(1, max_retries + 1):
        try:
            existing = part_path.stat().st_size if part_path.exists() else 0
            if expected_size > 0 and existing > expected_size:
                part_path.unlink(missing_ok=True)
                existing = 0

            headers = {"User-Agent": "Mozilla/5.0"}
            mode = "wb"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"

            with httpx.Client(
                trust_env=False,
                follow_redirects=True,
                timeout=httpx.Timeout(connect=20.0, read=60.0, write=60.0, pool=30.0),
            ) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code == 416 and expected_size > 0 and existing == expected_size:
                        break
                    if existing > 0 and resp.status_code == 200:
                        # Server ignored Range, restart file cleanly
                        existing = 0
                        mode = "wb"
                    resp.raise_for_status()
                    with open(part_path, mode) as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            with lock:
                                progress_state["streamed_bytes"] += len(chunk)

            actual = part_path.stat().st_size
            if expected_size > 0 and actual != expected_size:
                raise IOError(f"Incomplete download for {rel_path}: got {actual} / {expected_size}")
            if final_path.exists():
                final_path.unlink()
            part_path.rename(final_path)
            with lock:
                progress_state["done_files"] += 1
                progress_state["done_bytes"] += actual
                progress_state["completed_shards"] += 1 if rel_path.endswith(".safetensors") else 0
            return
        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(f"Failed downloading {rel_path} after {max_retries} attempts: {e}") from e
            time.sleep(min(15, 2 * attempt))


def download_via_modelscope(repo_id: str, dest_dir: Path, max_workers: int) -> None:
    files = list_modelscope_files(repo_id)
    total_bytes = sum(sz for _, sz in files)
    total_shards = sum(1 for p, _ in files if p.endswith(".safetensors"))
    print(
        f"[download_qwen4] ModelScope Direct: {repo_id} -> {dest_dir}\n"
        f"  Files: {len(files)} ({total_shards} safetensors shards), Total: {total_bytes / (1024**3):.3f} GiB, Workers: {max_workers}",
        flush=True,
    )

    state = {
        "done_files": 0.0,
        "done_bytes": 0.0,
        "streamed_bytes": 0.0,
        "completed_shards": 0.0,
    }
    lock = threading.Lock()
    stop_evt = threading.Event()
    t0 = time.time()

    def reporter() -> None:
        while not stop_evt.wait(15.0):
            with lock:
                streamed = state["streamed_bytes"]
                done_b = state["done_bytes"]
                done_f = int(state["done_files"])
                shards = int(state["completed_shards"])
            dt = max(time.time() - t0, 1e-3)
            speed_mbs = (streamed / (1024 * 1024)) / dt
            # Include in-flight .part sizes for accurate total progress
            part_b = sum(p.stat().st_size for p in dest_dir.rglob("*.part") if p.is_file())
            eff_b = min(total_bytes, done_b + part_b)
            pct = 100.0 * eff_b / max(total_bytes, 1)
            rem_b = max(0.0, total_bytes - eff_b)
            eta_min = (rem_b / (1024 * 1024)) / max(speed_mbs, 0.1) / 60.0
            print(
                f"  [progress] {eff_b/(1024**3):6.2f}/{total_bytes/(1024**3):.2f} GiB ({pct:5.1f}%) | "
                f"shards={shards}/{total_shards} | files={done_f}/{len(files)} | "
                f"speed={speed_mbs:5.1f} MiB/s | ETA={eta_min:4.1f} min",
                flush=True,
            )

    rep_thread = threading.Thread(target=reporter, daemon=True)
    rep_thread.start()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(download_one_modelscope, repo_id, rel, sz, dest_dir, state, lock)
                for rel, sz in files
            ]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_evt.set()
        rep_thread.join(timeout=2.0)

    dt = time.time() - t0
    final_bytes = sum((dest_dir / rel).stat().st_size for rel, _ in files)
    avg_mbs = (state["streamed_bytes"] / (1024 * 1024)) / max(dt, 1e-3)
    print(
        f"\n[download_qwen4] COMPLETE! {final_bytes/(1024**3):.3f} GiB verified ({len(files)} files) "
        f"in {dt/60:.2f} min (avg {avg_mbs:.1f} MiB/s).",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="High-speed resumable Qwen4-35B-A3B downloader")
    parser.add_argument("--variant", choices=["fp8", "bf16"], default="fp8")
    parser.add_argument("--source", choices=["modelscope", "hf"], default="modelscope")
    parser.add_argument("--dest", help="Override target directory")
    parser.add_argument("--max-workers", type=int, default=6)
    args = parser.parse_args()

    repo_id, default_dir = VARIANTS[args.variant]
    target_dir = Path(args.dest) if args.dest else default_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "modelscope":
        download_via_modelscope(repo_id, target_dir, args.max_workers)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=repo_id, local_dir=str(target_dir), max_workers=args.max_workers)


if __name__ == "__main__":
    main()
