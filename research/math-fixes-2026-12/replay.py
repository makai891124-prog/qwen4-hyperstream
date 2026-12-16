"""Read-only GPU greedy replay of the archived prompt. Prints no local paths."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "target/release" / ("qwen4-hyperstream.exe" if os.name == "nt" else "qwen4-hyperstream")
PROFILE = ROOT / "verification_artifacts/qwen4_quantum_coalition_vram_profile.json"
# Original tokenizer-compat prompt with add_special_tokens=False.
PROMPT = [623,29144,23470,321,15440,60014,220,19,22188,11,279,37316,8887,3433,12502,314,264,220,16,20,21,49869,57217,17128,369]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(model, arm, steps):
    command = [str(EXE), "--model-dir", str(model), "--vram-expert-mb", "7200",
               "--benchmark-greedy", "--benchmark-prompt-tokens", ",".join(map(str, PROMPT)),
               "--benchmark-steps", str(steps)]
    if arm in ("B", "C", "G"):
        command += ["--quantum-coalition-profile", str(PROFILE)]
    if arm in ("D", "E"):
        command += ["--dispatch", "cpu-offload"]
    if arm in ("C", "E", "F", "G"):
        command += ["--enable-mtp"]
    if arm in ("C", "E", "F"):
        command += ["--experimental-greedy-mtp"]
    t0 = time.monotonic()
    process = subprocess.run(command, capture_output=True, timeout=420)
    elapsed = time.monotonic() - t0
    if process.returncode:
        raise RuntimeError(f"arm {arm} failed ({process.returncode}): "
                           + process.stderr.decode(errors="replace")[-360:].replace(str(model), "<model>"))
    data = process.stdout.decode(errors="replace").splitlines()
    start = next(i for i, ln in enumerate(data) if ln.lstrip().startswith("{"))
    report = json.loads("\n".join(data[start:]))
    telem = report["telemetry"]
    mtp = telem["mtp_speculative"]
    if arm == "G" and (not mtp["requested"] or mtp["enabled"] or mtp["drafted_steps"]):
        raise RuntimeError("greedy serial guard was not applied")
    if "cuda" not in telem["device"].lower():
        raise RuntimeError("expected CUDA execution")
    if report["prefill_tokens"] != len(PROMPT) or len(report["generated_ids"]) != report["decode_steps"]:
        raise RuntimeError("bad token counts")
    return {
        "arm": arm,
        "device": telem["device"],
        "threads": telem["cpu_rayon_threads"],
        "generated_ids": report["generated_ids"],
        "model_passes": report["model_forward_passes"],
        "drafts": mtp["drafted_steps"],
        "mtp_requested": mtp["requested"],
        "mtp_enabled": mtp["enabled"],
        "accepted": mtp["accepted_tokens"],
        "promotions": telem["tier_store"]["dynamic_promotions"],
        "decode_ms": round(report["decode_ms"], 2),
        "tokens_per_second": round(report["decode_tok_s"], 3),
        "process_seconds": round(elapsed, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", choices=list("ABCDEFG"), default=list("BGC"),
                        help="A cold, B warm, C warm MTP, D/E CPU experts off/on MTP, F cold MTP, G warm with greedy guard")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--output", type=Path, help="Optional new file. Existing files are refused.")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("choose a new output name")
    shards = sorted(args.model_dir.glob("model-*-of-*.safetensors"))
    results = {
        "config_sha256": sha(args.model_dir / "config.json"),
        "weight_index_sha256": sha(args.model_dir / "model.safetensors.index.json"),
        "shards": len(shards),
        "shard_bytes": sum(x.stat().st_size for x in shards),
        "profile_sha256": sha(PROFILE),
        "executable_sha256": sha(EXE),
        "prompt": PROMPT,
        "budget": args.steps,
        "runs": [],
    }
    for arm in args.arms:
        row = run(args.model_dir, arm, args.steps)
        print(json.dumps(row), flush=True)
        results["runs"].append(row)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(results, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
