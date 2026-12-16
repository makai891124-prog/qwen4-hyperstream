"""Offline regression for the greedy diagnostic. No weights or model imports."""
import json
import runpy
from copy import deepcopy
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parity = runpy.run_path(str(root / "scripts/verify_qwen4_quantum_upgrade_v2.py"))["greedy_parity"]
archive = root / "verification_artifacts/qwen4_35b_quantum_v2_upgrade_report.json"
arms = json.loads(archive.read_text(encoding="utf-8-sig"))["natural_prompt_efficiency_ladder"]
old = parity(arms)
assert old["a_b_first_difference"]["position_1based"] == 15
assert old["b_c_first_difference"] == {"position_1based": 11, "left": 8169, "right": 3095}
assert not old["greedy_trace_passed"]

# Positive control, a strict prefix mismatch, a missing MTP exercise, and malformed counts.
controls = deepcopy(arms[:3])
a, b, c = controls
a["generated_ids"] = c["generated_ids"] = b["generated_ids"]
assert parity(controls)["greedy_trace_passed"]
c["generated_ids"] = b["generated_ids"][:-1]
c["decode_steps"] -= 1
assert parity(controls)["b_c_first_difference"]["position_1based"] == 24
assert not parity(controls)["greedy_trace_passed"]
c["generated_ids"] = b["generated_ids"]
try:
    parity(controls)
except ValueError:
    pass
else:
    raise AssertionError("mismatched token count accepted")
c["decode_steps"] += 1
c["mtp_drafted_steps"] = 0
assert not parity(controls)["greedy_trace_passed"]
print("greedy archive correctly rejected, synthetic controls passed")

# The actual 33-shard CUDA traces before and after enabling the default greedy guard.
cuda = json.loads(Path(__file__).with_name("cuda_greedy.json").read_text(encoding="utf-8"))
before = cuda["builds"]["delivery_only"]
after = cuda["builds"]["greedy_guard"]
assert before["executable_sha256"] != after["executable_sha256"]
assert len(cuda["prompt"]) == 25 and cuda["budget"] == 24 and cuda["shards"] == 33
assert "".join(x["arm"] for x in before["runs"]) == "AABCCDE"
assert "".join(x["arm"] for x in after["runs"]) == "BGCDE"
for row in before["runs"] + after["runs"]:
    assert len(row["generated_ids"]) == cuda["budget"]
    assert 0 <= row["accepted"] <= row["drafts"] <= row["model_passes"]
    assert abs(24000 / row["decode_ms"] - row["tokens_per_second"]) < 0.001
a1, a2, b1, c1, c2, d1, e1 = before["runs"]
b2, guard, c3, d2, e2 = after["runs"]
assert a1["generated_ids"] == a2["generated_ids"]
assert b1["generated_ids"] == b2["generated_ids"] == guard["generated_ids"]
assert guard["mtp_requested"] and not guard["mtp_enabled"] and not guard["drafts"]
assert c1["generated_ids"] == c2["generated_ids"] == c3["generated_ids"]
assert c3["drafts"] == 14 and c3["accepted"] == 10
assert d1["generated_ids"] == e1["generated_ids"] == d2["generated_ids"] == e2["generated_ids"]
assert e2["drafts"] == 15 and e2["accepted"] == 9
for x, y, pos in [(a1, b1, 19), (b2, c3, 15)]:
    assert next(i for i, (u, v) in enumerate(zip(x["generated_ids"], y["generated_ids"]), 1)
                if u != v) == pos
print("12 GPU traces verified, greedy guard matched, experimental divergence retained")
