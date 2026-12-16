"""Exact probability check. Optional argument: path to the audited checkout."""

import json
import sys
from fractions import Fraction as F
from pathlib import Path


def outputs(p, draft):
    # On mismatch, the outer loop samples again from p.
    alpha = p[draft]
    return tuple(alpha * (i == draft) + (1 - alpha) * pi for i, pi in enumerate(p))


for n in range(11):
    for m in range(11 - n):
        p = (F(n, 10), F(m, 10), F(10 - n - m, 10))
        for d in range(3):
            q = outputs(p, d)
            assert sum(q) == 1
            tv = sum(abs(a - b) for a, b in zip(p, q, strict=True)) / 2
            assert tv == p[d] * (1 - p[d]) <= F(1, 4)
assert outputs((F(1, 2), F(1, 2)), 0) == (F(3, 4), F(1, 4))
print("198 exact cases, max TV 1/4")
if len(sys.argv) > 1:
    f = Path(sys.argv[1]) / "verification_artifacts/qwen4_35b_quantum_v2_upgrade_report.json"
    a, b, c = json.loads(f.read_text(encoding="utf-8-sig"))["natural_prompt_efficiency_ladder"][:3]
    for arm in [a, b, c]:
        assert arm["decode_steps"] == len(arm["generated_ids"]) == 24

    def first(x, y):
        return next(
            i
            for i, (u, v) in enumerate(zip(x["generated_ids"], y["generated_ids"], strict=True), 1)
            if u != v
        )

    assert first(a, b) == 15 and first(b, c) == 11
    assert (c["model_forward_passes"], c["mtp_accepted_tokens"]) == (12, 11)
    print("first difference A/B and B/C", first(a, b), first(b, c))
    print("C over B decode throughput", c["decode_tok_s"] / b["decode_tok_s"])
    print("A to C whole process seconds", a["total_process_wall_s"], c["total_process_wall_s"])
