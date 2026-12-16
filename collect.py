#!/usr/bin/env python3
"""Print a markdown table over runs/*/summary.json."""
import glob
import json
import os

rows = []
for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "runs", "*", "summary.json"))):
    s = json.load(open(p))
    a, f = s["args"], s["final"]
    b = s.get("baseline_random_init", {})
    rows.append(
        (
            s["tag"],
            a["reg"],
            a["lamb"],
            a["steps"],
            f.get("probe_emb_test_acc"),
            b.get("probe_emb_test_acc"),
            None
            if b.get("probe_emb_test_acc") is None
            else round(f.get("probe_emb_test_acc") - b["probe_emb_test_acc"], 4),
            f.get("probe_proj_test_acc"),
            s.get("test_proj_std_mean"),
            s.get("test_eff_rank_proj"),
            f.get("sigreg_test_per_sample"),
            s.get("train_wall_sec"),
        )
    )

print("| tag | reg | lamb | steps | probe_emb | rand_init | Δ | probe_proj | proj_std | er_proj | sigreg/sample | sec |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
