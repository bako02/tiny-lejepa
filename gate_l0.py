#!/usr/bin/env python3
"""L0 mastery gate — machine-checkable part.

G1  collapse run: some `--reg none` run has  proj_std_mean < 0.05,
    probe on proj < 0.35, and emb probe no more than +10 pts over random init.
G2  SIGReg run: some `--reg sigreg` run with >= 600 steps has
    emb probe >= 0.90 and >= +15 pts over its own random-init baseline.
G3  manual: the closed-book explanation is written in LOG.md.

Exit 0 = both G1 and G2 pass.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
runs = [
    json.load(open(p))
    for p in sorted(glob.glob(os.path.join(HERE, "runs", "*", "summary.json")))
]


def delta(s):
    return s["final"]["probe_emb_test_acc"] - s["baseline_random_init"]["probe_emb_test_acc"]


g1 = [
    s
    for s in runs
    if s["args"]["reg"] == "none"
    and s.get("test_proj_std_mean", 1.0) < 0.05
    and s["final"]["probe_proj_test_acc"] < 0.35
    and delta(s) < 0.10
]
g2 = [
    s
    for s in runs
    if s["args"]["reg"] == "sigreg"
    and s["args"]["steps"] >= 600
    and s["final"]["probe_emb_test_acc"] >= 0.90
    and delta(s) >= 0.15
]

ok = True
for name, passed, tags in [
    ("G1 collapse reproduced (none: proj_std<0.05, probe_proj<35%, emb delta<10pts)", bool(g1), [s["tag"] for s in g1]),
    ("G2 SIGReg works (probe_emb>=90%, delta>=15pts)", bool(g2), [s["tag"] for s in g2]),
]:
    print(("PASS" if passed else "FAIL"), "-", name, ("[" + ", ".join(tags) + "]") if tags else "")
    ok = ok and passed
print("MANUAL - G3: closed-book explanation written in LOG.md")
sys.exit(0 if ok else 1)
