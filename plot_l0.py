#!/usr/bin/env python3
"""Make runs/l0.png: L0 summary (probe bars, collapse curves, SIGReg curve)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "runs")


def summary(tag):
    return json.load(open(os.path.join(R, tag, "summary.json")))


def metrics(tag):
    rows = [json.loads(line) for line in open(os.path.join(R, tag, "metrics.jsonl"))]
    return {k: [r[k] for r in rows] for k in rows[0]}


tags = ["none", "vicreg", "sigreg600", "lamb_low", "lamb_high", "sigreg"]
labels = ["none\n(collapse)", "VICReg", "SIGReg\nλ=.02", "SIGReg\nλ=.001", "SIGReg\nλ=.2", "SIGReg\n3000"]
sums = [summary(t) for t in tags]

fig, ax = plt.subplots(2, 2, figsize=(11, 8))

# 1) probe bars
a = ax[0, 0]
acc = [s["final"]["probe_emb_test_acc"] for s in sums]
base = sums[0]["baseline_random_init"]["probe_emb_test_acc"]
colors = ["#999999"] + ["#4c72b0"] * 4 + ["#dd8452"]
a.bar(labels, acc, color=colors)
a.axhline(base, color="k", ls="--", lw=1)
a.text(5.45, base + 0.014, f"random init {base:.3f}", ha="right", fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
a.set_ylim(0, 1.05)
a.set_ylabel("linear probe acc (emb, test)")
a.set_title("L0: MNIST linear probe after 600 steps (3000 for last)")
for i, v in enumerate(acc):
    a.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)

# 2) collapse run curves
a = ax[0, 1]
m = metrics("none")
a.plot(m["step"], m["inv"], label="inv (collapse loss)")
a.plot(m["step"], m["proj_std_mean"], label="proj std (mean)")
a.set_yscale("log")
a.set_xlabel("step")
a.set_title("--reg none: invariance-only collapse")
a.legend(fontsize=8)
a.grid(alpha=0.3)

# 3) SIGReg 3000 curves
a = ax[1, 0]
m = metrics("sigreg")
a.plot(m["step"], m["inv"], label="invariance loss")
a.plot(m["step"], m["reg"], label="SIGReg (raw)")
a.plot(m["step"], m["proj_std_mean"], label="proj std")
a.set_yscale("log")
a.set_xlabel("step")
a.set_title("SIGReg λ=.02, 3000 steps")
a.legend(fontsize=8)
a.grid(alpha=0.3)

# 4) SIGReg curve per knot on test projections
a = ax[1, 1]
s = summary("sigreg")["sigreg_curve"]
t = s["t"]
a.plot(t, s["re_err"], "o-", label="(Re φ̂ − φ)²")
a.plot(t, s["im_err"], "s-", label="(Im φ̂)²")
a.set_xlabel("t (knot)")
a.set_ylabel("mean squared CF error")
a.set_title("SIGReg fit on test proj: where is the mismatch?")
a.set_yscale("log")
a.legend(fontsize=8)
a.grid(alpha=0.3)

fig.tight_layout()
out = os.path.join(R, "l0.png")
fig.savefig(out, dpi=130)
print(out)
