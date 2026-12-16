#!/usr/bin/env python3
"""Sanity check: SIGReg should be ~0 for N(0,1) projections and large otherwise."""
import torch
from tiny_lejepa import SIGReg

sig = SIGReg(knots=17, n_proj=256)
N, D = 4000, 16
torch.manual_seed(0)
base = torch.randn(N, D)

cases = {
    "N(0,1)            ": base,
    "N(0,1) * 0.1      ": base * 0.1,
    "N(0,1) * 3        ": base * 3.0,
    "t(df=3)           ": torch.randn(N, D) / torch.randn(N, 1).abs().clamp_min(1e-3) * 0.5,
    "uniform[-1,1]     ": torch.rand(N, D) * 2 - 1,
    "constant 0        ": torch.zeros(N, D),
    "constant 5        ": torch.full((N, D), 5.0),
    "aniso dims x[.1,10]": base * torch.logspace(-1, 1, D),  # unequal variance across dims
}
print(f"target N(0,1), D={D}, N={N}; statistic is N * integral (so ~N*eps = small for H0)")
for name, x in cases.items():
    torch.manual_seed(1)  # same random directions A for every case
    z = x.unsqueeze(0)  # (V=1, N, D)
    print(f"{name} EP/sample = {float(sig(z))/N:9.5f}")
