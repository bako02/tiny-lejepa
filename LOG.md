# LOG — jepa (L0)

## 2026-12-16 — L0 scaffold + first sweep → gate PASS

Setup notes:
- `/usr/bin/python3 -m venv` produced a venv without pip (ensurepip missing) → created `.venv` with a separate Python 3.14.9 interpreter instead; `torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, then matplotlib. Install ≈ 50 s. 600 steps ≈ 1.8 min on 4 CPU threads; 3000 steps ≈ 9.4 min.
- `check_sigreg.py` sanity (EP/sample, 256 dirs, 17 knots, N=4000, D=16): N(0,1) **0.0002** · N(0,1)×0.1 **0.387** · N(0,1)×3 **0.509** · aniso dims ×[.1,10] **0.553** · uniform[−1,1] **0.104** · t(3) **0.029** · constant 0 **0.402** · constant 5 **2.99**. The statistic behaves like a Gaussianity test.

Sweep (seed 0, batch 64, V=4, proj_dim 16, emb_dim 128, 40k train subset, affine aug ±10°/±8%/±10%, probe-train 20k, MNIST test 10k). Random-init baseline on the same arch: **0.711**.

| tag | reg | λ | steps | probe emb | probe proj | Δ vs random init | proj std | eff_rank proj | SIGReg/sample | train s |
|---|---|---|---|---|---|---|---|---|---|---|
| none | none | — | 600 | 0.759 | 0.257 | +0.048 | **0.007** | 15.47 | — | 95 |
| vicreg | vicreg | — | 600 | 0.913 | 0.596 | +0.202 | 1.081 | 12.49 | — | 94 |
| sigreg600 | sigreg | 0.02 | 600 | 0.922 | 0.710 | +0.211 | 0.947 | 12.91 | 0.0127 | 122 |
| lamb_low | sigreg | 0.001 | 600 | 0.882 | 0.421 | +0.171 | 0.711 | **2.03** | 0.130 | 108 |
| lamb_high | sigreg | 0.2 | 600 | 0.919 | 0.797 | +0.208 | 0.982 | 15.78 | 0.0052 | 108 |
| **sigreg** | sigreg | 0.02 | 3000 | **0.970** | 0.949 | **+0.259** | 0.974 | 15.89 | 0.0066 | 564 |

(`probe600` = first 600-step SIGReg run with probe-train 10k: 0.9198 — re-running the same config gave 0.9221, so seed/probe-subset noise is ≈ 0.2 pt.)

Observations:
- **Collapse (`--reg none`)**: `inv` 0.069 → 5e-5 within 400 steps; projector std → 0.007 (healthy ≈ 0.95). Probe on `proj` 25.7%, emb probe 75.9% vs 71.1% random init → the backbone stops learning once the projector dies.
- **`eff_rank` is scale-invariant**: on the collapsed run it reads 15.47 — useless when the embedding shrinks to zero. Watch the absolute scale (`proj_std_mean`, `proj_rms`), not rank alone. Add this to the gate reading.
- **λ = 0.001**: std looks fine (0.71) but **eff rank 2.03 / 16** → too-weak SIGReg gives *dimensional* collapse (a few directions carry everything) while mean std stays plausible. Rank is the detector for that failure mode; std is the detector for the total-collapse failure mode. λ is the load-bearing knob.
- **VICReg vs SIGReg at 600 steps**: 91.3% vs 92.2% — second-moment matching is already enough on MNIST; SIGReg's projector is more linearly readable (probe on proj 71.0% vs 59.6%).
- 3000 steps: probe on **proj** 94.9%, on emb 97.0%; eff rank 15.9/16; SIGReg/sample 0.0066.

Gate verdict (`python gate_l0.py`):
- G1 collapse reproduced — **PASS** [none]
- G2 SIGReg ≥ 90% and ≥ +15 pts over random init — **PASS** [lamb_high, probe600, sigreg, sigreg600]
- G3 closed-book explanation — MANUAL, write below.

## G3 — closed-book explanation (write from memory, no notes)

Prompts (answer in ≤ 10 lines total, then check against `math.md`):
1. Why predict in latent space instead of reconstructing pixels?
2. What is the trivial solution of the invariance loss, and why does LeJEPA not need EMA / stop-gradient / a teacher to avoid it?
3. Why is the isotropic Gaussian the target distribution?
4. Write the SIGReg formula and say what the factor N, the 17 knots, and the random directions are each doing.

(answer:)

---

## TODO next (L0 leftovers, then L1)
- [ ] G3 explanation written above.
- [ ] Play one row of the `math.md` §5 table yourself (change one knob, write the prediction before running).
- [ ] L1: I-JEPA masking/EMA by hand (keon/jepa `ijepa.py` CIFAR-10 as reference).
