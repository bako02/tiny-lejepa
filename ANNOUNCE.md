# Announcement drafts

## X thread (each post ≤ 280 chars)

1. I trained a tiny LeJEPA on MNIST with no GPU: 9.4 minutes on 4 CPU threads. 97.0% linear probe vs 71.1% random init. Code, derivations and all the numbers: github.com/bako02/tiny-lejepa

2. LeJEPA drops the EMA teacher, stop-gradient and schedules. Loss = (1−λ)·invariance + λ·SIGReg, where SIGReg fits the projected embeddings to N(0,I) with an Epps–Pulley test on 256 random 1D projections. One knob: λ.

3. The demo worth seeing is collapse. Invariance loss alone: the projector shrinks to std 0.007 in under 300 steps, probe on proj drops to 26%, and the backbone stops learning (emb probe ends at random init + 5 pts).

4. Gotcha from the runs: effective rank is scale-invariant. The collapsed run reads 15.5/16. Watch absolute std for total collapse. And λ=0.001 leaves std at 0.71 while the rank collapses to 2/16: dimensional collapse.

5. VICReg at the same budget: 91.3% vs 92.2% for SIGReg at 600 steps. On MNIST the second moment is enough. SIGReg's projector is more linearly readable (71.0% vs 59.6%).

6. 3000 steps: 97.0% probe, proj probe 94.9%, effective rank 15.9/16. Whole method in one file, SIGReg in ~15 lines.

7. Repo includes math.md: the objective, EP statistic, its gradient, why isotropic Gaussian, plus a list of knobs to break. Corrections welcome.

## Short blurb (Hugging Face / Reddit / forum)

A tiny, CPU-only reproduction of LeJEPA on MNIST, written to understand the math: SIGReg from scratch (Epps–Pulley on 256 random projections, 17 knots), a collapse ablation, a λ sweep, and a VICReg comparison. Random-init linear probe 0.711 → 0.970 after 3000 steps (9.4 min on 4 CPU threads). The interesting part is what collapse looks like numerically: the projector's std drops to 0.007 while the effective rank stays at 15.5 (rank is scale-invariant), and λ=0.001 collapses the rank to 2/16 with std still at 0.71. Code, derivations and numbers: https://github.com/bako02/tiny-lejepa
