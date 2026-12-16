# JEPA from scratch — mastery ladder (started 2026-12-16)

## Reality check
- Local machine: 2-core laptop CPU, no GPU — CPU toy scale only. No foundation-scale JEPA on this box, ever.
- Free-tier Kaggle/Colab GPUs cover larger runs; no rented GPU at this stage.
- Field state (Dec 2026): I-JEPA (2023) → V-JEPA / V-JEPA 2 (2025) → LeJEPA (Nov 2025: SIGReg, single λ, no teacher-student/EMA/stop-grad, ~130-line minimal example, 79% IN-1k linear probe with ViT-H/14) → V-JEPA 2.1 (Mar 2026, dense video features). The Dec 13 2026 "I solved JEPA" viral claim (ZJU, Junhan Sun) points to preprints SADL + INTACT (robot control); no released code/weights at claim time → treat as unverified, don't anchor the curriculum on it.
- Start with LeJEPA (SIGReg), not V-JEPA 2.1. The whole objective fits on one screen — that is the point.

## Mastery rules
1. One level = one artifact + one machine-checkable gate. No gate → no advance.
2. Gate fails → corrective loop is fixed per level (re-read X, re-derive Y, debug Z, retry). Log every attempt.
3. Mastery = gate script passes AND a closed-book 5-line explanation written without notes.
4. Time-box 1 week per level. Blown twice → shrink the level, never the gate.
5. Keep everything here: code, `LOG.md` (date, attempts, gate result, what was hard).

## L0 — Collapse & SIGReg on toy data (local CPU, 3–5 days)
Built here: `tiny_lejepa.py` (single file: conv encoder + projector, SIGReg, `--reg {sigreg,vicreg,none}`, λ, views, probe, collapse diagnostics), `math.md` (derivations + playground list), `run_l0.sh` (the sweep). Venv: `.venv` (torch CPU). Data: MNIST in `data/`.
Experiments: (a) predictive loss only (`--reg none`) → induce collapse; check `eff_rank_proj`, `probe_proj_test_acc`, `probe_emb_test_acc` vs the random-init baseline stored in each `summary.json`. (b) SIGReg on → collapse gone. (c) VICReg and λ sweep for contrast.
Gate:
- collapse reproduced numerically (`--reg none`: `proj_std_mean` → ~0.01 vs ~0.95 healthy, inv → ~1e-4, probe on proj far below the random-init proj baseline; probe on emb no better than the random-init emb baseline). NB `eff_rank` is scale-invariant — read it with the absolute std, not alone;
- SIGReg run: linear probe on emb ≥ 90% MNIST test AND ≥ 15 pts above the random-init baseline;
- closed-book explanation (write from memory): why latent prediction instead of pixel reconstruction, why collapse, why isotropic Gaussian embeddings minimize downstream risk, why SIGReg = Epps–Pulley on random projections with 17 knots.
Materials: `math.md` + LeJEPA paper §2–5; official minimal example (galilai-group/lejepa MINIMAL.md).

## L1 — I-JEPA by hand (local CPU or Kaggle, 1 week)
Implement I-JEPA from the paper spec: 4 target blocks, context blocks, EMA target encoder, predictor; ViT-tiny on CIFAR-10.
Gate: linear probe beats random-init encoder by a wide margin; latent-space mask visualizations; ablation no-EMA → collapse.
Materials: Assran et al. 2023 (arXiv 2301.08243); keon/jepa `ijepa.py` (165 LOC) only AFTER your own first version runs.

## L2 — LeJEPA on a real dataset (Kaggle T4, 1 week)
Port MINIMAL.md to CIFAR-10 / Imagenette with ViT-s/8 (or ResNet-18). Sweep λ ∈ {1e-3, 1e-2, 1e-1}.
Gate: linear probe clearly > random-init baseline; embedding isotropy check; training loss ranks the λ runs in the same order as probe accuracy (informative loss → pick λ by loss, not labels).

## L3 — Action-conditioned world model (Kaggle, 1–2 weeks)
V-JEPA 2-AC style (or LeWorldModel) on synthetic moving digits / 2D Push-T-like task. Predict latent next state from (state, action chunk).
Gate: goal-conditioned planning evaluated — CEM search vs direct action head on success rate + latency; compare direction with INTACT's reported 1480 ms → 3.9–4.8 ms on your toy.

## L4 — Own question
One open question, 2-page report with numbers. Candidates: does SADL fix the L2 collapse cases? Does SIGReg still hold at tiny batch? Where does position information live in the L3 latent? Publish code.

## Free-GPU notes
Kaggle: Settings → GPU T4 x2, ~30 h/week, datasets persist. Colab: free T4, session caps. Don't rent Vast before L3.
