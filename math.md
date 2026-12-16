# The math behind `tiny_lejepa.py`

Reference: LeJEPA — *Provable and Scalable Self-Supervised Learning Without the Heuristics*,
Balestriero & LeCun, arXiv:2511.08544 (code: `galilai-group/lejepa`).
This note is the 1-page version you should be able to reproduce from memory by the end of L0.

## 1. Two axioms

A JEPA never reconstructs pixels. An encoder `f_θ` maps an input to an embedding `e`, and
prediction happens in embedding space. Two requirements:

1. **Predictability** — views of the same thing (or consecutive frames) must map to embeddings
   that are predictable from each other.
2. **Non-degeneracy** — the encoder must not collapse (constant / low-rank embeddings), because
   a constant encoder makes prediction trivially perfect.

Classic JEPAs (I-JEPA, V-JEPA) buy (2) with heuristics: EMA teacher encoder, stop-gradient,
schedules. LeJEPA replaces all of them with a single distribution-matching term.

## 2. The loss in `tiny_lejepa.py`

`V` augmented views per image; `z[v,n] ∈ R^D` = **projector** output for view `v` of sample `n`
(the backbone output `emb` is what the probe reads, like the official example).

**Invariance (predictor-free prediction).** With `z̄_n = (1/V) Σ_v z_{n,v}`:

```
L_inv = (1/(V·N)) Σ_{n,v} ‖ z_{n,v} − z̄_n ‖²
```

- `V = 2` → `L_inv = ¼ ‖z_{n,1} − z_{n,2}‖²`.
- Any constant encoder gives `L_inv = 0`. That is the collapse shortcut.
- "Predictor-free": the predictor is hard-wired to "mean of the other views"; there is no
  predictor MLP, no target network, and **no stop-gradient** — both branches get gradients.

**Total loss** (one hyperparameter λ):

```
L = (1 − λ) · L_inv + λ · SIGReg( {z} )
```

## 3. SIGReg = sketched Epps–Pulley test

Target distribution: `N(0, I_D)`.

Draw `|A|` random unit directions `a ∈ S^{D−1}` (Gaussian, then normalize). For each one,
project `u_n = aᵀ z_n` (a scalar per sample) and compute the **Epps–Pulley** statistic:

```
φ̂_a(t) = (1/N) Σ_n e^{i t u_n}             empirical characteristic function
φ(t)   = e^{−t²/2}                          characteristic function of N(0, 1)

EP(a)  = N ∫_R | φ̂_a(t) − φ(t) |² · e^{−t²/2} dt

SIGReg = (1/|A|) Σ_{a∈A} EP(a)              (then mean over views too)
```

Why this construction:

- **Cramér–Wold:** `aᵀZ ~ N(0,1)` for *every* unit `a` ⟺ `Z ~ N(0, I_D)`. A finite random set
  `A` (256 directions) sketches that test — that's the "S".
- **Characteristic function, not moments:** a finite set of moments does not identify a
  distribution (paper Thm 3); the CF does. The CF is bounded (`|φ̂| ≤ 1`) with bounded
  gradients (Thm 4: `|∂EP/∂z_i| ≤ 4σ²/N`), unlike moments that explode on heavy tails.
- **Weight `e^{−t²/2}`:** matches the Gaussian scale, smooths the integral, kills the tail —
  t is truncated at 3 where the window is already 0.011.
- **The factor N:** EP is `N ×` the integrated squared CF error, so (i) under H0 the statistic
  stays O(1) as N grows, and (ii) the N cancels the `1/N` in the sample mean, so the gradient
  on each sample is O(1), independent of batch size. Finite-sample bias is `O(1/N)`
  (Thm 6: `E[EP̂_N] = EP_∞ + (1/N) ∫ w (1−|φ|²) dt`).

### Discretization (what the code actually computes)

`t_k = linspace(0, 3, 17)`, `dt = 3/16`; trapezoid on `[0,3]` doubled by even symmetry
(`w_k = 2dt`, ends `dt`), times the window `e^{−t_k²/2}`:

```
EP̂(a) = N Σ_k w_k [ (c̄_k − φ_k)² + s̄_k² ]
c̄_k = (1/N) Σ_n cos(t_k u_n),  s̄_k = (1/N) Σ_n sin(t_k u_n),  φ_k = e^{−t_k²/2}
```

That is exactly `err = (cos.mean − phi)² + sin.mean²; (err @ weights) * N`. With 17 knots the
quadrature error is tiny for smooth CFs — `--knots`/`--n-proj` let you break it on purpose.

### Gradient (derive this yourself once)

With `u_n = aᵀ z_n`:

```
∂EP/∂u_n = 2 Σ_k w_k t_k [ s̄_k cos(t_k u_n) − (c̄_k − φ_k) sin(t_k u_n) ]
∂EP/∂z_n = (∂EP/∂u_n) · a
```

So the gradient pushed back into `z_n` is a bounded weighted sum of the random unit directions
`a` — no matrix inverse, no second-moment estimation; cost is linear in `N`, `D`, `|A|`, `K`.

## 4. Why an isotropic Gaussian is the "right" embedding distribution

- **Whitening half (linear probe).** With a fixed total variance (scalar covariance constraint),
  the OLS/ridge probe's bias–variance is worst when `Cov(z)` is anisotropic (a few eigenvalues
  carry all the variance → target directions along small-eigenvalue axes are badly estimated).
  Equal eigenvalues is optimal; that forces `Cov(z) ∝ I`.
- **Gaussian half (non-linear structure).** Among distributions with that covariance, the
  isotropic Gaussian minimizes the integrated squared bias of kernel/kNN regression over query
  points (paper Thm 1; the "least structure" distribution = max entropy at fixed covariance).
- Together: isotropic Gaussian = unique minimizer of downstream prediction risk in the paper's
  analysis (bias, within the fixed-covariance class).
- Note what SIGReg does **not** do: it does not care which embedding carries which factor, and
  it does not maximize mutual information between views — that is `L_inv`'s job. Distribution
  matching only forbids degenerate shortcuts.

Compare **VICReg** (`--reg vicreg`): variance term `relu(1 − std_d)` + off-diagonal covariance
penalty only pins the *second* moments (diag = 1, off-diag = 0); SIGReg pins the *whole*
distribution. Whether the difference matters on MNIST is an experiment, not a theorem.

## 5. Things to play with (predict first, then run)

| knob | command | prediction |
|---|---|---|
| no regularizer | `--reg none --steps 600` | `L_inv → 0`; projector **scale** collapses (std 0.007 vs 0.95) while `eff_rank` stays ~15 because it is scale-free; probe on `proj` 26%, emb probe ≈ random init + 5 pts |
| λ small | `--lamb 0.001` | std looks fine (0.71) but **eff rank 2/16** → dimensional collapse; probe 88% |
| λ default | `--lamb 0.02` | 92.2% @ 600 steps, 97.0% @ 3000; std 0.95–0.97, rank 12.9 → 15.9 |
| λ large | `--lamb 0.2` | 91.9% @ 600 steps; rank 15.8, `L_inv` stays higher — distribution fit dominates |
| VICReg | `--reg vicreg` | no collapse, 91.3% @ 600 steps; probe on `proj` lower than SIGReg (59.6% vs 71.0%) |
| few knots / dirs | `--knots 5 --n-proj 8` | noisy EP estimate, noisier gradients |
| 2 views | `--views 2` | `L_inv = ¼‖z1−z2‖²`; less signal, maybe lower acc |
| tiny D | `--proj-dim 2` | 2D embedding can be plotted; SIGReg is just a 2D Gaussianity test |
| no projector | edit `Encoder` so `proj = emb` | still works? SIGReg then acts on the probe feature directly |
| seeds | `--seed 1,2,3` | spread of probe acc tells you what a "difference" means |

`runs/<tag>/summary.json` contains `sigreg_curve.re_err` / `im_err` per knot: low-t error =
variance/scale mismatch, high-t error = shape (tails/skew). `metrics.jsonl` has loss components,
`eff_rank_proj`, `proj_std_mean` every 100 steps. `runs/<tag>/encoder.pt` is the trained model.


## 6. Measured on this box (2026-12-16, seed 0, MNIST)

Full table in `LOG.md`; figure `runs/l0.png`; raw numbers `runs/*/summary.json`.
Headlines: random-init probe baseline **0.711** → SIGReg 600 steps **0.922**, 3000 steps **0.970**
(proj probe 0.949, eff rank 15.9/16). `--reg none` collapses the projector scale to 0.007
(probe on proj 26%). λ = 0.001 collapses the rank to 2/16 while std still looks reasonable.
VICReg @600 = 0.913 (≈ SIGReg on probe, lower on proj). Seed/probe noise ≈ 0.2 pt.

## 7. Caveats

- This is the **predictor-free** LeJEPA variant of the official minimal example (MNIST / ViT-s
  + ImageNette): views are all "global", the prediction loss is against the view mean. The
  full recipe also does DINO-style multi-crop global/local views — not needed at this scale.
- Augmentation = random affine (rotation ±10°, shift ±8%, scale ±10%). Stronger augmentation
  raises the invariance target and makes collapse more tempting (λ gets more load).
- Absolute MNIST accuracy is not the point; deltas against the random-init probe and the
  collapse run are.
