# tiny-lejepa

A single-file LeJEPA I wrote to learn the math: a small encoder and projector trained on MNIST on a 4-thread CPU, SIGReg implemented from scratch, a collapse ablation, and notes on the derivations.

LeJEPA (Balestriero & LeCun, [arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) is the JEPA that needs no EMA target network, no stop-gradient and no teacher. The only anti-collapse mechanism is a penalty that pushes the projected embeddings toward an isotropic Gaussian (SIGReg). That makes the whole objective small enough to read in one sitting and break on purpose.

![Summary figure](runs/l0.png)

## The objective

With `V` augmented views per image and `z[v,n] = projector(f(x[v,n])) ∈ R^D`:

```
L = (1 − λ) · L_inv + λ · SIGReg(z)
```

- `L_inv = mean over n,v of ‖z[v,n] − z̄[n]‖²`, where `z̄[n]` is the mean over the `V` views. The predictor is hard-wired to "mean of the views" (predictor-free) and both branches get gradients.
- `SIGReg` averages an Epps–Pulley statistic over 256 random unit directions `a`, computed on the scalar projections `u_n = aᵀ z_n`:

```
φ̂(t) = (1/N) Σ_n e^{i t u_n}          empirical characteristic function
φ(t)  = e^{−t²/2}                     characteristic function of N(0, 1)

EP(a)  = N ∫ |φ̂(t) − φ(t)|² e^{−t²/2} dt
       ≈ N Σ_k w_k [ (c̄_k − φ_k)² + s̄_k² ]
```

with 17 knots `t_k` on `[0, 3]`, `w_k` = trapezoid weights (2dt interior, dt at the ends) times the Gaussian window, and `c̄_k, s̄_k` the mean cos/sin over the batch.

The only hyperparameter is λ. Here λ = 0.02, V = 4, D = 16, the defaults of the official minimal example.

## SIGReg, in code

```python
class SIGReg(nn.Module):
    def __init__(self, knots=17, n_proj=256, t_max=3.0):
        super().__init__()
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)
        w[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", w * window)
        self.n_proj = n_proj

    def forward(self, z):                    # z: (V, N, D)
        a = torch.randn(z.size(-1), self.n_proj, device=z.device, dtype=z.dtype)
        a = a / a.norm(p=2, dim=0, keepdim=True)
        x_t = (z @ a).unsqueeze(-1) * self.t  # (V, N, P, K)
        re = x_t.cos().mean(dim=1)
        im = x_t.sin().mean(dim=1)
        err = (re - self.phi).square() + im.square()
        return ((err @ self.weights) * z.size(1)).mean()
```

`math.md` has the derivations (including the gradient of EP and why the target is the isotropic Gaussian) plus a list of knobs to break.

## Setup

- MNIST, 40k of the 60k train images; affine augmentation (rotation ±10°, translation ±8%, scale ±10%); 4 views per image.
- Encoder: 3 conv layers (32/64/64 channels) → 128-d `emb`; 3-layer projector with BatchNorm → 16-d `proj`. SIGReg and the invariance loss act on `proj`; the linear probe reads `emb`.
- AdamW, lr 1e-3 with cosine decay and 5% warmup, wd 0.05, batch 64.
- Probe: ridge regression on frozen features, regularization picked on an internal split; random-init baseline is the same architecture at initialization.

Everything runs on 4 CPU threads. 600 steps take about 1.8 minutes, 3000 steps about 9.4 minutes. No GPU.

## Results

Seed 0, random-init probe baseline 0.711:

| run | reg | λ | steps | probe emb | probe proj | Δ vs init | proj std | eff rank | SIGReg/sample |
|---|---|---|---|---|---|---|---|---|---|
| none | none | — | 600 | 0.759 | 0.257 | +0.048 | 0.007 | 15.47 | — |
| vicreg | vicreg | — | 600 | 0.913 | 0.596 | +0.202 | 1.081 | 12.49 | — |
| sigreg600 | sigreg | 0.02 | 600 | 0.922 | 0.710 | +0.211 | 0.947 | 12.91 | 0.0127 |
| lamb_low | sigreg | 0.001 | 600 | 0.882 | 0.421 | +0.171 | 0.711 | 2.03 | 0.130 |
| lamb_high | sigreg | 0.2 | 600 | 0.919 | 0.797 | +0.208 | 0.982 | 15.78 | 0.0052 |
| sigreg | sigreg | 0.02 | 3000 | 0.970 | 0.949 | +0.259 | 0.974 | 15.89 | 0.0066 |

A repeat of the 600-step SIGReg run (probe-train 10k instead of 20k) gave 0.920, so treat differences under ~0.5 points as noise.

## What the numbers taught me

- **Collapse is a scale failure.** With the invariance loss alone, the projector output shrinks to std 0.007 (healthy is about 0.95) and `L_inv` drops from 0.069 to 5e-5 within a few hundred steps. The effective rank stays at 15.5, because rank is scale-invariant and useless here as a collapse detector. The probe on `proj` falls to 0.257, and the probe on `emb` ends 5 points above random init: once the projector dies, the backbone stops learning.
- **λ too small collapses the rank instead.** At λ = 0.001 the mean std still looks reasonable (0.711) but the effective rank is 2.03 out of 16, so a few directions carry everything. Mean std catches total collapse; effective rank catches dimensional collapse.
- **VICReg is roughly tied on this task.** 0.913 against 0.922 at 600 steps. Second-moment matching is enough on MNIST. SIGReg's projector is more linearly readable (0.710 against 0.596 on `proj`). The Gaussianity argument is about tails and scaling, not about free points on a toy.
- **On a small budget, more steps help a lot.** 600 → 3000 steps: 0.922 → 0.970, and the probe on `proj` reaches 0.949 with rank 15.89/16.

## Files

| file | what |
|---|---|
| `tiny_lejepa.py` | data, encoder, SIGReg, losses, training, probe, diagnostics |
| `math.md` | objective, SIGReg / Epps–Pulley, the gradient, why isotropic Gaussian, things to play with |
| `check_sigreg.py` | sanity check: SIGReg on N(0,1) vs scaled, anisotropic and constant inputs |
| `gate_l0.py` | pass/fail gate for this rung (exit 0) |
| `run_l0.sh` | the six runs in the table |
| `collect.py`, `plot_l0.py` | table over `runs/*/summary.json`, and `runs/l0.png` |
| `LOG.md` | dated lab log with numbers and observations |
| `PLAN.md` | the ladder this is rung 0 of |
| `ANNOUNCE.md` | short thread and blurb drafts |

## Reproduce

```bash
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install matplotlib
.venv/bin/python tiny_lejepa.py --tag demo --steps 600              # SIGReg, λ=.02
.venv/bin/python tiny_lejepa.py --tag none --reg none --steps 600   # collapse
.venv/bin/python tiny_lejepa.py --tag vicreg --reg vicreg --steps 600
bash run_l0.sh && python gate_l0.py
```

Tested with torch 2.15.0+cpu on Python 3.14, 4 CPU threads.

## Limits

- This is the predictor-free LeJEPA variant from the official minimal example: all views are global, no multi-crop, no masking, MNIST only. It is a teaching artifact, not a benchmark entry.
- `L_inv` is view-mean prediction. Adding a learned predictor or I-JEPA-style block masking is rung 1 in `PLAN.md`.
- Absolute accuracy is not the point. The paired random-init baseline and the collapse run are.

## References

- LeJEPA: R. Balestriero, Y. LeCun, arXiv:2511.08544 (2025). Official code and `MINIMAL.md`: https://github.com/galilai-group/lejepa
- I-JEPA: M. Assran et al., arXiv:2301.08243 (2023)
- V-JEPA 2: arXiv:2506.09985 (2025)
- Single-file JEPA reimplementations with tutorials: https://github.com/keon/jepa
