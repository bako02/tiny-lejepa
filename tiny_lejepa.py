#!/usr/bin/env python3
"""tiny_lejepa.py -- a tiny, single-file LeJEPA on MNIST for CPU and math play.

LeJEPA (Balestriero & LeCun, arXiv:2511.08544) keeps the JEPA objective and replaces
the usual anti-collapse heuristics (EMA teacher, stop-gradient, schedules) with one
distribution-matching term on the projector embeddings:

    L = (1 - lamb) * inv  +  lamb * SIGReg(proj)

    inv    = mean_{v,n} || z[v,n] - mean_v z[v,n] ||^2            # predictor-free invariance
    SIGReg = mean_{v,a}  EP( { a^T z[v,n] }_n )                   # a ~ uniform on S^{D-1}
    EP(u)  = N * int |phi_hat_u(t) - phi(t)|^2 * e^{-t^2/2} dt,   phi(t) = e^{-t^2/2}
             phi_hat_u(t) = (1/N) sum_n e^{i t u_n}               # empirical char. function

No stop-gradient, no teacher, no EMA.  `--reg {sigreg,vicreg,none}` lets you ablate.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# ----------------------------------------------------------------------------- data
def make_transforms():
    mean, std = (0.1307,), (0.3081,)
    aug = transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    clean = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return aug, clean


class Views(Dataset):
    """Return V independently augmented views (V,1,28,28) of the same image."""

    def __init__(self, base, aug, V):
        self.base, self.aug, self.V = base, aug, V

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        img, y = self.base[i]
        if self.V == 1:
            return self.aug(img), y
        return torch.stack([self.aug(img) for _ in range(self.V)]), y


# ---------------------------------------------------------------------------- model
class Encoder(nn.Module):
    """emb = backbone output (what the linear probe reads), proj = projector output
    (what SIGReg and the invariance loss act on), exactly like the LeJEPA minimal example."""

    def __init__(self, emb_dim=128, proj_dim=16):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 32, 5, stride=2, padding=2), nn.BatchNorm2d(32), nn.ReLU(inplace=True),  # 14x14
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),  # 7x7
            nn.Conv2d(64, 64, 3, stride=1, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),  # 7x7
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
        )
        self.projector = nn.Sequential(
            nn.Linear(emb_dim, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, proj_dim),
        )

    def forward(self, x):
        e = self.backbone(x)
        return e, self.projector(e)


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization = Epps-Pulley test on random 1D
    projections, integrated on [0, 3] with a Gaussian window (official minimal code,
    made device-agnostic). Input z: (V, N, D)."""

    def __init__(self, knots=17, n_proj=256, t_max=3.0):
        super().__init__()
        t = torch.linspace(0.0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), 2 * dt)  # trapezoid on [-t_max, t_max], by symmetry
        w[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)  # char. fn. of N(0, 1)
        self.register_buffer("weights", w * window)
        self.n_proj = n_proj

    def forward(self, z):
        d = z.size(-1)
        a = torch.randn(d, self.n_proj, device=z.device, dtype=z.dtype)
        a = a / a.norm(p=2, dim=0, keepdim=True)
        x_t = (z @ a).unsqueeze(-1) * self.t  # (V, N, P, K)
        re = x_t.cos().mean(dim=1)  # empirical char. fn., real part
        im = x_t.sin().mean(dim=1)
        err = (re - self.phi).square() + im.square()  # |phi_hat - phi|^2 per (v, a, t)
        return ((err @ self.weights) * z.size(1)).mean()


# ---------------------------------------------------------------------------- losses
def invariance(z):
    """z: (N, V, D) -> mean squared distance of each view to the per-sample view mean."""
    return (z - z.mean(dim=1, keepdim=True)).square().mean()


def vicreg_terms(z):
    """z: (V, N, D) -> VICReg variance + covariance terms (second-moment matching only)."""
    std = (z.var(dim=1, unbiased=False) + 1e-4).sqrt()
    var = F.relu(1.0 - std).mean()
    zc = z - z.mean(dim=1, keepdim=True)
    cov = torch.einsum("vnd,vne->vde", zc, zc) / (z.size(1) - 1)
    off = cov - torch.diag_embed(cov.diagonal(dim1=-2, dim2=-1))
    cov = off.pow(2).sum(dim=(-1, -2)).div(z.size(-1)).mean()
    return var, cov


# ----------------------------------------------------------------------- diagnostics
@torch.no_grad()
def eff_rank(x):
    """Effective rank of the centered spectrum: exp(entropy(singular values^2))."""
    x = x.reshape(-1, x.size(-1)).float()
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    p = s.square()
    tot = p.sum()
    if tot <= 0:
        return 1.0
    p = p / tot
    p = p[p > 0]
    return float(torch.exp(-(p * p.log()).sum()))


@torch.no_grad()
def sigreg_curve(sigreg, z, seed=1234):
    """Per-knot mean squared error of the empirical char. fn. vs N(0,1), fixed directions.
    Returns (re_err, im_err) lists of length K so you can see WHERE the mismatch lives."""
    g = torch.Generator().manual_seed(seed)
    d = z.size(-1)
    a = torch.randn(d, sigreg.n_proj, generator=g)
    a = a / a.norm(p=2, dim=0, keepdim=True)
    x_t = (z @ a).unsqueeze(-1) * sigreg.t
    re = x_t.cos().mean(dim=1)  # (V,P,K)
    im = x_t.sin().mean(dim=1)
    e_re = (re - sigreg.phi).square().mean(dim=(0, 1))
    e_im = im.square().mean(dim=(0, 1))
    return [round(float(v), 6) for v in e_re], [round(float(v), 6) for v in e_im]


@torch.no_grad()
def ridge_fit(X, y, lam, n_classes=10):
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    Y = F.one_hot(y, n_classes).float()
    ym = Y.mean(dim=0, keepdim=True)
    Yc = Y - ym
    scale = float(Xc.square().mean()) or 1.0
    W = torch.linalg.solve(
        Xc.T @ Xc + (lam * scale) * torch.eye(Xc.size(1)), Xc.T @ Yc
    )
    return mu, ym, W


@torch.no_grad()
def ridge_acc(model, X, y):
    mu, ym, W = model
    return float(((X - mu) @ W + ym).argmax(dim=1).eq(y).float().mean())


def linear_probe(tr_X, tr_y, te_X, te_y, seed=0, n_classes=10):
    """Ridge linear probe; lambda picked on an internal validation split."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(tr_X), generator=g)
    n_val = max(1000, len(tr_X) // 6)
    vi, ti = perm[:n_val], perm[n_val:]
    best_lam, best_val = 1e-2, -1.0
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        m = ridge_fit(tr_X[ti], tr_y[ti], lam, n_classes)
        v = ridge_acc(m, tr_X[vi], tr_y[vi])
        if v > best_val:
            best_lam, best_val = lam, v
    m = ridge_fit(tr_X, tr_y, best_lam, n_classes)
    return {
        "test_acc": ridge_acc(m, te_X, te_y),
        "train_acc": ridge_acc(m, tr_X, tr_y),
        "lam": best_lam,
    }


@torch.no_grad()
def extract(net, loader):
    net.eval()
    E, P, Y = [], [], []
    for x, y in loader:
        e, p = net(x)
        E.append(e)
        P.append(p)
        Y.append(y)
    return torch.cat(E), torch.cat(P), torch.cat(Y)


def summarize_rep(E, P, tag):
    """Collapse diagnostics for one representation matrix.
    NB: eff_rank is scale-invariant, so read it together with the ABSOLUTE scale
    (proj_std_mean / proj_rms): a collapsing projector shrinks its output to ~0
    and its spectral rank stays meaningless. Collapsed is flagged when std < 0.05
    (healthy LeJEPA projector sits near std 1, the N(0,1) target)."""
    d = P.size(1)
    std = P.std(dim=0, unbiased=False)
    Pc = P - P.mean(dim=0, keepdim=True)
    cov = (Pc.T @ Pc) / (len(P) - 1)
    off = cov - torch.diag(cov.diagonal())
    return {
        f"{tag}_eff_rank_emb": round(eff_rank(E), 2),
        f"{tag}_eff_rank_proj": round(eff_rank(P), 2),
        f"{tag}_proj_std_mean": round(float(std.mean()), 4),
        f"{tag}_proj_std_min": round(float(std.min()), 4),
        f"{tag}_proj_rms": round(float(P.pow(2).mean().sqrt()), 4),
        f"{tag}_proj_offdiag_rms": round(float(off.pow(2).mean().sqrt()), 4),
        f"{tag}_collapsed": bool(float(std.mean()) < 0.05),
    }


# ----------------------------------------------------------------------------- train
def get_args():
    p = argparse.ArgumentParser(description="tiny LeJEPA on MNIST (CPU)")
    p.add_argument("--tag", default="run")
    p.add_argument("--reg", choices=["sigreg", "vicreg", "none"], default="sigreg")
    p.add_argument("--lamb", type=float, default=0.02, help="SIGReg weight in LeJEPA loss")
    p.add_argument("--vicreg-var", type=float, default=1.0)
    p.add_argument("--vicreg-cov", type=float, default=0.04)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--train-subset", type=int, default=40000, help="0 = all 60k")
    p.add_argument("--probe-train", type=int, default=20000, help="clean train images for the probe")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--emb-dim", type=int, default=128)
    p.add_argument("--proj-dim", type=int, default=16)
    p.add_argument("--knots", type=int, default=17)
    p.add_argument("--n-proj", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--out", default="runs")
    p.add_argument("--data", default="data")
    p.add_argument("--no-probe-baseline", action="store_true")
    return p.parse_args()


def main():
    args = get_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out_dir = os.path.join(args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    aug, clean = make_transforms()
    base = datasets.MNIST(args.data, train=True, download=True)
    n_tr = len(base) if args.train_subset <= 0 else min(args.train_subset, len(base))
    g = torch.Generator().manual_seed(args.seed)
    tr_idx = torch.randperm(len(base), generator=g)[:n_tr].tolist()
    train_ds = Subset(Views(base, aug, args.views), tr_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    steps_per_epoch = len(train_loader)

    test_base = datasets.MNIST(args.data, train=False, download=True)
    test_ds = Views(test_base, clean, 1)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False, num_workers=1)

    probe_base = datasets.MNIST(args.data, train=True, download=True)
    probe_idx = tr_idx[: min(args.probe_train, len(tr_idx))]
    probe_loader = DataLoader(Subset(Views(probe_base, clean, 1), probe_idx), batch_size=1000)

    net = Encoder(args.emb_dim, args.proj_dim)
    sigreg = SIGReg(knots=args.knots, n_proj=args.n_proj)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = max(1, int(0.05 * args.steps))

    def lr_at(step):
        if step < warm:
            return step / warm
        prog = (step - warm) / max(1, args.steps - warm)
        return 0.05 + 0.95 * 0.5 * (1 + torch.cos(torch.tensor(3.141592653589793 * prog)).item())

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    mf = open(metrics_path, "w")
    t0 = time.time()
    step = 0
    running = {"loss": 0.0, "inv": 0.0, "reg": 0.0, "n": 0}
    while step < args.steps:
        for views, _y in train_loader:
            if step >= args.steps:
                break
            lr = args.lr * lr_at(step)
            for gparam in opt.param_groups:
                gparam["lr"] = lr

            B, V = views.shape[:2]
            x = views.flatten(0, 1)  # (B*V, 1, 28, 28)
            emb, proj = net(x)
            emb = emb.view(B, V, -1)
            z = proj.view(B, V, -1)  # (B, V, D)
            inv = invariance(z)

            if args.reg == "sigreg":
                s = sigreg(z.transpose(0, 1))  # (V, B, D)
                loss = (1 - args.lamb) * inv + args.lamb * s
                reg_val = float(s.detach())
            elif args.reg == "vicreg":
                var, cov = vicreg_terms(z.transpose(0, 1))
                loss = inv + args.vicreg_var * var + args.vicreg_cov * cov
                reg_val = float((args.vicreg_var * var + args.vicreg_cov * cov).detach())
            else:
                loss = inv
                reg_val = 0.0

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.reg == "none":
                # keep the backbone from silently doing nothing: nothing else to do, just step
                pass
            opt.step()

            running["loss"] += float(loss.detach())
            running["inv"] += float(inv.detach())
            running["reg"] += reg_val
            running["n"] += 1

            if step % args.log_every == 0 or step == args.steps - 1:
                with torch.no_grad():
                    rec = {
                        "step": step,
                        "lr": round(lr, 6),
                        "loss": round(running["loss"] / running["n"], 5),
                        "inv": round(running["inv"] / running["n"], 5),
                        "reg": round(running["reg"] / running["n"], 5),
                        "eff_rank_proj": round(eff_rank(z.reshape(-1, z.size(-1))), 2),
                        "proj_std_mean": round(float(z.std(dim=(0, 1)).mean()), 4),
                        "sec": round(time.time() - t0, 1),
                    }
                running = {"loss": 0.0, "inv": 0.0, "reg": 0.0, "n": 0}
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                print(json.dumps(rec), flush=True)
            step += 1
    mf.close()
    train_sec = time.time() - t0

    # ---------------------------------------------------------------- evaluation
    E_te, P_te, y_te = extract(net, test_loader)
    E_tr, P_tr, y_tr = extract(net, probe_loader)
    p_emb = linear_probe(E_tr, y_tr, E_te, y_te, seed=args.seed)
    p_prj = linear_probe(P_tr, y_tr, P_te, y_te, seed=args.seed)

    # final full-batch SIGReg value + per-knot error curve on test projections
    with torch.no_grad():
        z_te = P_te.unsqueeze(0)  # (1, N, D) treated as one view
        sig_val = float(sigreg(z_te)) if args.reg == "sigreg" else None
        curve_re, curve_im = sigreg_curve(sigreg, z_te)

    summary = {
        "tag": args.tag,
        "args": vars(args),
        "train_wall_sec": round(train_sec, 1),
        "steps_per_epoch": steps_per_epoch,
        "final": {
            "probe_emb_test_acc": round(p_emb["test_acc"], 4),
            "probe_emb_train_acc": round(p_emb["train_acc"], 4),
            "probe_emb_lam": p_emb["lam"],
            "probe_proj_test_acc": round(p_prj["test_acc"], 4),
            # per-sample statistic: the raw value scales with N, so divide by the 10k test set
            "sigreg_test_per_sample": None if sig_val is None else round(sig_val / len(P_te), 5),
        },
        **summarize_rep(E_te, P_te, "test"),
        "sigreg_curve": {
            "t": [round(float(v), 4) for v in sigreg.t],
            "re_err": curve_re,
            "im_err": curve_im,
        },
    }

    if not args.no_probe_baseline:
        # same architecture at random init -> what a linear probe gets with no training
        torch.manual_seed(args.seed + 1000)
        ref = Encoder(args.emb_dim, args.proj_dim)
        E_r, P_r, y_r = extract(ref, probe_loader)
        E_rte, P_rte, y_rte = extract(ref, test_loader)
        pb = linear_probe(E_r, y_r, E_rte, y_rte, seed=args.seed)
        summary["baseline_random_init"] = {
            "probe_emb_test_acc": round(pb["test_acc"], 4),
            "probe_proj_test_acc": round(
                linear_probe(P_r, y_r, P_rte, y_rte, seed=args.seed)["test_acc"], 4
            ),
            **summarize_rep(E_rte, P_rte, "test_random"),
        }

    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(net.state_dict(), os.path.join(out_dir, "encoder.pt"))
    print("\nSUMMARY " + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
