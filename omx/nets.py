"""Black-box baselines, training loop and model loading."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .lagrangian import DeLaN, joint_features
from .sim import ROOT

WEIGHT_DIR = Path(os.environ.get("OMX_WEIGHTS", ROOT / "weights"))


class BlackBox(nn.Module):
    """Plain MLP with no physics.

    kind = "forward":  (cos q, sin q, qd, tau) -> qdd
    kind = "inverse":  (cos q, sin q, qd, qdd) -> tau
    Inputs and outputs are standardised with the training-set statistics.
    """

    def __init__(self, kind: str, stats: dict, n=4, width=128, depth=3):
        super().__init__()
        assert kind in ("forward", "inverse")
        self.kind = kind
        for k in ("qd", "tau", "qdd"):
            self.register_buffer(f"s_{k}", torch.as_tensor(stats[k], dtype=torch.get_default_dtype()))
        layers, d = [], 4 * n
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, n))
        self.net = nn.Sequential(*layers)

    def _x(self, q, qd, third, scale):
        return torch.cat([joint_features(q), qd / self.s_qd, third / scale], dim=-1)

    def forward_dyn(self, q, qd, tau):
        assert self.kind == "forward"
        return self.net(self._x(q, qd, tau, self.s_tau)) * self.s_qdd

    def inverse(self, q, qd, qdd):
        assert self.kind == "inverse"
        return self.net(self._x(q, qd, qdd, self.s_qdd)) * self.s_tau


class BlackBoxPair:
    """Forward and inverse black-box networks behind the same interface as the
    Lagrangian models (which give both directions from one set of parameters)."""

    def __init__(self, fwd: BlackBox, inv: BlackBox):
        self.fwd, self.inv = fwd.eval(), inv.eval()

    def forward_dyn(self, q, qd, tau):
        return self.fwd.forward_dyn(q, qd, tau)

    def inverse(self, q, qd, qdd):
        return self.inv.inverse(q, qd, qdd)


# ------------------------------------------------------------------------------
def data_stats(d: dict) -> dict:
    """Per-joint standard deviations used for standardisation and loss weights."""
    return {k: d[k].std(0).tolist() for k in ("qd", "tau", "qdd")}


def loss_fn(model, batch, stats):
    """Standardised squared error. DeLaN is trained on both directions at once
    (inverse-dynamics torque and forward-dynamics acceleration); each black-box
    network on its own direction."""
    q, qd, tau, qdd = batch
    s_tau = torch.as_tensor(stats["tau"], dtype=q.dtype)
    s_qdd = torch.as_tensor(stats["qdd"], dtype=q.dtype)
    if isinstance(model, DeLaN):
        M, b = model.terms(q, qd)
        f = model.friction(qd)
        tau_hat = torch.einsum("bij,bj->bi", M, qdd) + b + f
        qdd_hat = torch.linalg.solve(M, (tau - b - f).unsqueeze(-1)).squeeze(-1)
        l_inv = (((tau_hat - tau) / s_tau) ** 2).mean()
        l_fwd = (((qdd_hat - qdd) / s_qdd) ** 2).mean()
        return l_inv + l_fwd
    if model.kind == "forward":
        return (((model.forward_dyn(q, qd, tau) - qdd) / s_qdd) ** 2).mean()
    return (((model.inverse(q, qd, qdd) - tau) / s_tau) ** 2).mean()


def to_tensors(d: dict):
    return tuple(torch.as_tensor(d[k], dtype=torch.get_default_dtype()) for k in ("q", "qd", "tau", "qdd"))


def train_model(model, train, val, stats, steps=6000, batch=256, lr=2e-3, seed=0,
                eval_every=200, log=None):
    """Adam with cosine learning-rate decay; keeps the weights with the lowest
    validation loss (checked every `eval_every` steps)."""
    gen = torch.Generator().manual_seed(seed)
    tr, va = to_tensors(train), to_tensors(val)
    n = tr[0].shape[0]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.01)
    best, best_state, history = float("inf"), None, []
    for step in range(1, steps + 1):
        model.train()
        idx = torch.randint(0, n, (min(batch, n),), generator=gen)
        loss = loss_fn(model, tuple(x[idx] for x in tr), stats)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                v = float(np.mean([float(loss_fn(model, tuple(x[i:i + 2048] for x in va), stats))
                                   for i in range(0, va[0].shape[0], 2048)]))
            history.append((step, float(loss.detach()), v))
            if v < best:
                best, best_state = v, copy.deepcopy(model.state_dict())
            if log:
                log(f"  step {step:5d}  train {float(loss):.5f}  val {v:.5f}")
    model.load_state_dict(best_state)
    model.eval()
    return best, history


# ------------------------------------------------------------------------------
def run_name(kind: str, n_traj: int, seed: int) -> str:
    return f"{kind}_n{n_traj:02d}_s{seed}"


def save_model(model, name: str, meta: dict):
    WEIGHT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), WEIGHT_DIR / f"{name}.pt")
    (WEIGHT_DIR / f"{name}.json").write_text(json.dumps(meta, indent=1))


def load_model(kind: str, n_traj: int = 50, seed: int = 0):
    """kind in {"delan", "mlp_forward", "mlp_inverse", "mlps_forward", "mlps_inverse"}.
    "mlps" is the small, parameter-matched MLP."""
    name = run_name(kind, n_traj, seed)
    meta = json.loads((WEIGHT_DIR / f"{name}.json").read_text())
    if kind == "delan":
        model = DeLaN(m_scale=meta["m_scale"], v_scale=meta["v_scale"])
    else:
        model = BlackBox(kind.split("_")[1], meta["stats"],
                         width=meta.get("width", 128), depth=meta.get("depth", 3))
    model.load_state_dict(torch.load(WEIGHT_DIR / f"{name}.pt"))
    return model.eval()


def load_blackbox(n_traj: int = 50, seed: int = 0, small: bool = False) -> BlackBoxPair:
    p = "mlps" if small else "mlp"
    return BlackBoxPair(load_model(f"{p}_forward", n_traj, seed), load_model(f"{p}_inverse", n_traj, seed))
