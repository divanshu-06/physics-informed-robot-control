"""Model registry, rollouts and error metrics shared by the evaluation scripts."""
from __future__ import annotations

import numpy as np
import torch

from .lagrangian import AnalyticalArm
from .nets import load_blackbox, load_model
from .sim import N_SUB, SIM_DT, Arm


def get_models(arm: Arm, n_traj: int = 50, seed: int = 0, learned_only: bool = False):
    """name -> object with forward_dyn(q, qd, tau) and inverse(q, qd, qdd)."""
    models = {}
    if not learned_only:
        models["Analytical (URDF)"] = AnalyticalArm(arm.m, use_armature=False, use_friction=False).eval()
        models["Analytical (full)"] = AnalyticalArm(arm.m).eval()
    models["Black-box MLP"] = load_blackbox(n_traj, seed)
    models["Black-box MLP (10k)"] = load_blackbox(n_traj, seed, small=True)
    models["DeLaN"] = load_model("delan", n_traj, seed)
    return models


def T(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.get_default_dtype())


def one_step(model, d: dict):
    """Per-sample errors of the forward (qdd) and inverse (tau) predictions."""
    q, qd, tau, qdd = (T(d[k]) for k in ("q", "qd", "tau", "qdd"))
    with torch.no_grad():
        e_inv = (model.inverse(q, qd, qdd) - tau).numpy()
        e_fwd = (model.forward_dyn(q, qd, tau) - qdd).numpy()
    return e_fwd, e_inv


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def rollout(model, q0, qd0, tau_seq, friction: bool | None = None):
    """Integrate the model's forward dynamics with the recorded torques.

    Uses MuJoCo's own scheme: semi-implicit Euler, SIM_DT = 2 ms, torque held for
    N_SUB = 5 steps. q0, qd0: (B, n); tau_seq: (B, H, n). Returns q, qd of shape
    (B, H + 1, n). States are frozen once a rollout diverges (|qd| > 100 rad/s).
    """
    q, qd = T(q0).clone(), T(qd0).clone()
    tau_seq = T(tau_seq)
    kw = {} if friction is None else {"with_friction": friction}
    qs, qds = [q.clone()], [qd.clone()]
    alive = torch.ones(q.shape[0], dtype=torch.bool)
    with torch.no_grad():
        for k in range(tau_seq.shape[1]):
            for _ in range(N_SUB):
                qdd = model.forward_dyn(q, qd, tau_seq[:, k], **kw)
                qd_new = qd + SIM_DT * qdd
                alive = alive & (qd_new.abs().amax(-1) < 100.0) & torch.isfinite(qd_new).all(-1)
                qd = torch.where(alive[:, None], qd_new, qd)
                q = torch.where(alive[:, None], q + SIM_DT * qd, q)
            qs.append(q.clone())
            qds.append(qd.clone())
    return torch.stack(qs, 1).numpy(), torch.stack(qds, 1).numpy(), alive.numpy()


def rollout_windows(data: dict, horizon: int = 200, stride: int = 100):
    """Cut test trajectories into windows (start state, torque sequence, true states)."""
    n_traj, n_steps = data["q"].shape[:2]
    q0, qd0, tau, q_true, qd_true = [], [], [], [], []
    for i in range(n_traj):
        for s in range(0, n_steps - horizon, stride):
            if not data["valid"][i, s:s + horizon + 1].all():
                continue
            q0.append(data["q"][i, s])
            qd0.append(data["qd"][i, s])
            tau.append(data["tau"][i, s:s + horizon])
            q_true.append(data["q"][i, s:s + horizon + 1])
            qd_true.append(data["qd"][i, s:s + horizon + 1])
    return tuple(np.array(x) for x in (q0, qd0, tau, q_true, qd_true))


def true_energy(arm: Arm, q, qd):
    """MuJoCo's total energy (potential + kinetic) at the given states (..., n)."""
    q2, qd2 = np.reshape(q, (-1, arm.n)), np.reshape(qd, (-1, arm.n))
    e = [sum(arm.query(a, b)[k] for k in ("V", "T")) for a, b in zip(q2, qd2)]
    return np.reshape(e, np.shape(q)[:-1])
