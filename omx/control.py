"""Figure-8 reference (via inverse kinematics) and the computed-torque controller."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from .sim import CTRL_DT, Arm

KP, KD = 49.0, 14.0     # 1/s^2, 1/s: error dynamics with natural frequency 7 rad/s, critically damped
CENTRE = np.array([0.20, 0.0, 0.15])   # m, centre of the figure-8 in front of the arm
AMP_Y, AMP_Z = 0.10, 0.05              # m
PITCH = 0.0                            # rad, gripper kept horizontal (q2 + q3 + q4)


def figure8(s):
    """End-effector position on the figure-8 for phase s in [0, 2 pi)."""
    s = np.asarray(s)
    return np.stack([np.full_like(s, CENTRE[0]), CENTRE[1] + AMP_Y * np.sin(s),
                     CENTRE[2] + AMP_Z * np.sin(2 * s)], axis=-1)


def inverse_kinematics(arm: Arm, p_des, q_init, pitch=PITCH, iters=100, tol=1e-10):
    """Damped Newton iteration on [end-effector position; gripper pitch] (4 equations,
    4 joints) with MuJoCo's site Jacobian. Replace with the Assignment-1 closed form
    if you prefer; the reference is the same."""
    q = np.array(q_init, dtype=float)
    for _ in range(iters):
        o = arm.query(q)
        jp = np.zeros((3, arm.n))
        mujoco.mj_jacSite(arm.m, arm._scratch(), jp, None, arm.ee_id)
        r = np.concatenate([o["ee"] - p_des, [q[1] + q[2] + q[3] - pitch]])
        if np.abs(r).max() < tol:
            break
        J = np.vstack([jp, [0.0, 1.0, 1.0, 1.0]])
        q -= np.linalg.solve(J.T @ J + 1e-10 * np.eye(4), J.T @ r)
    assert np.abs(r).max() < 1e-6, "inverse kinematics did not converge"
    return q


RAMP = 1.0   # s, the reference starts at rest and reaches full speed after RAMP


@dataclass
class Reference:
    period: float
    spline: CubicSpline      # joint angles as a periodic function of the phase s

    def phase(self, t):
        """Phase s(t) and its first two time derivatives. Constant acceleration for
        the first RAMP seconds (start at rest), constant speed 2 pi / period after."""
        t = np.asarray(t, dtype=float)
        w = 2 * np.pi / self.period
        ramp = t < RAMP
        s = np.where(ramp, 0.5 * w * t * t / RAMP, w * (t - 0.5 * RAMP))
        sd = np.where(ramp, w * t / RAMP, w)
        sdd = np.where(ramp, w / RAMP, 0.0)
        return s, sd, sdd

    def __call__(self, t):
        s, sd, sdd = self.phase(t)
        sm = s % (2 * np.pi)
        q1, q2 = self.spline(sm, 1), self.spline(sm, 2)
        return (self.spline(sm), q1 * sd[..., None],
                q2 * (sd ** 2)[..., None] + q1 * sdd[..., None])

    def ee(self, t):
        return figure8(self.phase(t)[0])

    def duration(self, n_periods):
        """Time needed to run through n_periods of phase."""
        return n_periods * self.period + 0.5 * RAMP

    def settled(self, t):
        """True after the first full period (errors are evaluated from there)."""
        return self.phase(t)[0] >= 2 * np.pi


def make_reference(arm: Arm, period: float, n_knots: int = 400) -> Reference:
    s = np.linspace(0, 2 * np.pi, n_knots + 1)
    q, q_prev = [], np.array([0.0, -0.6, 0.6, 0.0])
    for p in figure8(s[:-1]):
        q_prev = inverse_kinematics(arm, p, q_prev)
        q.append(q_prev)
    q.append(q[0])
    return Reference(period, CubicSpline(s, np.array(q), bc_type="periodic"))


def track(arm: Arm, model, ref: Reference, n_periods: int = 4):
    """Computed-torque control  tau = model.inverse(q, qd, qdd_d + KD ed + KP e)
    at 100 Hz. `model` is any object with inverse(q, qd, qdd)."""
    n_steps = int(round(ref.duration(n_periods) / CTRL_DT))
    t = np.arange(n_steps) * CTRL_DT
    q_d, qd_d, qdd_d = ref(t)
    arm.reset(q_d[0], qd_d[0])
    log = {k: [] for k in ("q", "qd", "tau", "ee")}
    as_t = lambda x: torch.as_tensor(x, dtype=torch.get_default_dtype()).unsqueeze(0)
    contact = False
    for k in range(n_steps):
        q, qd = arm.q, arm.qd
        v = qdd_d[k] + KD * (qd_d[k] - qd) + KP * (q_d[k] - q)
        tau = model.inverse(as_t(q), as_t(qd), as_t(v)).detach().numpy()[0]
        tau = arm.apply(tau)
        contact |= arm.in_contact()
        log["q"].append(q), log["qd"].append(qd), log["tau"].append(tau), log["ee"].append(arm.ee_pos())
        arm.step()
    out = {k: np.array(v) for k, v in log.items()}
    out.update(t=t, q_d=q_d, ee_d=ref.ee(t), contact=contact)
    return out


def metrics(run: dict, ref: Reference):
    """Errors after the first period."""
    m = ref.settled(run["t"])
    e_q = run["q"][m] - run["q_d"][m]
    e_ee = np.linalg.norm(run["ee"][m] - run["ee_d"][m], axis=-1)
    return dict(joint_rmse_rad=float(np.sqrt((e_q ** 2).mean())),
                ee_rmse_mm=float(1e3 * np.sqrt((e_ee ** 2).mean())),
                ee_max_mm=float(1e3 * e_ee.max()),
                torque_rms=float(np.sqrt((run["tau"][m] ** 2).mean())),
                torque_step_rms=float(np.sqrt((np.diff(run["tau"][m], axis=0) ** 2).mean())),
                saturated_fraction=float((np.abs(run["tau"][m]) >= 4.1 - 1e-9).any(-1).mean()),
                contact=bool(run["contact"]))
