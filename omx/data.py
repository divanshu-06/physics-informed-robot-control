"""Excitation trajectories and dataset generation.

Random torques make the arm collapse onto the floor, so the arm is excited by a
plain PD controller that tracks random sums of sinusoids in joint space, with
piecewise-constant random torques added on top. No model knowledge is used.

Every sample is the tuple (q, qd, tau, qdd) of one instant: tau is the torque the
motors apply (qfrc_actuator) and qdd the acceleration MuJoCo computes for it. The
torque is then held for CTRL_DT = 10 ms (5 physics steps), so the logged torque
sequence is exactly what the simulator integrated - this is what the multi-step
rollout evaluation replays.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sim import Arm, CTRL_DT, ROOT

DATA_DIR = ROOT / "data"
RANGE_FRACTION = 0.8          # references stay inside 80 % of each joint range
KP, KD = 30.0, 3.0            # excitation PD gains
NOISE_STD = 0.4               # N m, random torque added to the PD torque


@dataclass
class Reference:
    centre: np.ndarray        # (n,)
    amp: np.ndarray           # (n, K)
    freq: np.ndarray          # (n, K) Hz
    phase: np.ndarray         # (n, K)

    def __call__(self, t):
        t = np.atleast_1d(t)[:, None, None]
        w = 2 * np.pi * self.freq
        arg = w * t + self.phase
        q = self.centre + (self.amp * np.sin(arg)).sum(-1)
        qd = (self.amp * w * np.cos(arg)).sum(-1)
        qdd = -(self.amp * w * w * np.sin(arg)).sum(-1)
        return q, qd, qdd


def random_reference(rng, arm: Arm, f_lo=0.1, f_hi=0.5, v_max=2.5, speed=1.0, K=3):
    """Sum of K sinusoids per joint, inside RANGE_FRACTION of the joint range and
    with reference speed below v_max. `speed` then scales all frequencies, so
    speed = 2 replays the same kind of motion twice as fast (speeds x2,
    accelerations x4): the faster, out-of-range test trajectories."""
    n = arm.n
    mid = 0.5 * (arm.q_lo + arm.q_hi)
    half = 0.5 * (arm.q_hi - arm.q_lo) * RANGE_FRACTION
    centre = mid + rng.uniform(-0.4, 0.4, n) * half
    room = half - np.abs(centre - mid)
    freq = rng.uniform(f_lo, f_hi, (n, K))
    weights = rng.dirichlet(np.ones(K), n)
    total = rng.uniform(0.3, 1.0, n) * room
    amp = weights * total[:, None]
    # limit the peak reference speed  sum_k a_k w_k  <= v_max
    peak_v = (amp * 2 * np.pi * freq).sum(-1)
    amp *= np.minimum(1.0, v_max / peak_v)[:, None]
    phase = rng.uniform(0, 2 * np.pi, (n, K))
    return Reference(centre, amp, freq * speed, phase)


def reference_is_free(arm: Arm, ref: Reference, T: float) -> bool:
    q, _, _ = ref(np.arange(0.0, T, 0.05))
    return not any(arm.collides(qi) for qi in q)


def rollout_excitation(arm: Arm, ref: Reference, T: float, rng):
    """Track `ref` with PD + random torques. Returns a dict of arrays, or None if
    the arm touched the floor or itself (such trajectories are discarded)."""
    n_steps = int(round(T / CTRL_DT))
    t = np.arange(n_steps) * CTRL_DT
    q_ref, qd_ref, _ = ref(t)
    arm.reset(q_ref[0], qd_ref[0])
    log = {k: [] for k in ("q", "qd", "tau", "qdd", "fric", "valid")}
    noise, hold = np.zeros(arm.n), 0
    for k in range(n_steps):
        if hold == 0:
            noise = rng.normal(0.0, NOISE_STD, arm.n)
            hold = int(rng.integers(5, 30))       # held for 50-300 ms
        hold -= 1
        q, qd = arm.q, arm.qd
        tau_cmd = KP * (q_ref[k] - q) + KD * (qd_ref[k] - qd) + noise
        tau = arm.apply(tau_cmd)                  # dynamics at this state with this torque
        if arm.in_contact():
            return None
        log["q"].append(q)
        log["qd"].append(qd)
        log["tau"].append(tau)
        log["qdd"].append(arm.d.qacc.copy())
        log["fric"].append(arm.d.qfrc_constraint.copy())
        log["valid"].append(not arm.limit_active())
        arm.step()
    out = {k: np.array(v) for k, v in log.items()}
    out["t"] = t
    out["q_ref"] = q_ref
    return out


def generate_split(arm: Arm, n_traj: int, T: float, seed: int, speed: float = 1.0):
    rng = np.random.default_rng(seed)
    trajs, n_ref_rejected, n_sim_rejected = [], 0, 0
    while len(trajs) < n_traj:
        ref = random_reference(rng, arm, speed=speed)
        if not reference_is_free(arm, ref, T):
            n_ref_rejected += 1
            continue
        tr = rollout_excitation(arm, ref, T, rng)
        if tr is None:
            n_sim_rejected += 1
            continue
        trajs.append(tr)
    keys = ("q", "qd", "tau", "qdd", "fric", "valid", "t", "q_ref")
    data = {k: np.stack([tr[k] for tr in trajs]) for k in keys}   # (n_traj, n_steps, ...)
    info = dict(n_traj=n_traj, T=T, seed=seed, speed=speed,
                rejected_reference=n_ref_rejected, rejected_contact=n_sim_rejected,
                valid_fraction=float(data["valid"].mean()))
    return data, info


def load_split(name: str):
    with np.load(DATA_DIR / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def flat(data, n_traj=None):
    """Flatten trajectories into samples, keeping only valid ones
    (no joint-limit force active). `n_traj` uses only the first trajectories."""
    sl = slice(None) if n_traj is None else slice(0, n_traj)
    mask = data["valid"][sl].reshape(-1)
    return {k: data[k][sl].reshape(-1, data[k].shape[-1])[mask] for k in ("q", "qd", "tau", "qdd")}
