"""Euler-Lagrange dynamics in PyTorch.

`LagrangianModel` turns any mass matrix M(q) and potential V(q) into the
equations of motion

    tau = M(q) qdd + c(q, qd) + g(q) + tau_f(qd)

with   c + g = d/dt(dL/dqd) - dL/dq - M qdd = Mdot(q, qd) qd - d/dq [ 1/2 qd^T M qd - V ],

computed by automatic differentiation. Two models share this code and differ only
in where M and V come from:

  * `AnalyticalArm`  - M and V built from link masses, inertias and geometry
                       (the Assignment-2 style model, parameters read from MuJoCo),
  * `DeLaN`          - M = L L^T + eps I and V given by neural networks.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FRICTION_DELTA = 0.02  # rad/s, width of the smooth sign() used for Coulomb friction


class LagrangianModel(nn.Module):
    n = 4

    # --- to be provided by subclasses -----------------------------------------
    def mass_matrix(self, q: torch.Tensor) -> torch.Tensor:  # (B, n, n)
        raise NotImplementedError

    def potential(self, q: torch.Tensor) -> torch.Tensor:    # (B,)
        raise NotImplementedError

    def friction(self, qd: torch.Tensor) -> torch.Tensor:    # (B, n)
        return torch.zeros_like(qd)

    # --- Euler-Lagrange machinery ----------------------------------------------
    def terms(self, q, qd):
        """M(q) and the Coriolis/centrifugal + gravity torques c(q, qd) + g(q)."""
        with torch.enable_grad():
            q = q.detach().requires_grad_(True)

            def momentum(qq):
                M = self.mass_matrix(qq)
                return torch.einsum("bij,bj->bi", M, qd), M

            # p = M qd ;  dp = (dM/dt) qd  (directional derivative of p along qd)
            p, dp, M = torch.func.jvp(momentum, (q,), (qd,), has_aux=True)
            lagr = 0.5 * (qd * p).sum(-1) - self.potential(q)
            dL_dq = torch.autograd.grad(lagr.sum(), q, create_graph=self.training)[0]
        return M, dp - dL_dq

    def bias(self, q, qd):
        return self.terms(q, qd)[1]

    def inverse(self, q, qd, qdd, with_friction: bool = True):
        """Inverse dynamics: torque for a given acceleration."""
        M, b = self.terms(q, qd)
        tau = torch.einsum("bij,bj->bi", M, qdd) + b
        if with_friction:
            tau = tau + self.friction(qd)
        return tau

    def forward_dyn(self, q, qd, tau, with_friction: bool = True):
        """Forward dynamics: acceleration for a given torque."""
        M, b = self.terms(q, qd)
        rhs = tau - b
        if with_friction:
            rhs = rhs - self.friction(qd)
        return torch.linalg.solve(M, rhs.unsqueeze(-1)).squeeze(-1)

    def energy(self, q, qd):
        M = self.mass_matrix(q)
        return 0.5 * torch.einsum("bi,bij,bj->b", qd, M, qd) + self.potential(q)


# =============================================================================
# Analytical model
# =============================================================================
def _quat_to_mat(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues' formula, axis (3,) unit vector, angle (B,) -> (B, 3, 3)."""
    K = torch.zeros(3, 3, dtype=angle.dtype)
    K[0, 1], K[0, 2], K[1, 0] = -axis[2], axis[1], axis[2]
    K[1, 2], K[2, 0], K[2, 1] = -axis[0], -axis[1], axis[0]
    eye = torch.eye(3, dtype=angle.dtype)
    s = torch.sin(angle)[:, None, None]
    c = torch.cos(angle)[:, None, None]
    return eye + s * K + (1 - c) * (K @ K)


class AnalyticalArm(LagrangianModel):
    """Rigid-body Euler-Lagrange model of a serial arm with hinge joints.

    M(q) = sum_b  m_b Jv_b^T Jv_b + Jw_b^T (R_b I_b R_b^T) Jw_b  + diag(armature)
    V(q) = sum_b  m_b g z_com,b

    All parameters (link frames, masses, centres of mass, inertia tensors, joint
    axes, and optionally armature and friction loss) are read from a MuJoCo model.

    use_armature / use_friction = False gives the "URDF" model: the link
    parameters only, which is what the Assignment-2 model contains.
    """

    def __init__(self, mj_model, use_armature: bool = True, use_friction: bool = True):
        super().__init__()
        m = mj_model
        self.n = m.nv
        self.bodies = []
        for b in range(1, m.nbody):
            jadr, jnum = m.body_jntadr[b], m.body_jntnum[b]
            assert jnum <= 1, "one hinge joint per body expected"
            self.bodies.append(dict(
                parent=int(m.body_parentid[b]),
                pos=torch.tensor(m.body_pos[b].copy()),
                rot=torch.tensor(_quat_to_mat(m.body_quat[b])),
                ipos=torch.tensor(m.body_ipos[b].copy()),
                irot=torch.tensor(_quat_to_mat(m.body_iquat[b])),
                mass=float(m.body_mass[b]),
                inertia=torch.tensor(np.diag(m.body_inertia[b])),
                dof=int(m.jnt_dofadr[jadr]) if jnum == 1 else None,
                axis=torch.tensor(m.jnt_axis[jadr].copy()) if jnum == 1 else None,
                anchor=torch.tensor(m.jnt_pos[jadr].copy()) if jnum == 1 else None,
            ))
        self.gravity = float(-m.opt.gravity[2])
        arm = m.dof_armature.copy() if use_armature else np.zeros(m.nv)
        self.register_buffer("armature", torch.tensor(arm))
        fl = m.dof_frictionloss.copy() if use_friction else np.zeros(m.nv)
        dmp = m.dof_damping.copy() if use_friction else np.zeros(m.nv)
        self.register_buffer("coulomb", torch.tensor(fl))
        self.register_buffer("viscous", torch.tensor(dmp))

    def _kinematics(self, q):
        """World pose of every body, plus world axis and anchor of every joint."""
        B = q.shape[0]
        eye = torch.eye(3, dtype=q.dtype).expand(B, 3, 3)
        R = {0: eye}
        p = {0: torch.zeros(B, 3, dtype=q.dtype)}
        chain = {0: []}            # dofs between the base and each body
        axis_w, anchor_w = {}, {}
        for i, b in enumerate(self.bodies, start=1):
            Rp, pp = R[b["parent"]], p[b["parent"]]
            Rb = Rp @ b["rot"]
            pb = pp + torch.einsum("bij,j->bi", Rp, b["pos"])
            chain[i] = list(chain[b["parent"]])
            if b["dof"] is not None:
                j = b["dof"]
                anchor_w[j] = pb + torch.einsum("bij,j->bi", Rb, b["anchor"])
                axis_w[j] = torch.einsum("bij,j->bi", Rb, b["axis"])
                Rj = _axis_angle(b["axis"], q[:, j])
                # rotate about the joint anchor (anchor is expressed in the body frame)
                pb = anchor_w[j] - torch.einsum("bij,j->bi", Rb @ Rj, b["anchor"])
                Rb = Rb @ Rj
                chain[i].append(j)
            R[i], p[i] = Rb, pb
        return R, p, chain, axis_w, anchor_w

    def mass_matrix(self, q):
        B = q.shape[0]
        R, p, chain, axis_w, anchor_w = self._kinematics(q)
        M = torch.diag(self.armature).expand(B, self.n, self.n).clone()
        for i, b in enumerate(self.bodies, start=1):
            if b["mass"] == 0.0 or not chain[i]:
                continue
            com = p[i] + torch.einsum("bij,j->bi", R[i], b["ipos"])
            cols_v, cols_w = [None] * self.n, [None] * self.n
            for j in chain[i]:
                cols_w[j] = axis_w[j]
                cols_v[j] = torch.linalg.cross(axis_w[j], com - anchor_w[j])
            zero = torch.zeros(B, 3, dtype=q.dtype)
            Jv = torch.stack([c if c is not None else zero for c in cols_v], dim=-1)
            Jw = torch.stack([c if c is not None else zero for c in cols_w], dim=-1)
            Ri = R[i] @ b["irot"]
            I_world = Ri @ b["inertia"] @ Ri.transpose(-1, -2)
            M = M + b["mass"] * Jv.transpose(-1, -2) @ Jv + Jw.transpose(-1, -2) @ I_world @ Jw
        return M

    def potential(self, q):
        R, p, *_ = self._kinematics(q)
        V = torch.zeros(q.shape[0], dtype=q.dtype)
        for i, b in enumerate(self.bodies, start=1):
            com = p[i] + torch.einsum("bij,j->bi", R[i], b["ipos"])
            V = V + b["mass"] * self.gravity * com[:, 2]
        return V

    def friction(self, qd):
        return self.viscous * qd + self.coulomb * torch.tanh(qd / FRICTION_DELTA)


# =============================================================================
# Deep Lagrangian Network
# =============================================================================
def _mlp(n_in, n_out, width, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Softplus()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def joint_features(q):
    """Revolute joints enter through (cos q, sin q)."""
    return torch.cat([torch.cos(q), torch.sin(q)], dim=-1)


class DeLaN(LagrangianModel):
    """Deep Lagrangian Network (Lutter, Ritter & Peters, ICLR 2019) with friction.

      M(q) = m_scale * ( L(q) L(q)^T + eps I ),  L lower triangular, diag > 0
      V(q) = v_scale * net_V(q)
      tau_f(qd) = D qd + F_c tanh(qd / delta),   D, F_c >= 0   (learned, per joint)

    m_scale and v_scale are fixed numbers set from the training-data statistics so
    the networks work with O(1) outputs.
    """

    def __init__(self, n=4, width=64, depth=2, eps=1e-3, m_scale=1.0, v_scale=1.0,
                 learn_friction=True):
        super().__init__()
        self.n = n
        self.eps = eps
        self.n_off = n * (n - 1) // 2
        self.net_L = _mlp(2 * n, n + self.n_off, width, depth)
        self.net_V = _mlp(2 * n, 1, width, depth)
        self.register_buffer("m_scale", torch.tensor(float(m_scale)))
        self.register_buffer("v_scale", torch.tensor(float(v_scale)))
        # constant matrix that places the off-diagonal outputs below the diagonal
        idx = torch.tril_indices(n, n, offset=-1)
        place = torch.zeros(self.n_off, n * n)
        place[torch.arange(self.n_off), idx[0] * n + idx[1]] = 1.0
        self.register_buffer("place", place)
        self.learn_friction = learn_friction
        # softplus(-3) ~ 0.05: start with small friction
        self.raw_viscous = nn.Parameter(torch.full((n,), -3.0), requires_grad=learn_friction)
        self.raw_coulomb = nn.Parameter(torch.full((n,), -3.0), requires_grad=learn_friction)

    def cholesky_factor(self, q):
        out = self.net_L(joint_features(q))
        diag = F.softplus(out[..., : self.n] + 0.5413)      # softplus(0.5413) = 1
        off = (out[..., self.n:] @ self.place).reshape(*out.shape[:-1], self.n, self.n)
        return torch.diag_embed(diag) + off

    def mass_matrix(self, q):
        L = self.cholesky_factor(q)
        eye = torch.eye(self.n, dtype=q.dtype)
        return self.m_scale * (L @ L.transpose(-1, -2) + self.eps * eye)

    def potential(self, q):
        return self.v_scale * self.net_V(joint_features(q)).squeeze(-1)

    @property
    def viscous(self):
        return F.softplus(self.raw_viscous) if self.learn_friction else torch.zeros(self.n)

    @property
    def coulomb(self):
        return F.softplus(self.raw_coulomb) if self.learn_friction else torch.zeros(self.n)

    def friction(self, qd):
        return self.viscous * qd + self.coulomb * torch.tanh(qd / FRICTION_DELTA)
