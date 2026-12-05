"""Sanity checks of the simulation and validation of the analytical model.

    python scripts/01_sanity_checks.py          # needs data/ (run 02_generate_data.py first)

Writes results/sanity.json and figures/fig01_analytical_validation.png
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dm_control import mujoco as dm_mujoco  # noqa: E402

from omx import plotting as P  # noqa: E402
from omx.data import load_split  # noqa: E402
from omx.lagrangian import AnalyticalArm  # noqa: E402
from omx.sim import ROOT, Arm, build_xml  # noqa: E402

torch.set_default_dtype(torch.float64)
plt = P.plt
out = {}

# --- 1. torque actuation and gravity -----------------------------------------
arm = Arm()
out["model"] = dict(nv=int(arm.m.nv), timestep=float(arm.m.opt.timestep),
                    armature=arm.m.dof_armature.tolist(), frictionloss=arm.m.dof_frictionloss.tolist(),
                    damping=arm.m.dof_damping.tolist(), joint_range=arm.m.jnt_range.tolist(),
                    link_mass=arm.m.body_mass[2:6].tolist())
arm.reset(np.zeros(4))
for _ in range(100):
    arm.apply(np.zeros(4))
    arm.step()
out["zero_torque_1s_q"] = arm.q.round(3).tolist()           # the arm falls
q0 = np.array([0.3, -0.4, 0.5, 0.3])
arm.reset(q0)
for _ in range(300):
    arm.apply(arm.d.qfrc_bias.copy())                       # gravity compensation
    arm.step()
out["gravity_comp_3s_drift_rad"] = float(np.abs(arm.q - q0).max())

# --- 2. is locking the gripper fingers a good approximation? -------------------
# same torques applied to (a) the 4-DOF model with locked fingers and (b) the model
# that keeps the finger slides, held closed by the original position servo
phys_g = dm_mujoco.Physics.from_xml_path(str(build_xml(keep_gripper=True)))
mg, dg = phys_g.model.ptr, phys_g.data.ptr
rng = np.random.default_rng(0)
test = load_split("test")
rel = []
for i in rng.integers(0, test["q"].shape[0], 300):
    k = rng.integers(0, test["q"].shape[1])
    q, qd, tau = test["q"][i, k], test["qd"][i, k], test["tau"][i, k]
    arm.reset(q, qd, tau)
    dg.qpos[:4], dg.qvel[:4] = q, qd
    dg.qpos[4:], dg.qvel[4:] = -0.01, 0.0
    dg.ctrl[:4], dg.ctrl[4] = tau, -0.01
    mujoco.mj_forward(mg, dg)
    rel.append(np.abs(dg.qacc[:4] - arm.d.qacc).max() / (np.abs(arm.d.qacc).max() + 1e-9))
out["locked_gripper_max_rel_accel_diff"] = float(np.max(rel))
out["locked_gripper_median_rel_accel_diff"] = float(np.median(rel))

# --- 3. analytical Euler-Lagrange model against MuJoCo --------------------------
full = AnalyticalArm(arm.m).eval()
urdf = AnalyticalArm(arm.m, use_armature=False, use_friction=False).eval()
traj = 0
q, qd, qdd, tau = (test[k][traj] for k in ("q", "qd", "qdd", "tau"))
ref = [arm.query(*x) for x in zip(q, qd, qdd)]
tau_inv = np.array([r["tau_inverse"] for r in ref])       # mj_inverse (rigid body + friction)
tau_rigid = np.array([r["tau_rigid"] for r in ref])       # M qdd + bias
M_mj = np.array([r["M"] for r in ref])
tq, tqd, tqdd = (torch.tensor(x) for x in (q, qd, qdd))
with torch.no_grad():
    M_an = full.mass_matrix(tq).numpy()
tau_an_rigid = full.inverse(tq, tqd, tqdd, with_friction=False).detach().numpy()
tau_an = full.inverse(tq, tqd, tqdd).detach().numpy()
tau_urdf = urdf.inverse(tq, tqd, tqdd).detach().numpy()
out["analytical_vs_mujoco"] = dict(
    mass_matrix_max_abs_err=float(np.abs(M_an - M_mj).max()),
    rigid_body_torque_max_abs_err=float(np.abs(tau_an_rigid - tau_rigid).max()),
    mj_inverse_vs_applied_torque_max_abs_err=float(np.abs(tau_inv - tau).max()),
    full_vs_mj_inverse_rmse=float(np.sqrt(((tau_an - tau_inv) ** 2).mean())),
    full_vs_mj_inverse_max=float(np.abs(tau_an - tau_inv).max()),
    urdf_vs_mj_inverse_rmse=float(np.sqrt(((tau_urdf - tau_inv) ** 2).mean())),
    armature_share_of_M_diag=float((0.1 / M_mj.diagonal(axis1=1, axis2=2)).mean()),
)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "sanity.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))

P.setup()
t = test["t"][traj]
fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True)
for j, ax in enumerate(axes.ravel()):
    ax.plot(t, tau_inv[:, j], **P.line_kw("MuJoCo"))
    ax.plot(t, tau_an[:, j], **P.line_kw("Analytical (full)"))
    ax.plot(t, tau_urdf[:, j], **P.line_kw("Analytical (URDF)"))
    ax.set_title(f"Joint {j + 1}")
    ax.set_xlim(0, 4)
    if j >= 2:
        ax.set_xlabel("time (s)")
    if j % 2 == 0:
        ax.set_ylabel("torque (N m)")
h, l = axes[0, 0].get_legend_handles_labels()
l = ["MuJoCo mj_inverse", "Analytical: links + armature + friction", "Analytical: URDF link parameters only"]
fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
fig.suptitle("Inverse dynamics along a recorded test trajectory", y=1.08, fontweight="bold", x=0.07, ha="left")
fig.tight_layout()
P.save(fig, "fig01_analytical_validation")
