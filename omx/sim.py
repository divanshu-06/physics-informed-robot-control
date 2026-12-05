"""MuJoCo side of the project: build the torque-actuated OpenMANIPULATOR-X model
and wrap dm_control's Physics with the few helpers the rest of the code needs.

The ROBOTIS model (third_party/robotis_open_manipulator_x) drives the joints with
position servos. For torque-level dynamics we generate a modified copy in which

  * the four arm joints are driven by torque motors (gear 1, |tau| <= 4.1 N m,
    the XM430 force range of the original servos),
  * the gripper is held closed: the two finger slides are locked at the closed
    position (-0.01 m), so the arm is exactly a 4-DOF system
    (scripts/01_sanity_checks.py quantifies how little this changes the arm),
  * an end-effector site `ee` is added 0.126 m along link5,
  * optionally a payload body is welded at the end effector.

Rotor armature (0.1 kg m^2) and joint friction loss (0.1 N m) are left untouched.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
from dm_control import mujoco as dm_mujoco  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "third_party" / "robotis_open_manipulator_x"
MODEL_DIR = ROOT / "models"

ARM_JOINTS = ["Joint1", "Joint2", "Joint3", "Joint4"]
TAU_MAX = 4.1            # N m, force range of the XM430 servos in the ROBOTIS model
GRIPPER_CLOSED = -0.01   # m, lower end of the finger slide range
EE_OFFSET = 0.126        # m, end-effector point along link5
SIM_DT = 0.002           # s, MuJoCo time step
CTRL_DT = 0.01           # s, control / logging period (5 physics steps, zero-order hold)
N_SUB = int(round(CTRL_DT / SIM_DT))


def build_xml(payload_mass: float = 0.0, keep_gripper: bool = False) -> Path:
    """Write the modified model to models/ and return its path."""
    tree = ET.parse(SRC_DIR / "open_manipulator_x.xml")
    root = tree.getroot()
    root.set("model", "open_manipulator_x_torque")

    comp = root.find("compiler")
    comp.set("meshdir", os.path.relpath(SRC_DIR / "assets", MODEL_DIR) + "/")
    opt = root.find("option")
    opt.set("timestep", str(SIM_DT))

    # --- bodies -----------------------------------------------------------
    link5 = next(b for b in root.iter("body") if b.get("name") == "link5")
    if not keep_gripper:
        for name, sign in (("gripper_left", +1.0), ("gripper_right", -1.0)):
            body = next(b for b in link5.findall("body") if b.get("name") == name)
            body.remove(body.find("joint"))
            x, y, z = (float(v) for v in body.get("pos").split())
            body.set("pos", f"{x} {y + sign * GRIPPER_CLOSED} {z}")
    ET.SubElement(link5, "site", name="ee", pos=f"{EE_OFFSET} 0 0", size="0.004",
                  rgba="1 0.2 0.2 1")
    if payload_mass > 0:
        r = 0.012
        inertia = 0.4 * payload_mass * r * r
        pb = ET.SubElement(link5, "body", name="payload", pos=f"{EE_OFFSET} 0 0")
        ET.SubElement(pb, "inertial", pos="0 0 0", mass=str(payload_mass),
                      diaginertia=f"{inertia} {inertia} {inertia}")
        ET.SubElement(pb, "geom", type="sphere", size=str(r), contype="0",
                      conaffinity="0", density="0", rgba="0.9 0.5 0.1 1")

    # --- actuators: torque motors on the arm ---------------------------------
    act = root.find("actuator")
    for child in list(act):
        act.remove(child)
    for j in ARM_JOINTS:
        ET.SubElement(act, "motor", name=j, joint=j, gear="1", ctrllimited="true",
                      ctrlrange=f"{-TAU_MAX} {TAU_MAX}")
    if keep_gripper:
        ET.SubElement(act, "position", name="Gripper", joint="Gripper", **{"class": "Gripper"},
                      inheritrange="1")
    else:
        root.remove(root.find("equality"))
        for ex in list(root.find("contact")):
            if "gripper" in ex.get("body1") and "gripper" in ex.get("body2"):
                pass  # still two separate (static) bodies: keep the exclusion
    root.remove(root.find("keyframe"))

    # --- scene: floor, light, camera ------------------------------------------
    asset = root.find("asset")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.3 0.5 0.7",
                  rgb2="0 0 0", width="512", height="3072")
    ET.SubElement(asset, "texture", type="2d", name="groundplane", builtin="checker",
                  mark="edge", rgb1="0.2 0.3 0.4", rgb2="0.1 0.2 0.3",
                  markrgb="0.8 0.8 0.8", width="300", height="300")
    ET.SubElement(asset, "material", name="groundplane", texture="groundplane",
                  texuniform="true", texrepeat="5 5", reflectance="0.2")
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 0 1.5", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", size="0 0 0.05", type="plane",
                  material="groundplane")
    for cam, pos, target in (("side", (0.52, -0.38, 0.30), (0.12, 0.0, 0.12)),
                             ("front", (0.70, 0.0, 0.22), (0.0, 0.0, 0.14))):
        f = np.subtract(target, pos)
        f /= np.linalg.norm(f)
        x = np.cross(f, (0, 0, 1.0))
        x /= np.linalg.norm(x)
        y = np.cross(x, f)
        ET.SubElement(world, "camera", name=cam, pos=" ".join(f"{v:.4f}" for v in pos),
                      xyaxes=" ".join(f"{v:.4f}" for v in (*x, *y)))
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3",
                  specular="0 0 0")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960")

    MODEL_DIR.mkdir(exist_ok=True)
    name = "omx_torque"
    if keep_gripper:
        name += "_gripper"
    if payload_mass > 0:
        name += f"_payload{int(round(payload_mass * 1000))}g"
    path = MODEL_DIR / f"{name}.xml"
    ET.indent(tree, space="  ")
    tree.write(path)
    return path


def _full_mass(m, d):
    """Dense joint-space inertia matrix (includes armature). Uses mj_mulM so it
    works on every MuJoCo version (the storage of the sparse matrix changed)."""
    n = m.nv
    M = np.zeros((n, n))
    e = np.zeros(n)
    col = np.zeros(n)
    for i in range(n):
        e[:] = 0.0
        e[i] = 1.0
        mujoco.mj_mulM(m, d, col, e)
        M[:, i] = col
    return M


class Arm:
    """Thin wrapper around dm_control Physics for the 4-DOF torque-driven arm."""

    def __init__(self, payload_mass: float = 0.0, conservative: bool = False):
        self.path = build_xml(payload_mass)
        self.physics = dm_mujoco.Physics.from_xml_path(str(self.path))
        self.m = self.physics.model.ptr
        self.d = self.physics.data.ptr
        assert self.m.nv == 4 and self.m.nu == 4
        self.n = 4
        self.q_lo = self.m.jnt_range[:, 0].copy()
        self.q_hi = self.m.jnt_range[:, 1].copy()
        self.m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.conservative = conservative
        if conservative:  # unforced, undamped test: no friction, no limits, no contacts
            self.m.dof_frictionloss[:] = 0.0
            self.m.dof_damping[:] = 0.0
            self.m.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_LIMIT
                                        | mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.ee_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "ee")
        self.reset(np.zeros(4))

    # ---- state -------------------------------------------------------------
    def reset(self, q, qd=None, tau=None):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q
        self.d.qvel[:] = 0.0 if qd is None else qd
        self.d.ctrl[:] = 0.0 if tau is None else np.clip(tau, -TAU_MAX, TAU_MAX)
        mujoco.mj_forward(self.m, self.d)

    @property
    def q(self):
        return self.d.qpos.copy()

    @property
    def qd(self):
        return self.d.qvel.copy()

    def apply(self, tau):
        """Set the torque and recompute the dynamics at the current state.
        Returns the torque actually applied (after the actuator limit)."""
        self.d.ctrl[:] = np.clip(tau, -TAU_MAX, TAU_MAX)
        mujoco.mj_forward(self.m, self.d)
        return self.d.qfrc_actuator.copy()

    def step(self, n_sub: int = N_SUB):
        """Advance n_sub physics steps with the current torque held constant."""
        mujoco.mj_step(self.m, self.d, n_sub)

    # ---- diagnostics ---------------------------------------------------------
    def limit_active(self) -> bool:
        if self.d.nefc == 0:
            return False
        return bool(np.any(self.d.efc_type[: self.d.nefc]
                           == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT))

    def in_contact(self) -> bool:
        return self.d.ncon > 0

    def energy(self):
        """(potential, kinetic) as computed by MuJoCo at the current state."""
        return float(self.d.energy[0]), float(self.d.energy[1])

    def mass_matrix(self):
        return _full_mass(self.m, self.d)

    def ee_pos(self):
        return self.d.site_xpos[self.ee_id].copy()

    def ee_jacp(self):
        jp = np.zeros((3, self.n))
        mujoco.mj_jacSite(self.m, self.d, jp, None, self.ee_id)
        return jp

    # ---- stateless queries (do not disturb a running simulation) -------------
    def _scratch(self):
        if not hasattr(self, "_d2"):
            self._d2 = mujoco.MjData(self.m)
        return self._d2

    def query(self, q, qd=None, qdd=None):
        """Evaluate MuJoCo quantities at an arbitrary state.
        Returns a dict with M, bias (Coriolis+gravity), energy and, if qdd is given,
        the full inverse dynamics (qfrc_inverse, includes friction) and its
        rigid-body part (M qdd + bias)."""
        d = self._scratch()
        d.qpos[:] = q
        d.qvel[:] = 0.0 if qd is None else qd
        d.ctrl[:] = 0.0
        out = {}
        if qdd is not None:
            d.qacc[:] = qdd
            mujoco.mj_inverse(self.m, d)
            out["tau_inverse"] = d.qfrc_inverse.copy()
        else:
            mujoco.mj_forward(self.m, d)
        M = _full_mass(self.m, d)
        out["M"] = M
        out["bias"] = d.qfrc_bias.copy()
        out["V"], out["T"] = float(d.energy[0]), float(d.energy[1])
        out["ee"] = d.site_xpos[self.ee_id].copy()
        out["ncon"] = int(d.ncon)
        if qdd is not None:
            out["tau_rigid"] = M @ np.asarray(qdd) + out["bias"]
        return out

    def collides(self, q) -> bool:
        d = self._scratch()
        d.qpos[:] = q
        d.qvel[:] = 0.0
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_collision(self.m, d)
        return d.ncon > 0

    def render(self, width=640, height=480, camera="side"):
        return self.physics.render(height, width, camera_id=camera)
