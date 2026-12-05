"""Demonstration video: the arm tracking the figure-8 under computed-torque
control with the DeLaN model (left: MuJoCo render, right: end-effector path).

    python scripts/06_render_demo.py            # writes figures/demo_delan.mp4 and fig10_frames.png
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import make_reference, track  # noqa: E402
from omx.evaluate import get_models  # noqa: E402
from omx.sim import Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
plt = P.plt
P.setup()
arm = Arm()
ref = make_reference(arm, 3.5)
models = get_models(arm)
run = track(arm, models["DeLaN"], ref, n_periods=2)
run_urdf = track(arm, models["Analytical (URDF)"], ref, n_periods=2)

STEP = 4                       # every 4th control step -> 25 frames per second
frames, stills = [], []
fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=100)
for k in range(0, len(run["t"]), STEP):
    arm.reset(run["q"][k])
    img = arm.render(480, 360, "side")
    ax.clear()
    ax.plot(1e3 * run["ee_d"][:, 1], 1e3 * run["ee_d"][:, 2], color=P.INK, lw=4, alpha=0.18, label="reference")
    ax.plot(1e3 * run_urdf["ee"][:k + 1, 1], 1e3 * run_urdf["ee"][:k + 1, 2], **P.line_kw("Analytical (URDF)"))
    ax.plot(1e3 * run["ee"][:k + 1, 1], 1e3 * run["ee"][:k + 1, 2], **P.line_kw("DeLaN"))
    ax.plot(1e3 * run["ee"][k, 1], 1e3 * run["ee"][k, 2], "o", color=P.STYLE["DeLaN"]["color"], ms=8,
            mec=P.SURFACE, mew=1.5)
    ax.set_xlim(-125, 125)
    ax.set_ylim(60, 240)
    ax.set_aspect("equal")
    ax.set_xlabel("y (mm)")
    ax.set_ylabel("z (mm)")
    ax.set_title(f"End-effector path, t = {run['t'][k]:.1f} s")
    ax.legend(loc="upper center", ncol=3, fontsize=7)
    fig.tight_layout()
    fig.canvas.draw()
    plot = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    frame = np.concatenate([img, plot[: img.shape[0], : 480]], axis=1)
    frames.append(frame)
plt.close(fig)
P.FIG_DIR.mkdir(exist_ok=True)
imageio.mimsave(P.FIG_DIR / "demo_delan.mp4", frames, fps=25, macro_block_size=None)
print("saved figures/demo_delan.mp4", len(frames), "frames")

# four stills as a report figure
idx = np.linspace(0, len(run["t"]) - 1, 5).astype(int)[:4]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.6))
for a, k in zip(axes, idx):
    arm.reset(run["q"][k])
    a.imshow(arm.render(480, 360, "side"))
    a.set_title(f"t = {run['t'][k]:.1f} s", fontweight="normal")
    a.axis("off")
fig.suptitle("OpenMANIPULATOR-X tracking the figure-8 with the DeLaN computed-torque controller",
             x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig10_frames")
