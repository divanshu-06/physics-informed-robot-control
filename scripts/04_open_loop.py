"""Open-loop evaluation: one-step error, multi-step rollouts, energy, identified
parameters and data efficiency.

    python scripts/04_open_loop.py

Writes results/open_loop.json and figures fig02 ... fig07.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.data import flat, load_split  # noqa: E402
from omx.evaluate import (T, get_models, one_step, rmse, rollout, rollout_windows,  # noqa: E402
                          true_energy)
from omx.sim import CTRL_DT, ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt = P.plt
P.setup()
SIZES, SEEDS = [1, 5, 15, 50], [0, 1, 2]
arm = Arm()
models = get_models(arm)
train, test, fast = load_split("train"), load_split("test"), load_split("test_fast")
res = {}

# speed range of the training data: used to isolate the truly out-of-range samples
v_max_train = np.abs(flat(train)["qd"]).max(0)
fast_flat = flat(fast)
outside = (np.abs(fast_flat["qd"]) > v_max_train).any(-1)
fast_out = {k: v[outside] for k, v in fast_flat.items()}
SETS = {"test": flat(test), "test_fast": fast_flat, "test_fast_outside": fast_out}
res["sets"] = {k: int(v["q"].shape[0]) for k, v in SETS.items()}
res["train_speed_max"] = v_max_train.round(3).tolist()

# ------------------------------------------------------------------ 1. one-step
res["one_step"] = {}
for name, model in models.items():
    res["one_step"][name] = {}
    for sname, d in SETS.items():
        e_fwd, e_inv = one_step(model, d)
        res["one_step"][name][sname] = dict(
            qdd_rmse=rmse(e_fwd), tau_rmse=rmse(e_inv),
            qdd_rmse_joint=np.sqrt((e_fwd ** 2).mean(0)).tolist(),
            tau_rmse_joint=np.sqrt((e_inv ** 2).mean(0)).tolist())
print("one-step done")

# ------------------------------------------------------------------ 2. rollouts
H = 200  # 2 s
roll = {}
res["rollout"] = {}
for sname, data in (("test", test), ("test_fast", fast)):
    q0, qd0, tau, q_true, qd_true = rollout_windows(data, H)
    res["rollout"][sname] = {"windows": int(q0.shape[0])}
    for name, model in models.items():
        q_hat, _, alive = rollout(model, q0, qd0, tau)
        err = np.sqrt(((q_hat - q_true) ** 2).mean(-1))          # (windows, H+1) rad
        roll[(sname, name)] = (q_hat, err)
        res["rollout"][sname][name] = dict(
            rmse_0p5s=rmse(q_hat[:, 50] - q_true[:, 50]), rmse_1s=rmse(q_hat[:, 100] - q_true[:, 100]),
            rmse_2s=rmse(q_hat[:, 200] - q_true[:, 200]),
            median_2s=float(np.median(err[:, 200])), diverged=int((~alive).sum()))
    roll[(sname, "true")] = q_true
print("rollouts done")

# ------------------------------------------------------------------ 3. energy
# (a) unforced, undamped: friction, limits and contacts switched off in MuJoCo and
#     the friction term switched off in the structured models. Start states are
#     test states whose 0.5 s free motion stays inside the training joint range.
arm_c = Arm(conservative=True)
q_lo, q_hi = flat(train)["q"].min(0), flat(train)["q"].max(0)
rng = np.random.default_rng(0)
HE = 50  # 0.5 s
tf = flat(test)


def free_motion(a, q, qd, steps):
    a.reset(q, qd)
    qs, qds, es, ok = [a.q], [a.qd], [sum(a.energy())], True
    for _ in range(steps):
        a.apply(np.zeros(4))
        a.step()
        qs.append(a.q), qds.append(a.qd), es.append(sum(a.energy()))
        ok &= not a.in_contact()
    return np.array(qs), np.array(qds), np.array(es), ok


starts, mj_c, mj_d = [], [], []
for i in rng.permutation(tf["q"].shape[0]):
    q, qd = tf["q"][i], tf["qd"][i]
    qc, qdc, ec, _ = free_motion(arm_c, q, qd, HE)
    qf, qdf, ef, ok = free_motion(arm, q, qd, HE)
    inside = lambda x: np.all((x >= q_lo) & (x <= q_hi))
    if ok and inside(qc) and inside(qf):
        starts.append((q, qd)), mj_c.append((qc, qdc, ec)), mj_d.append((qf, qdf, ef))
    if len(starts) == 100:
        break
q0 = np.array([s[0] for s in starts])
qd0 = np.array([s[1] for s in starts])
zero = np.zeros((len(starts), HE, 4))
E0 = np.array([m[2][0] for m in mj_c])
res["energy"] = {"n_starts": len(starts), "horizon_s": HE * CTRL_DT,
                 "initial_kinetic_J_mean": float(np.mean([arm.query(a, b)["T"] for a, b in starts]))}
energy_curves = {}
# MuJoCo's own integrator drift as the reference
drift_mj = np.abs(np.array([m[2] for m in mj_c]) - E0[:, None])
energy_curves["MuJoCo"] = drift_mj.mean(0)
res["energy"]["undamped"] = {"MuJoCo": dict(drift_mJ=float(1e3 * drift_mj[:, -1].mean()))}
for name in ("Analytical (full)", "DeLaN"):
    q_hat, qd_hat, _ = rollout(models[name], q0, qd0, zero, friction=False)
    e_true = true_energy(arm_c, q_hat, qd_hat)
    drift = np.abs(e_true - E0[:, None])
    energy_curves[name] = drift.mean(0)
    with torch.no_grad():   # the model's own energy along its own rollout
        own = models[name].energy(T(q_hat).reshape(-1, 4), T(qd_hat).reshape(-1, 4)).numpy().reshape(len(starts), -1)
    res["energy"]["undamped"][name] = dict(
        drift_mJ=float(1e3 * drift[:, -1].mean()),
        own_energy_drift_mJ=float(1e3 * np.abs(own - own[:, :1])[:, -1].mean()))
# is the learned energy function itself right? compare with MuJoCo on test states
with torch.no_grad():
    e_delan = models["DeLaN"].energy(T(tf["q"]), T(tf["qd"])).numpy()
e_mj = true_energy(arm, tf["q"][:3000], tf["qd"][:3000])
diff = e_delan[:3000] - e_mj
res["energy"]["delan_energy_vs_mujoco_rmse_mJ"] = float(1e3 * (diff - diff.mean()).std())
res["energy"]["energy_range_J"] = float(e_mj.max() - e_mj.min())

# (b) unforced with the real friction: the true energy can only decrease
res["energy"]["damped"] = {}
E_true_d = np.array([m[2] for m in mj_d])
for name, model in models.items():
    q_hat, qd_hat, alive = rollout(model, q0, qd0, zero)
    e_hat = true_energy(arm, q_hat, qd_hat)
    res["energy"]["damped"][name] = dict(
        energy_error_mJ=float(1e3 * np.abs(e_hat - E_true_d)[:, -1].mean()),
        max_energy_gain_mJ=float(1e3 * np.maximum(e_hat - E0[:, None], 0).max(1).mean()),
        position_rmse_rad=rmse(q_hat[:, -1] - np.array([m[0][-1] for m in mj_d])))
    energy_curves["damped " + name] = (e_hat - E0[:, None]).mean(0)
energy_curves["damped MuJoCo"] = (E_true_d - E0[:, None]).mean(0)
print("energy done")

# ------------------------------------------------------------------ 4. identified parameters
delan = models["DeLaN"]
sub = {k: v[:3000] for k, v in tf.items()}
ref = [arm.query(q) for q in sub["q"]]
M_true = np.array([r["M"] for r in ref])
g_true = np.array([r["bias"] for r in ref])               # at qd = 0: gravity torque
with torch.no_grad():
    M_hat = delan.mass_matrix(T(sub["q"])).numpy()
g_hat = delan.bias(T(sub["q"]), torch.zeros(len(ref), 4)).detach().numpy()
res["identified"] = dict(
    M_rel_frobenius_err=float((np.linalg.norm(M_hat - M_true, axis=(1, 2)) / np.linalg.norm(M_true, axis=(1, 2))).mean()),
    M_diag_mean_learned=M_hat.diagonal(axis1=1, axis2=2).mean(0).tolist(),
    M_diag_mean_true=M_true.diagonal(axis1=1, axis2=2).mean(0).tolist(),
    M_min_eigenvalue=float(np.linalg.eigvalsh(M_hat).min()),
    gravity_torque_rmse=rmse(g_hat - g_true), gravity_torque_rms_true=rmse(g_true),
    coulomb_learned=delan.coulomb.detach().numpy().tolist(), coulomb_true=arm.m.dof_frictionloss.tolist(),
    viscous_learned=delan.viscous.detach().numpy().tolist(), viscous_true=arm.m.dof_damping.tolist())
print("identified parameters done")

# ------------------------------------------------------------------ 5. data efficiency
q0, qd0, tau, q_true, _ = rollout_windows(test, H)
res["data_efficiency"] = {}
for n in SIZES:
    for seed in SEEDS:
        for name, model in get_models(arm, n, seed, learned_only=True).items():
            entry = res["data_efficiency"].setdefault(name, {}).setdefault(str(n), [])
            row = {}
            for sname in ("test", "test_fast_outside"):
                e_fwd, e_inv = one_step(model, SETS[sname])
                row[f"{sname}_tau_rmse"], row[f"{sname}_qdd_rmse"] = rmse(e_inv), rmse(e_fwd)
            q_hat, _, alive = rollout(model, q0, qd0, tau)
            row["rollout_2s_rmse"] = rmse(q_hat[:, 200] - q_true[:, 200])
            row["diverged"] = int((~alive).sum())
            entry.append(row)
    print("data efficiency: size", n, "done")

(ROOT / "results" / "open_loop.json").write_text(json.dumps(res, indent=1))

# ================================================================== figures
order = P.MODEL_ORDER

# fig02: one-step errors (dot plot, log axis because the URDF model is far off)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, key, xlabel in ((axes[0], "tau_rmse", "inverse dynamics: torque RMSE (N m)"),
                        (axes[1], "qdd_rmse", "forward dynamics: acceleration RMSE (rad/s$^2$)")):
    for y, name in enumerate(order[::-1]):
        r = res["one_step"][name]
        c = P.STYLE[name]["color"]
        ax.plot([r["test"][key], r["test_fast_outside"][key]], [y, y], color=c, lw=2, zorder=2)
        ax.plot(r["test"][key], y, "o", color=c, ms=9, mec=P.SURFACE, mew=1.5, zorder=3)
        ax.plot(r["test_fast_outside"][key], y, "o", color=P.SURFACE, ms=9, mec=c, mew=2, zorder=3)
        ax.annotate(f"{r['test'][key]:.3g}", (r["test"][key], y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8, color=P.MUTED)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(xlabel)
    ax.set_yticks(range(len(order)), order[::-1])
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.grid(axis="y", visible=False)
axes[0].plot([], [], "o", color=P.MUTED, ms=9, mec=P.SURFACE, mew=1.5, label="test set (training range)")
axes[0].plot([], [], "o", color=P.SURFACE, ms=9, mec=P.MUTED, mew=2, label="fast set, samples faster than any training sample")
fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
fig.suptitle("One-step prediction error", y=1.13, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig02_one_step_error")

# fig03: rollout error against horizon
t = np.arange(H + 1) * CTRL_DT
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, sname, title in ((axes[0], "test", "Test set (training range)"), (axes[1], "test_fast", "Fast set (2x speed)")):
    for name in order:
        err = roll[(sname, name)][1]
        ax.plot(t[1:], np.sqrt((err ** 2).mean(0))[1:], **P.line_kw(name))
    ax.set_yscale("log")
    ax.set_xlabel("rollout horizon (s)")
    ax.set_title(title)
    ax.set_xlim(0, 2)
axes[0].set_ylabel("joint position RMSE (rad)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Multi-step rollout error with the recorded torques", y=1.04, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig03_rollout_error")

# fig04: one example rollout
w = 3
fig, axes = plt.subplots(1, 4, figsize=(12, 2.9), sharex=True)
for j, ax in enumerate(axes):
    ax.plot(t, roll[("test", "true")][w, :, j], **P.line_kw("MuJoCo"))
    for name in order[1:]:
        ax.plot(t, roll[("test", name)][0][w, :, j], **P.line_kw(name))
    ax.set_title(f"Joint {j + 1}")
    ax.set_xlabel("time (s)")
axes[0].set_ylabel("angle (rad)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12))
fig.suptitle("Example 2 s rollout from a test state (URDF model omitted: it leaves the plot within 0.1 s)",
             y=1.2, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig04_rollout_example")

# fig05: data efficiency
n_samples = [n * 800 for n in SIZES]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
panels = (("test_tau_rmse", "torque RMSE (N m)", "Torque error, test set"),
          ("test_fast_outside_tau_rmse", "torque RMSE (N m)", "Torque error, beyond training speed"),
          ("rollout_2s_rmse", "position RMSE at 2 s (rad)", "Rollout error, test set"))
ref_key = {"test_tau_rmse": ("one_step", "test", "tau_rmse"),
           "test_fast_outside_tau_rmse": ("one_step", "test_fast_outside", "tau_rmse")}
for ax, (key, ylabel, title) in zip(axes, panels):
    for name in ("Black-box MLP", "Black-box MLP (10k)", "DeLaN"):
        vals = np.array([[r[key] for r in res["data_efficiency"][name][str(n)]] for n in SIZES])
        ax.fill_between(n_samples, vals.min(1), vals.max(1), color=P.STYLE[name]["color"], alpha=0.12, lw=0)
        ax.plot(n_samples, np.median(vals, 1), **P.line_kw(name, markers=True))
    if key in ref_key:
        a, b, c = ref_key[key]
        ax.axhline(res[a]["Analytical (full)"][b][c], **P.line_kw("Analytical (full)"))
    else:
        ax.axhline(res["rollout"]["test"]["Analytical (full)"]["rmse_2s"], **P.line_kw("Analytical (full)"))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(n_samples, [f"{n:,}" for n in n_samples])
    ax.minorticks_off()
    ax.set_xlabel("training samples")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
axes[2].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Data efficiency (median of 3 seeds, band = min to max)", y=1.04, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig05_data_efficiency")

# fig06: energy
te = np.arange(HE + 1) * CTRL_DT
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for name in ("MuJoCo", "Analytical (full)", "DeLaN"):
    kw = P.line_kw(name)
    if name == "MuJoCo":
        kw["label"] = "MuJoCo (its own integration error)"
    axes[0].plot(te, 1e3 * energy_curves[name], **kw)
axes[0].set_title("Unforced, undamped: energy drift")
axes[0].set_ylabel("|E(t) - E(0)| (mJ), mean of 100 starts")
axes[0].set_xlabel("time (s)")
axes[0].legend()
axes[1].plot(te, 1e3 * energy_curves["damped MuJoCo"], **P.line_kw("MuJoCo"))
for name in order[1:]:
    axes[1].plot(te, 1e3 * energy_curves["damped " + name], **P.line_kw(name))
axes[1].set_title("Unforced, with joint friction: energy must fall")
axes[1].set_ylabel("E(t) - E(0) (mJ), mean of 100 starts")
axes[1].set_xlabel("time (s)")
axes[1].legend()
fig.tight_layout()
P.save(fig, "fig06_energy")

# fig07: identified parameters
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
ax = axes[0]
iu = np.triu_indices(4)
ax.plot(M_true[:, iu[0], iu[1]].ravel(), M_hat[:, iu[0], iu[1]].ravel(), ".", ms=2, color=P.STYLE["DeLaN"]["color"],
        rasterized=True)
lim = [M_true.min() - 0.005, M_true.max() + 0.005]
ax.plot(lim, lim, color=P.INK, lw=1)
ax.set_xlabel("MuJoCo M(q) entries (kg m$^2$)")
ax.set_ylabel("DeLaN M(q) entries (kg m$^2$)")
ax.set_title("Inertia matrix")
ax = axes[1]
ax.plot(g_true.ravel(), g_hat.ravel(), ".", ms=2, color=P.STYLE["DeLaN"]["color"], rasterized=True)
lim = [g_true.min() - 0.05, g_true.max() + 0.05]
ax.plot(lim, lim, color=P.INK, lw=1)
ax.set_xlabel("MuJoCo gravity torque (N m)")
ax.set_ylabel("DeLaN dV/dq (N m)")
ax.set_title("Gravity torque")
ax = axes[2]
x = np.arange(4)
ax.bar(x - 0.2, res["identified"]["coulomb_learned"], 0.18, color=P.STYLE["DeLaN"]["color"], label="Coulomb F_c, learned")
ax.bar(x + 0.0, res["identified"]["viscous_learned"], 0.18, color="#9ec5f4", label="viscous D, learned")
ax.hlines(0.1, -0.5, 3.5, color=P.INK, lw=1)
ax.annotate("MuJoCo frictionloss = 0.1 N m (damping = 0)", (3.5, 0.1), xytext=(0, 4), textcoords="offset points",
            ha="right", fontsize=8, color=P.MUTED)
ax.set_xticks(x - 0.1, [f"Joint {j + 1}" for j in x])
ax.set_ylabel("N m  /  N m s/rad")
ax.set_ylim(0, 0.125)
ax.set_title("Friction parameters")
ax.grid(axis="x", visible=False)
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.25))
fig.suptitle("Parameters identified by DeLaN (3,000 test states)", y=1.04, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig07_identified_parameters")
