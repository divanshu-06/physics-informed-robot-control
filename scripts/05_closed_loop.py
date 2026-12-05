"""Closed-loop task: computed-torque tracking of an end-effector figure-8 with
each model, at nominal speed, at higher speed and with a 100 g payload.

    python scripts/05_closed_loop.py

Writes results/closed_loop.json, results/closed_loop_runs.npz and figures fig08, fig09.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx import plotting as P  # noqa: E402
from omx.control import KD, KP, make_reference, metrics, track  # noqa: E402
from omx.data import flat, load_split  # noqa: E402
from omx.evaluate import get_models  # noqa: E402
from omx.sim import ROOT, Arm  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt = P.plt
P.setup()
SEEDS = [0, 1, 2]
CASES = {                      # name: (period of the figure-8 in s, payload in kg)
    "Nominal": (3.5, 0.0),
    "Fast": (1.8, 0.0),
    "Payload 100 g": (3.5, 0.1),
}

nominal_arm = Arm()
v_train = np.abs(flat(load_split("train"))["qd"]).max(0)
res = {"gains": dict(KP=KP, KD=KD), "cases": {}, "reference": {}}
runs = {}
for case, (period, payload) in CASES.items():
    ref = make_reference(nominal_arm, period)          # the reference does not know the payload
    arm = Arm(payload_mass=payload)
    tt = np.arange(0, ref.duration(2), 0.005)
    res["reference"][case] = dict(
        period_s=period, payload_kg=payload,
        peak_speed=np.abs(ref(tt)[1]).max(0).round(2).tolist(),
        peak_speed_over_training_max=(np.abs(ref(tt)[1]).max(0) / v_train).round(2).tolist())
    res["cases"][case] = {}
    for seed in SEEDS:
        models = get_models(nominal_arm, seed=seed)    # models identified without payload
        for name, model in models.items():
            if name.startswith("Analytical") and seed != SEEDS[0]:
                continue                                # no randomness in the analytical models
            run = track(arm, model, ref)
            res["cases"][case].setdefault(name, []).append(metrics(run, ref))
            if seed == SEEDS[0]:
                runs[(case, name)] = run
        print(case, "seed", seed, "done", flush=True)
    for name, ms in res["cases"][case].items():
        print(f"  {name:20s} EE RMSE {np.mean([m['ee_rmse_mm'] for m in ms]):8.2f} mm   "
              f"torque RMS {np.mean([m['torque_rms'] for m in ms]):.3f} N m")

(ROOT / "results" / "closed_loop.json").write_text(json.dumps(res, indent=1))
np.savez_compressed(ROOT / "results" / "closed_loop_runs.npz",
                    **{f"{c}|{n}|{k}": v for (c, n), r in runs.items() for k, v in r.items() if k != "contact"})

# ---- fig08: end-effector path in the y-z plane --------------------------------
order = P.MODEL_ORDER
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True, sharey=True)
for ax, case in zip(axes, CASES):
    ref = make_reference(nominal_arm, CASES[case][0])
    r0 = runs[(case, order[0])]
    m = ref.settled(r0["t"])
    ax.plot(1e3 * r0["ee_d"][m, 1], 1e3 * r0["ee_d"][m, 2], color=P.INK, lw=4, alpha=0.18, label="reference")
    for name in order:
        r = runs[(case, name)]
        ax.plot(1e3 * r["ee"][m, 1], 1e3 * r["ee"][m, 2], **{**P.line_kw(name), "lw": 1.6})
    ax.set_title(f"{case} (period {CASES[case][0]} s)")
    ax.set_xlabel("y (mm)")
    ax.set_aspect("equal")
axes[0].set_ylabel("z (mm)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08))
fig.suptitle("End-effector path under computed-torque control (after the first period)", y=1.15, x=0.02,
             ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig08_tracking_paths")

# ---- fig09: tracking error and torque effort ------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
x = np.arange(len(CASES))
for ax, key, ylabel, title in ((axes[0], "ee_rmse_mm", "end-effector RMSE (mm)", "Tracking error"),
                               (axes[1], "torque_rms", "RMS joint torque (N m)", "Torque effort")):
    for i, name in enumerate(order):
        vals = [[m[key] for m in res["cases"][c][name]] for c in CASES]
        mean = np.array([np.mean(v) for v in vals])
        xs = x + (i - (len(order) - 1) / 2) * 0.16
        ax.bar(xs, mean, 0.14, color=P.STYLE[name]["color"], label=name)
        lo, hi = np.array([np.min(v) for v in vals]), np.array([np.max(v) for v in vals])
        ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], fmt="none", ecolor=P.INK, elinewidth=1, capsize=2)
        for xi, v, top in zip(xs, mean, hi):
            ax.annotate(f"{v:.2g}" if v < 10 else f"{v:.0f}", (xi, top), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7.5, color=P.MUTED)
    ax.set_xticks(x, list(CASES))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
axes[0].set_yscale("log")
axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
fig.suptitle("Computed-torque tracking of the figure-8 (learned models: mean of 3 seeds, bars = min to max)",
             y=1.04, x=0.02, ha="left", fontweight="bold")
fig.tight_layout()
P.save(fig, "fig09_tracking_metrics")
