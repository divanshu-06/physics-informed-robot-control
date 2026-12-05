"""Quick demo with the trained weights (no data generation or training needed).

    python scripts/demo.py                       # all models, nominal figure-8, prints a table
    python scripts/demo.py --case fast           # 2x faster figure-8
    python scripts/demo.py --case payload        # unknown 100 g payload
    python scripts/demo.py --model DeLaN --view  # watch it in the MuJoCo viewer (needs a display)

Runs in about a minute on a laptop CPU.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx.control import make_reference, metrics, track  # noqa: E402
from omx.evaluate import get_models  # noqa: E402
from omx.sim import CTRL_DT, Arm  # noqa: E402

CASES = {"nominal": (3.5, 0.0), "fast": (1.8, 0.0), "payload": (3.5, 0.1)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=list(CASES), default="nominal")
    ap.add_argument("--model", default=None,
                    help='one model, e.g. "DeLaN" or "Black-box MLP (10k)"; default: all')
    ap.add_argument("--view", action="store_true", help="replay the run in the MuJoCo viewer")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)

    period, payload = CASES[args.case]
    nominal = Arm()
    ref = make_reference(nominal, period)           # the reference never knows the payload
    arm = Arm(payload_mass=payload)
    models = get_models(nominal)                    # trained on 40k samples, seed 0
    if args.model:
        models = {args.model: models[args.model]}

    print(f"Figure-8 tracking, case '{args.case}' (lap {period} s, payload {payload * 1000:.0f} g)\n")
    print(f"{'model':22s} {'end-effector RMSE':>18s} {'max error':>10s} {'RMS torque':>11s}")
    runs = {}
    for name, model in models.items():
        run = track(arm, model, ref, n_periods=2)
        m = metrics(run, ref)
        runs[name] = run
        print(f"{name:22s} {m['ee_rmse_mm']:15.2f} mm {m['ee_max_mm']:7.2f} mm {m['torque_rms']:8.3f} N m")

    if args.view:
        import mujoco.viewer
        name = args.model or "DeLaN"
        run = runs[name]
        with mujoco.viewer.launch_passive(arm.m, arm.d) as v:
            for q in run["q"]:
                arm.reset(q)
                v.sync()
                time.sleep(CTRL_DT)
                if not v.is_running():
                    break
