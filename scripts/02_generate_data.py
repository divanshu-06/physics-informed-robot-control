"""Generate the datasets (train / val / test / test_fast).

    python scripts/02_generate_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx.data import DATA_DIR, generate_split  # noqa: E402
from omx.sim import Arm  # noqa: E402

T = 8.0  # s per trajectory (800 samples at 100 Hz)
SPLITS = {            # name: (trajectories, seed, speed factor)
    "train": (50, 1, 1.0),
    "val": (8, 2, 1.0),
    "test": (15, 3, 1.0),
    "test_fast": (15, 4, 2.0),   # same motions twice as fast: outside the training range
}

if __name__ == "__main__":
    arm = Arm()
    DATA_DIR.mkdir(exist_ok=True)
    summary = {}
    for name, (n_traj, seed, speed) in SPLITS.items():
        data, info = generate_split(arm, n_traj, T, seed, speed)
        np.savez_compressed(DATA_DIR / f"{name}.npz", **data)
        v = data["valid"]
        info.update(
            samples=int(v.size), valid_samples=int(v.sum()),
            q_min=data["q"][v].min(0).round(3).tolist(), q_max=data["q"][v].max(0).round(3).tolist(),
            qd_abs_max=np.abs(data["qd"][v]).max(0).round(3).tolist(),
            qd_abs_p99=np.percentile(np.abs(data["qd"][v]), 99, axis=0).round(3).tolist(),
            qdd_abs_p99=np.percentile(np.abs(data["qdd"][v]), 99, axis=0).round(2).tolist(),
            tau_abs_max=np.abs(data["tau"][v]).max(0).round(3).tolist(),
            tau_saturated_fraction=float((np.abs(data["tau"][v]) >= 4.1 - 1e-9).any(-1).mean()),
            tracking_rmse_rad=float(np.sqrt(((data["q"] - data["q_ref"]) ** 2).mean())),
        )
        summary[name] = info
        print(name, json.dumps(info))
    tr_max = np.array(summary["train"]["qd_abs_max"])
    fast = np.load(DATA_DIR / "test_fast.npz")
    out = (np.abs(fast["qd"][fast["valid"]]) > tr_max).any(-1).mean()
    summary["test_fast"]["fraction_outside_training_speed"] = float(out)
    print("fraction of test_fast samples faster than any training sample:", round(float(out), 3))
    (DATA_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
