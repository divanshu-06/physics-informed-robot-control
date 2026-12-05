"""Train DeLaN and the black-box MLPs for every training-set size and seed.

    python scripts/03_train.py                  # full grid (4 sizes x 3 seeds x 3 networks)
    python scripts/03_train.py --quick          # one seed, full data only
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx.data import flat, load_split  # noqa: E402
from omx.lagrangian import DeLaN  # noqa: E402
from omx.nets import BlackBox, data_stats, run_name, save_model, train_model  # noqa: E402

SIZES = [1, 5, 15, 50]      # training trajectories: 2 %, 10 %, 30 %, 100 % of 50 (800 samples each)
SEEDS = [0, 1, 2]
KINDS = ["delan", "mlp_forward", "mlp_inverse", "mlps_forward", "mlps_inverse"]
STEPS = {k: 10000 for k in KINDS}
WIDTH = {"mlp": 128, "mlps": 66}   # mlps: parameter-matched to DeLaN (10,234 vs 10,195 parameters)


def run(job):
    kind, n_traj, seed, steps = job
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = flat(load_split("train"), n_traj)
    val = flat(load_split("val"))
    stats = data_stats(train)
    meta = dict(kind=kind, n_traj=n_traj, n_samples=int(train["q"].shape[0]), seed=seed, stats=stats)
    if kind == "delan":
        # fixed output scales from the data: torque / acceleration ~ inertia, torque ~ potential
        meta["m_scale"] = float(np.mean(stats["tau"]) / np.mean(stats["qdd"]))
        meta["v_scale"] = float(np.mean(stats["tau"]))
        model = DeLaN(m_scale=meta["m_scale"], v_scale=meta["v_scale"])
    else:
        family, direction = kind.split("_")
        meta["width"], meta["depth"] = WIDTH[family], 3
        model = BlackBox(direction, stats, width=WIDTH[family], depth=3)
    t0 = time.time()
    best, hist = train_model(model, train, val, stats, steps=steps, seed=seed)
    meta.update(val_loss=best, train_seconds=round(time.time() - t0, 1), history=hist,
                n_params=sum(p.numel() for p in model.parameters() if p.requires_grad), steps=steps)
    name = run_name(kind, n_traj, seed)
    save_model(model, name, meta)
    return f"{name:26s} val {best:.5f}  {meta['train_seconds']:6.1f} s  {meta['n_params']} params"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--kinds", nargs="+", default=KINDS, choices=KINDS,
                    help="networks to train, e.g. --kinds mlps_forward mlps_inverse")
    args = ap.parse_args()
    sizes, seeds = ([50], [0]) if args.quick else (SIZES, SEEDS)
    jobs = [(k, n, s, STEPS[k]) for n in sizes for s in seeds for k in args.kinds]
    with Pool(args.procs) as pool:
        for line in pool.imap_unordered(run, jobs):
            print(line, flush=True)
