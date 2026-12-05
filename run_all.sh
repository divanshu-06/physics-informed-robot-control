#!/usr/bin/env bash
# Reproduces every dataset, weight file, number and figure. About 40 min on 2 CPU cores.
set -e
export MUJOCO_GL=${MUJOCO_GL:-egl}
python scripts/02_generate_data.py
python scripts/01_sanity_checks.py
python scripts/03_train.py
python scripts/04_open_loop.py
python scripts/05_closed_loop.py
python scripts/06_render_demo.py
python scripts/07_summary.py
