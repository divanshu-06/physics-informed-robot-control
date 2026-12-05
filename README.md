# Physics-Informed Deep Learning for Robot Control

**Deep Lagrangian Networks for computed-torque control of a 4-DOF manipulator (OpenMANIPULATOR-X) in MuJoCo**

![The arm tracking a figure-8 with the learned DeLaN model; right: end-effector path](assets/demo.gif)

We learn a robot arm's dynamics from data with a **Deep Lagrangian Network (DeLaN)**, a neural network constrained to obey the Euler–Lagrange equations of motion. We then use the learned model to control the arm. Compared with plain neural networks of the same size, the physics-informed model:

- needs **10× less data** to reach the accuracy of the exact physics model,
- is **1.4–1.7× more accurate** on motions faster than anything in its training data,
- tracks a figure-8 **1.7–3.3× more precisely** in closed-loop control,
- recovers the joint friction to **within 3%**, without being told it.

---

## Results at a glance

| | Black-box MLP (same size) | **DeLaN** |
|---|---:|---:|
| Torque error with only 800 training samples | 0.162 N·m | **0.043 N·m** (3.8× lower) |
| Samples needed to reach the exact model's accuracy | ~40,000 | **~4,000** |
| Torque error on motion faster than training | 0.035 N·m | **0.024 N·m** |
| 2 s simulation error at 2× speed | 0.44 rad | **0.26 rad** |
| Figure-8 tracking error, nominal / fast | 1.29 / 3.71 mm | **0.70 / 1.12 mm** |
| Learned Coulomb friction (true: 0.1 N·m) | — | **0.097–0.099 N·m** |

<p align="center"><img src="figures/fig05_data_efficiency.png" width="100%" alt="Error against training-set size: DeLaN is far more accurate with little data"></p>

<p align="center"><img src="figures/fig09_tracking_metrics.png" width="100%" alt="Figure-8 tracking error and torque effort for every model"></p>

**Where it doesn't win:** with all 40,000 samples and in-range motion, the plain network is slightly more accurate one step ahead. MuJoCo's stick-slip joint friction is sharper than DeLaN's smooth friction model, and a free-form network can fit it. With an unknown 100 g payload, every fixed model, the exact one included, ends up ~20 mm off. All numbers are in [`results/summary.md`](results/summary.md).

---

## How it works

A robot arm obeys the equation of motion

```
τ = M(q) q̈ + C(q, q̇) q̇ + g(q) + τ_f(q̇)
```

where τ is the joint torques, M the inertia matrix, C the Coriolis/centrifugal terms, g gravity and τ_f friction.

A plain neural network learns τ directly from (q, q̇, q̈). DeLaN instead learns the **physical ingredients** and lets the physics combine them:

| Part | What it learns | Built-in guarantee |
|---|---|---|
| **L-net** (8→64→64→10) | Lower-triangular L(q); then M(q) = L Lᵀ + εI | Inertia matrix always symmetric positive definite |
| **V-net** (8→64→64→1) | Potential energy V(q); gravity g = ∂V/∂q | Gravity is conservative |
| **Friction** (8 parameters) | τ_f = D q̇ + F_c tanh(q̇ / 0.02) | D, F_c ≥ 0, so friction only dissipates energy |
| **Euler–Lagrange via autodiff** | Coriolis terms from M, with no extra parameters | Exact physical structure |

The inertia matrix, energy and friction are **never given as labels**: the network sees only torques and accelerations. The same 10,195-parameter model gives both **inverse dynamics** (torque for a desired motion, used by the controller) and **forward dynamics** (motion for a given torque, used for simulation).

**Controller:** computed-torque control, τ = model.inverse(q, q̇, q̈_d + K_d ė + K_p e), at 100 Hz, tracking an end-effector figure-8 found by inverse kinematics.

### Models compared

| Model | Description |
|---|---|
| Analytical (URDF) | Euler–Lagrange model from the robot's description file (link parameters only) |
| Analytical (full) | The same + motor rotor inertia + friction: the best-case reference |
| Black-box MLP | 3×128 ReLU network, 36k parameters per direction |
| Black-box MLP (10k) | Same, shrunk to DeLaN's size: 10k parameters per direction |
| **DeLaN** | Physics-structured network, 10k parameters for both directions |

The URDF-only model **fails** (~80 mm error): the motors' rotor inertia, which a URDF doesn't contain, is 95% of this arm's inertia.

### Setup

- **Robot:** ROBOTIS OpenMANIPULATOR-X (4 arm joints) in MuJoCo via dm_control. Position servos replaced by torque motors (±4.1 N·m); gripper locked.
- **Data:** a PD controller tracks random multi-sine joint paths, with random torque perturbations. 40k training samples at 100 Hz, plus a test set at the same speed and one at 2× speed (out of range).
- **Protocol:** 4 training-set sizes × 3 seeds × 5 networks = 60 trained networks.

---

## Quick start

Python 3.10–3.12.

```bash
git clone https://github.com/divanshu-06/physics-informed-robot-control.git
cd physics-informed-robot-control
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the demo with the included trained weights (~1 minute, CPU):**

```bash
python scripts/demo.py                         # all models, nominal figure-8
python scripts/demo.py --case fast             # 2x faster
python scripts/demo.py --case payload          # unknown 100 g payload
python scripts/demo.py --model DeLaN --view    # watch it in the MuJoCo viewer
```

The demo uses the seed-0 models and 2 laps, so its numbers differ slightly from the tables above (mean of 3 seeds, 4 laps).

**Reproduce everything from scratch (~40 min on 2 CPU cores, no GPU):**

```bash
export MUJOCO_GL=egl          # Linux without a display only
./run_all.sh
```

| Step | Command | Output |
|---|---|---|
| Generate data | `python scripts/02_generate_data.py` | `data/` |
| Sanity checks and analytical-model validation | `python scripts/01_sanity_checks.py` | `results/sanity.json`, Fig. 1 |
| Train all networks | `python scripts/03_train.py` (`--quick` for one seed) | `weights/` |
| Prediction evaluation | `python scripts/04_open_loop.py` | Fig. 2–7 |
| Closed-loop tracking | `python scripts/05_closed_loop.py` | Fig. 8–9 |
| Demo video | `python scripts/06_render_demo.py` | `figures/demo_delan.mp4`, Fig. 10 |
| Results tables | `python scripts/07_summary.py` | `results/summary.md` |

---

## Repository layout

```
omx/
  lagrangian.py   Euler–Lagrange dynamics by autodiff: AnalyticalArm and DeLaN
  nets.py         black-box MLPs, training loop, weight loading
  sim.py          builds the torque-actuated MuJoCo model, simulation wrapper
  data.py         excitation trajectories and dataset generation
  control.py      figure-8 reference (inverse kinematics) and computed-torque controller
  evaluate.py     rollouts and error metrics
  plotting.py     figure style
scripts/          numbered pipeline steps and demo.py
weights/          60 trained networks (PyTorch state dicts + metadata)
results/          all metrics (JSON) and summary.md
figures/          all figures (PNG) and the demo video
models/           generated MuJoCo XML
third_party/      ROBOTIS OpenMANIPULATOR-X model (Apache-2.0, unchanged)
```

## Figures

| | |
|---|---|
| ![](figures/fig01_analytical_validation.png) Analytical model vs MuJoCo | ![](figures/fig03_rollout_error.png) Rollout error vs horizon |
| ![](figures/fig07_identified_parameters.png) Parameters identified by DeLaN | ![](figures/fig08_tracking_paths.png) End-effector paths |

---

## Team

Course project for Robotics (ECE670/CSE633), IIIT-Delhi, Monsoon 2026, under Dr. Sayan Basu Roy.

Divanshu Jain · Parth Choyal · Keshav Singh · Varun Agarwal

## References

- M. Lutter, C. Ritter, J. Peters. *Deep Lagrangian Networks: Using Physics as Model Prior for Deep Learning.* ICLR 2019.
- M. Lutter, J. Peters. *Combining Physics and Deep Learning to Learn Continuous-Time Dynamics Models.* IJRR 2023.
- N. Gruver et al. *Deconstructing the Inductive Biases of Hamiltonian Neural Networks.* ICLR 2022.
- E. Todorov, T. Erez, Y. Tassa. *MuJoCo: A Physics Engine for Model-Based Control.* IROS 2012.
- Y. Tassa et al. *DeepMind Control Suite.* 2018.

The DeLaN implementation is written from the paper; no code from the authors' repository is used. Robot model: [ROBOTIS MuJoCo Menagerie](https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie) (Apache-2.0).

## License

MIT; see [LICENSE](LICENSE). The robot model in `third_party/` keeps its own Apache-2.0 license.
