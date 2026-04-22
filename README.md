# 2D Room Thermal Simulator

A GPU-accelerated 2D transient thermal simulation of a room, built using the **Finite Difference Method (FDM)** to solve the convection–diffusion equation. The project models heat transfer from internal sources (occupants, electronics) and cooling from AC vents, and includes optimization tools to find the best vent placement.

---

## Features

- **PDE Solver**: Explicit FDM for the 2D transient convection–diffusion equation
- **Physics Modules**: Configurable heat sources and directional AC cooling vents
- **GPU Acceleration**: Core computation runs on CuPy (CUDA) arrays
- **Real-time Visualization**: Live heatmap rendered with Matplotlib
- **Optimization**:
  - GPU-batched grid search over all candidate wall positions
  - Bayesian optimization (Gaussian Process) for continuous parameter tuning

---

## Governing Equation

The simulation solves the 2D transient convection–diffusion equation:

```
∂T/∂t + u ∂T/∂x + v ∂T/∂y = α(∂²T/∂x² + ∂²T/∂y²) + Q
```

Where:
- `T` — temperature field
- `u, v` — prescribed airflow velocities
- `α` — thermal diffusivity
- `Q` — heat source term

---

## Project Structure

```
room-thermal-simulator/
├── main.py                          # Simulation entry point
├── requirements.txt
├── .gitignore
│
├── solver/
│   ├── grid.py                      # Grid initialization
│   ├── diffusion.py                 # FDM heat diffusion solver
│   └── convection.py                # Upwind convection scheme
│
├── physics/
│   ├── boundary_conditions.py       # Insulated (Neumann) wall BCs
│   ├── heat_sources.py              # Gaussian heat source models
│   └── cooling_unit.py              # Directional AC vent model
│
├── utils/
│   └── metrics.py                   # Thermal performance metrics
│
├── optimization/
│   ├── grid_search.py               # Batched GPU grid search
│   └── bayesian_optimizer.py        # Gaussian Process optimization
│
└── results/                         # Saved .npy output files (git-ignored)
```

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU
- CUDA Toolkit 12.x

### Setup

```bash
git clone https://github.com/your-username/room-thermal-simulator.git
cd room-thermal-simulator
pip install -r requirements.txt
```

> **Note:** Install the `cupy` package matching your CUDA version.  
> See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for details.

---

## Usage

### Run the simulation

```bash
python main.py
```

This launches the real-time heatmap and saves the final temperature field and metrics to `results/`.

### Run grid search optimization

```bash
python -m optimization.grid_search
```

Evaluates all candidate wall positions in parallel GPU batches and prints the best configuration.

### Run Bayesian optimization

```bash
python -m optimization.bayesian_optimizer
```

Uses Gaussian Process regression to find the optimal vent position with fewer evaluations than the grid search.

---

## Configuration

Key simulation parameters are defined as constants at the top of each script:

| Parameter     | Default | Description                        |
|---------------|---------|------------------------------------|
| `NX`, `NY`    | 100     | Grid dimensions (cells)            |
| `DX`          | 0.1     | Grid spacing (m)                   |
| `DT`          | 0.001   | Time step (s)                      |
| `ALPHA`       | 0.15    | Thermal diffusivity (m²/s)         |
| `STEPS`       | 2000    | Number of simulation steps         |
| `U`, `V`      | 1.5     | Airflow velocity components (m/s)  |
| `TARGET_TEMP` | 24.0    | Comfort target temperature (°C)    |

Heat sources and AC configurations are defined as lists of dicts in `main.py` and can be freely modified.

---

## Outputs

After running `main.py`, the following files are saved to `results/`:

- `temperature_final.npy` — Final 2D temperature field
- `metrics.npy` — Time series of max temperature, average temperature, and variance

---

## Optimization Scoring

Both optimization methods minimize a weighted composite score:

```
score = 0.5 × variance + 0.4 × max_temp + 0.1 × |avg_temp − TARGET|
```

This penalizes thermal non-uniformity, high peak temperatures, and deviation from the comfort target.

---

## Technical Notes

- The diffusion solver uses the explicit forward-Euler scheme. Ensure numerical stability by satisfying the CFL condition: `α × dt / dx² ≤ 0.25`
- The convection solver uses a first-order upwind scheme to prevent spurious oscillations
- Boundary conditions are insulated (zero normal heat flux) on all four walls
- The grid search runs simulations in batches of 32 on the GPU for throughput
