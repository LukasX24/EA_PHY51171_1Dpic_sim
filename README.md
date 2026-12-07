# 1D1V Electrostatic Particle-In-Cell (PIC) Plasma Simulation

A modular, reproducible 1D1V electrostatic Particle-In-Cell (PIC) Vlasov-Poisson solver implemented in Python. The codebase benchmarks linear plasma waves (cold Langmuir oscillations, warm Bohm-Gross dispersion, collisionless Landau damping), quantifies numerical discretization artifacts ($\mathcal{O}(\Delta t^2)$ energy conservation, finite-grid numerical heating, B-spline shape orders NGP/CIC/TSC/PCS, $N_{\text{ppc}}$ shot noise), and simulates nonlinear kinetic beam-plasma instabilities (Two-Stream and Bump-on-Tail).

## Project Structure

pic1d_project/
├── pyproject.toml             # Package configuration & dependencies
├── Makefile                   # Automation shortcuts (`make test`, `make data`, `make figures`, `make report`)
├── production/
│   ├── pic1d/                 # Core physics library (installable via `pip install -e .`)
│   │   ├── solver.py          # B-spline charge deposition/interpolation & spectral FFT Poisson solvers
│   │   ├── initializers.py    # Deterministic quiet-start & stochastic particle initializers
│   │   ├── engine.py          # Unified Leapfrog time-stepping engine & synchronized diagnostics
│   │   └── diagnostics.py     # FFT frequency extractor, plateau growth-rate fitter, Vlasov dispersion roots
│   ├── run_benchmarks.py      # Generates results/bench1_cold.npz, bench2_bohm_gross.npz, bench3_landau.npz
│   ├── run_diagnostics.py     # Generates results/diag1_dt.npz, diag2_heat.npz, diag3_shape.npz, diag4_ppc.npz
│   └── run_instabilities.py   # Generates results/instab_twostream.npz, instab_sweep.npz, instab_bot.npz
├── results/                   # Auto-generated numerical archives (.npz) with parameter metadata
├── analysis/
│   ├── report.mplstyle        # Unified Matplotlib publication stylesheet
│   ├── plot_benchmarks.py     # Generates figures/bench*.pdf
│   ├── plot_diagnostics.py    # Generates figures/diagnostics_summary.pdf
│   ├── plot_instabilities.py  # Generates figures/instab*.pdf & figures/numbers.tex
│   └── explorers.py           # Interactive ipywidgets phase-space explorer & MP4 exporter
├── figures/                   # Auto-generated vector PDF plots and LaTeX macro values
├── tests/                     # Automated unit & physics verification tests (`pytest`)
├── design/
│   └── exploration.ipynb      # Lightweight interactive visualization notebook
└── report/
    └── main.tex               # Final LaTeX report importing figures/*.pdf and figures/numbers.tex


## 1. Environment Setup & Installation

Create and activate a virtual environment, then install the `pic1d` package in editable mode:

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev]"


## 2. Running Automated Verification Tests

Verify charge neutrality, spectral Poisson exactness, momentum conservation across B-spline orders (0–3), second-order $\mathcal{O}(\Delta t^2)$ Leapfrog energy scaling, and analytical Vlasov-Poisson dispersion limits:

pytest -v
*(Or run `make test`.)*

## 3. Reproducing Simulation Data (`production/` $\to$ `results/`)

Execute the full simulation suite to generate all numerical `.npz` archives in `results/` (~4–6 minutes total):

make data

Alternatively, run individual suites separately:

* **Linear Wave Benchmarks** (Cold Plasma, Bohm-Gross, Landau Damping):
python production/run_benchmarks.py

* **Numerical Discretization Diagnostics** ($\Delta t^2$ energy error, numerical heating, shape functions, $N_{\text{ppc}}$ shot noise):
python production/run_diagnostics.py

* **Kinetic Beam-Plasma Instabilities** (Two-Stream, $(k, v_0)$ stability map, Bump-on-Tail):
python production/run_instabilities.py

## 4. Generating Publication Figures & LaTeX Macros (`results/` $\to$ `figures/`)

Generate all vector `.pdf` figures and auto-populate `figures/numbers.tex` (which exports measured slopes and growth rates directly as LaTeX macros):

make figures

Or generate figure sets individually:

python analysis/plot_benchmarks.py
python analysis/plot_diagnostics.py
python analysis/plot_instabilities.py


## 5. Interactive Exploration & Animations

* **Interactive Phase-Space Explorer:** Open `design/exploration.ipynb` in Jupyter/VS Code to scrub through saved phase-space snapshots (`instab_twostream.npz`, `instab_bot.npz`) using `ipywidgets` without re-running simulations.
* **Export MP4 Animations** (requires `ffmpeg`):

python -c "from analysis.explorers import export_mp4_animation; export_mp4_animation('results/instab_twostream.npz', 'figures/twostream.mp4')"



## 6. Compiling the LaTeX Report

Ensure `\input{../figures/numbers.tex}` is included in `report/main.tex`, then build the PDF report:

make report
