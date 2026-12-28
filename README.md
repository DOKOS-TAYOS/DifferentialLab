<div align="center">

![DifferentialLab Logo](images/DifferentialLab_logo.png)

# DifferentialLab

Desktop numerical lab for ODEs, vector ODEs, difference equations, scalar 2D/3D PDEs,
vector 2D PDEs, function transforms, and specialized scientific simulation workflows.

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](license.md)
[![Status](https://img.shields.io/badge/status-Production%2FStable-brightgreen.svg?style=for-the-badge)](https://github.com/DOKOS-TAYOS/DifferentialLab)
[![CI](https://github.com/DOKOS-TAYOS/DifferentialLab/actions/workflows/python-app.yml/badge.svg)](https://github.com/DOKOS-TAYOS/DifferentialLab/actions/workflows/python-app.yml)

[Documentation](docs/index.md) |
[Report Bug](https://github.com/DOKOS-TAYOS/DifferentialLab/issues) |
[Request Feature](https://github.com/DOKOS-TAYOS/DifferentialLab/issues)

</div>

## Current State

- Python: `>=3.12`
- Package name: `differential-lab`
- GUI: Tkinter/ttk with embedded Matplotlib figures
- Predefined catalog: 125 equations loaded from YAML
  - 48 ODEs
  - 50 vector ODE systems
  - 10 difference equations
  - 12 2D PDE examples
  - 4 scalar 3D PDE examples
  - 1 coupled Vector PDE example
- Advanced Problems: 10 registered, lazily loaded plugins
- Quality tooling: `pytest`, `ruff`, and a repo-local `pyright` configuration
- Documentation: Sphinx + MyST under `docs/`

## What It Solves

- Scalar ODEs with SciPy IVP integrators, safe terminal/directional events, and a
  dedicated endpoint-BVP backend with shooting retained for true multipoint conditions
- Vector ODE systems with component-aware notation and visualizations
- Difference equations and recurrence systems
- Scalar linear elliptic 2D PDE workflows with rectangular or masked domains,
  structured Dirichlet/Neumann/Robin boundaries, non-duplicated periodic axes,
  component-aware ellipticity validation, and algebraic diagnostics
- Linear strongly elliptic Vector PDE systems in 2D with matrix-valued coupling,
  component-aware boundaries, sparse block assembly, component/magnitude views,
  component/magnitude spatial axis sweeps, and
  Cartesian quiver, stream, and radial/tangential visualizations for exactly
  two-component systems
- Scalar linear elliptic PDEs on rectangular 3D grids with all six second-order
  coefficients, Dirichlet/Neumann/Robin faces, periodic axes, sparse diagnostics,
  pre-run memory advice, selectable coordinate-labelled orthogonal result slices, and
  selectable spatial axis sweeps
- Cartesian scalar PDE views plus polar re-sampling for visualization; coordinate transforms
  are display-only and never alter the solved equation
- Function transforms: Fourier, Laplace, Taylor, Hilbert, and Z-transform
- Advanced Problems subsystem with specialized models, custom UI, solvers, diagnostics, and result dialogs

## Core Features

- Predefined equation catalog in `src/config/equations/*.yaml`; [preset validation and model references](docs/catalog-validation.md)
- Safe expression parsing with AST validation
- Unified `f[...]` notation (`f[0]`, `f[1]`, `f[i,k]`)
- Interactive result dialogs with derivative/component selection and dynamic redraw; compact controls and mathematical plot labels
- CSV and JSON data exports, static figure export through the Matplotlib toolbar, and MP4 export from animated views
- Environment-backed configuration through `.env` and the in-app `Settings` dialog
- Rotating application logs with optional console output

## Security

- Report security issues privately using [SECURITY.md](SECURITY.md).
- Local `.env`, generated outputs, update-check state, logs, caches, and virtual environments
  are ignored by git.
- GitHub checks include Dependabot, CodeQL default setup, and a weekly Python dependency audit.

## Advanced Problems

`Advanced Problems` is a ten-plugin subsystem. Internally, its Python package
is named `complex_problems`; each plugin provides its own configuration dialog,
solver, structured result, and result dialog.

Gravitational N-Body Dynamics adds curated Figure-eight, Lagrange equilateral, and
Pythagorean three-body studies plus configurable 2D/3D systems of 2--100 point masses.
It uses self-consistent user-selected units; positive softening epsilon is explicitly
the Plummer-softened model, while epsilon zero is exact Newtonian point gravity.

Fermi-Pasta-Ulam-Tsingou Experiment is a dedicated fixed-end alpha/beta chain workflow.
It uses Velocity Verlet for recommended long-time exploration and offers legacy RK4 for
historical comparison. Its exact nonlinear Hamiltonian is distinct from the linear
normal-mode energy diagnostic; the result notebook includes modal recurrence fidelity,
entropy/participation, strain structures, phase space, and sequential recurrence scaling.

Current modules:

- `coupled_oscillators`: 1D coupled oscillator chains and FPUT-style variants
- `membrane_2d`: 2D nonlinear membrane lattice
- `nonlinear_waves`: NLSE and KdV pseudo-spectral propagation
- `schrodinger_td`: 1D/2D time-dependent Schrodinger solver
- `antenna_radiation`: far-field patterns and antenna metrics
- `aerodynamics_2d`: 2D incompressible obstacle-flow approximations
- `aerodynamics_3d`: incompressible 3D structured-grid flow in a periodic Cartesian domain with immersed/penalized obstacles and 3D vector, streamline, and slice visualization
- `pipe_flow`: steady and transient 1D pipe-flow models
- `gravitational_n_body`: softened Newtonian N-body dynamics and orbit diagnostics
- `fput_experiment`: dedicated Fermi-Pasta-Ulam-Tsingou recurrence and strain studies

## Requirements

- Python `>=3.12` (3.14 recommended for new environments)
- Windows 10/11, macOS, or Linux
- Tkinter available in the Python runtime
- A virtual environment named `.venv` is the expected local setup

## Quick Start

### Clone and install locally

The project requires Python 3.12 or newer, Git, and a Python build with Tkinter. For new environments, prefer a maintained Python 3.14 interpreter; keep an existing supported environment until the new one is verified.
Clone it and run the project-local setup script; no global Python package
installation is needed.

Windows PowerShell:

```powershell
git clone https://github.com/DOKOS-TAYOS/DifferentialLab.git
Set-Location DifferentialLab
bin\setup.bat
```

Linux:

```bash
git clone https://github.com/DOKOS-TAYOS/DifferentialLab.git
cd DifferentialLab
chmod +x bin/setup.sh bin/run.sh
./bin/setup.sh
```

The setup script creates `.venv`, installs the app and copies `.env.example` to
`.env` if needed. On Linux it checks Tkinter and may offer to install the
system package through `sudo`; install Python 3.12 or newer, its matching virtual-environment support, and Tkinter
with your distribution's package manager first if you prefer to manage system
packages yourself. The separate `install.sh`/`install.bat` helpers also clone
the project and may create launchers or shortcuts; the commands above make the
clone and setup steps explicit.

### Run the application

Windows:

```bat
bin\run.bat --dev
```

Linux:

```bash
./bin/run.sh --dev
```

`--dev` keeps startup errors visible in the terminal. Close the app window or
press `Ctrl+C` in that terminal to stop it. The Linux/macOS default
`./bin/run.sh` mode runs in the background; use `--dev` for a foreground first
run. For an existing clone, rerun `bin\setup.bat` on Windows or
`./bin/setup.sh` on Linux, then launch it again.

### First numerical solve

In **Solve Equation**, select the predefined **Exponential Growth / Decay**
problem. It implements `f' = kf`; keep `k = 0.5` and the initial value
`f(0) = 1`, then set the domain to `[0, 2]` and solve. The exact solution is
`f(x) = exp(0.5 x)`, so the value at `x = 2` should be close to
`exp(1) = 2.71828`. This gives a simple reference for checking the numerical
result and the exported CSV.

### Microsoft Store edition

This README describes the source repository and its Python installation. The
Microsoft Store edition is a separate distribution; these clone and setup
commands do not install or update it. Use the Store to manage that edition.

### Optional installer scripts

The installer helpers clone the repository and prepare it for first use:

```bat
install.bat
```

```bash
chmod +x install.sh
./install.sh
```

They may offer to install missing system packages; decline that prompt unless
you want the script to use the operating system package manager. On Linux, the
helper also attempts to create application-menu and Desktop launchers.

### Existing clone

Windows:

```bat
bin\setup.bat
bin\run.bat
```

Linux/macOS:

```bash
./bin/setup.sh
./bin/run.sh
```

The setup and run scripts use the project-local `.venv` directly, so you do not
need to activate it first. Manual activation remains useful for development
commands you run yourself. Running `./bin/run.sh` uses the project's Python
interpreter and installed entry point, avoiding mismatches
from accidentally using the system Python. On Linux, `install.sh` adds an
application-menu launcher and a Desktop launcher when the configured XDG Desktop
directory exists and is enabled. In XFCE, look for DifferentialLab in the
Applications menu even if no Desktop icon appears.

If the Linux/macOS setup reports a dependency conflict, or the app reports an
import error, run these diagnostics from the project directory:

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pip show numpy scipy matplotlib
./bin/run.sh --dev
```

Setup already runs `pip check` after installing the app on Linux/macOS and stops
if the check fails. The check verifies declared dependencies, not all runtime
compatibility. Use the foreground traceback to diagnose any remaining errors;
see the [FAQ](docs/faq.md) for launcher and installation troubleshooting.

For development dependencies:

```bat
bin\setup.bat --dev
```

or on Linux/macOS:

```bash
./bin/setup.sh --dev
```

Manual run from an activated environment (activation is optional when using
the project scripts above):

```bash
python src/main_program.py
```

Installed console entry point:

```bash
differential-lab
```

## Documentation

- [Documentation Home](docs/index.md)
- [Getting Started](docs/getting-started.md)
- [User Guide](docs/user-guide.md)
- [Complex Problems Guide](docs/complex-problems.md)
- [Configuration Reference](docs/configuration.md)
- [Architecture](docs/architecture.md)
- [Developer Guide](docs/developer-guide.md)
- [Testing](docs/testing.md)
- [API Reference](docs/api/index.md)

To build docs locally:

```bash
pip install -e ".[docs]"
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Output directory: `docs/_build/html/`.

## Development

Install development dependencies:

```bash
pip install -e ".[dev]"
```

Recommended checks before sharing changes:

```bash
ruff check . --fix
ruff format .
pytest
pyright
python -m pip_audit
```

Run `pyright` when it is installed in your environment.

Contribution guide: [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT License. See [license.md](license.md).

Asset provenance and attribution notes: [NOTICE](NOTICE).

Third-party licenses: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Citation metadata: [CITATION.cff](CITATION.cff).
