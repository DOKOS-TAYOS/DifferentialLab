"""Parameterized contract smoke coverage for registered Advanced Problems."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from complex_problems.aerodynamics_2d.solver import solve_aerodynamics_2d
from complex_problems.aerodynamics_3d.solver import solve_aerodynamics_3d
from complex_problems.antenna_radiation.solver import solve_antenna_radiation
from complex_problems.coupled_oscillators.solver import solve_coupled_oscillators
from complex_problems.fput_experiment.solver import solve_fput
from complex_problems.gravitational_n_body.model import figure_eight_state
from complex_problems.gravitational_n_body.solver import solve_n_body
from complex_problems.membrane_2d.model import build_initial_displacement
from complex_problems.membrane_2d.solver import solve_membrane_2d
from complex_problems.nonlinear_waves.solver import solve_nonlinear_waves
from complex_problems.pipe_flow.solver import solve_pipe_flow
from complex_problems.problem_registry import (
    _REGISTRATIONS,
    ProblemRegistry,
)
from complex_problems.schrodinger_td.solver import solve_schrodinger_td


@dataclass(frozen=True, slots=True)
class _SmokeCase:
    """A low-cost representative solve for one registered plugin."""

    problem_id: str
    solve: Callable[[], object]


def _membrane_task() -> Callable[[], object]:
    """Create the same small stable membrane task used in the dialog."""
    return partial(
        solve_membrane_2d,
        u0=build_initial_displacement(
            nx=8,
            ny=8,
            shape="mode",
            amplitude=0.1,
            sigma=0.2,
            mode_x=1,
            mode_y=1,
            boundary="fixed",
        ),
        t_min=0.0,
        t_max=0.04,
        dt=0.01,
        mass=1.0,
        k_linear=1.0,
        boundary="fixed",
        integrator="verlet",
    )


_SMOKE_CASES: tuple[_SmokeCase, ...] = (
    _SmokeCase(
        "coupled_oscillators",
        partial(
            solve_coupled_oscillators,
            n_oscillators=3,
            masses=1.0,
            k_coupling=1.0,
            t_max=0.1,
            n_points=8,
        ),
    ),
    _SmokeCase("membrane_2d", _membrane_task()),
    _SmokeCase(
        "nonlinear_waves",
        partial(
            solve_nonlinear_waves,
            model_type="nlse",
            x_min=-5.0,
            x_max=5.0,
            nx=32,
            t_min=0.0,
            t_max=0.02,
            dt=0.01,
            profile="sech",
            amplitude=0.2,
            sigma=1.0,
            center=0.0,
            beta2=1.0,
            gamma=1.0,
            initial_phase_k=0.0,
        ),
    ),
    _SmokeCase(
        "schrodinger_td",
        partial(
            solve_schrodinger_td,
            dimension=1,
            x_min=-5.0,
            x_max=5.0,
            nx=32,
            t_min=0.0,
            t_max=0.02,
            dt=0.01,
            hbar=1.0,
            mass=1.0,
            boundary="periodic",
            potential_type="free",
            packet_type="gaussian",
            sigma=0.8,
            x0=0.0,
            k0x=1.0,
        ),
    ),
    _SmokeCase(
        "antenna_radiation",
        partial(solve_antenna_radiation, n_theta=16, n_phi=20),
    ),
    _SmokeCase(
        "aerodynamics_2d",
        partial(
            solve_aerodynamics_2d,
            approximation="stokes",
            nx=24,
            ny=16,
            lx=3.0,
            ly=2.0,
            t_max=0.01,
            dt=0.002,
            sample_every=2,
            rho=1.0,
            nu=0.03,
            u_inf=0.8,
            penalization=0.01,
            obstacle_shape="ellipse",
            obstacle_size_x=0.3,
            obstacle_size_y=0.2,
        ),
    ),
    _SmokeCase(
        "aerodynamics_3d",
        partial(
            solve_aerodynamics_3d,
            approximation="stokes",
            nx=8,
            ny=8,
            nz=8,
            lx=2.0,
            ly=2.0,
            lz=2.0,
            t_max=0.004,
            dt=0.002,
            sample_every=2,
            rho=1.0,
            nu=0.03,
            u_inf=0.8,
            penalization=0.01,
            obstacle_shape="sphere",
            obstacle_diameter=0.5,
        ),
    ),
    _SmokeCase(
        "pipe_flow",
        partial(
            solve_pipe_flow,
            model_type="steady",
            length=10.0,
            nx=24,
            profile="constant",
            d0=0.05,
            d_in=0.05,
            d_out=0.05,
            rho=1000.0,
            mu=1.0e-3,
            roughness=1.0e-5,
            friction_model="auto",
            p_in=2.0e5,
            p_out=1.9e5,
        ),
    ),
    _SmokeCase(
        "gravitational_n_body",
        partial(
            solve_n_body,
            masses=figure_eight_state().masses,
            positions=figure_eight_state().positions,
            velocities=figure_eight_state().velocities,
            t_max=0.1,
            n_points=8,
        ),
    ),
    _SmokeCase(
        "fput_experiment",
        partial(solve_fput, n_particles=4, t_end=0.1, dt=0.01, sample_every=2),
    ),
)


_LAZY_LOADING_CONTRACT_SCRIPT = """
import sys

from complex_problems import PROBLEM_REGISTRY
from complex_problems.problem_registry import (
    _REGISTRATIONS,
    ProblemRegistry,
    get_problem_descriptors,
)

plugin_modules = tuple(registration.module_path for registration in _REGISTRATIONS)


def loaded_plugin_modules() -> set[str]:
    return {module_path for module_path in plugin_modules if module_path in sys.modules}


assert not loaded_plugin_modules()

# Constructing another registry and accessing the public lazy mapping must not
# materialize plugin descriptors.
constructed_registry = ProblemRegistry(_REGISTRATIONS)
lazy_mapping = PROBLEM_REGISTRY
assert constructed_registry is not None
assert lazy_mapping is not None
assert not loaded_plugin_modules()

descriptors = get_problem_descriptors()
assert loaded_plugin_modules() == set(plugin_modules)
assert len(descriptors) == len(plugin_modules) == len(set(descriptors))
assert set(descriptors) == {
    "coupled_oscillators",
    "membrane_2d",
    "nonlinear_waves",
    "schrodinger_td",
    "antenna_radiation",
    "aerodynamics_2d",
    "aerodynamics_3d",
    "pipe_flow",
    "gravitational_n_body",
    "fput_experiment",
}
for descriptor in descriptors.values():
    assert descriptor.id.strip()
    assert descriptor.name.strip()
    assert descriptor.description.strip()
"""


def _assert_finite_arrays(value: object) -> None:
    """Assert every numerical array in a structured solver result is finite."""
    if isinstance(value, np.ndarray):
        assert np.all(np.isfinite(value))
    elif is_dataclass(value) and not isinstance(value, type):
        for result_field in fields(value):
            _assert_finite_arrays(getattr(value, result_field.name))
    elif isinstance(value, dict):
        for nested_value in value.values():
            _assert_finite_arrays(nested_value)
    elif isinstance(value, (tuple, list)):
        for nested_value in value:
            _assert_finite_arrays(nested_value)
    elif isinstance(value, (float, np.floating, int, np.integer, complex, np.complexfloating)):
        assert bool(np.isfinite(value))


def test_registered_plugin_contract_is_lazy_and_valid_in_isolated_interpreter() -> None:
    """The public registry defers all plugin imports until descriptors are requested."""
    repository_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    python_paths = [str(repository_root / "src")]
    if inherited_python_path := environment.get("PYTHONPATH"):
        python_paths.append(inherited_python_path)
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)

    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_LAZY_LOADING_CONTRACT_SCRIPT)],
        cwd=repository_root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_registered_plugin_descriptors_are_unique() -> None:
    """All ten registered plugin descriptors have distinct identifiers."""
    descriptors = ProblemRegistry(_REGISTRATIONS).get_descriptors()

    assert len(descriptors) == len(_REGISTRATIONS) == 10
    assert set(descriptors) == {case.problem_id for case in _SMOKE_CASES}


@pytest.mark.parametrize("case", _SMOKE_CASES, ids=lambda item: item.problem_id)
def test_registered_plugin_representative_solve_returns_finite_structured_output(
    case: _SmokeCase,
) -> None:
    """Each plugin's low-cost representative solve produces finite structured data."""
    result = case.solve()

    assert is_dataclass(result)
    _assert_finite_arrays(result)


@pytest.mark.parametrize("case", _SMOKE_CASES, ids=lambda item: item.problem_id)
def test_registered_plugin_result_round_trip_in_spawned_child(case: _SmokeCase) -> None:
    """Check all ten production advanced solvers return transferable results."""
    from frontend.ui_dialogs.background_task import _ProcessTask

    worker = _ProcessTask(case.solve)
    try:
        worker.start()
        worker.process.join(timeout=30)
        assert not worker.is_alive()
        status, result = worker.read_result()
        assert status == "success", result
        assert is_dataclass(result)
        _assert_finite_arrays(result)
    finally:
        worker.stop_and_close()


def test_fput_scaling_result_round_trip_in_spawned_child() -> None:
    from complex_problems.fput_experiment.solver import solve_fput_recurrence_scaling
    from frontend.ui_dialogs.background_task import _ProcessTask

    values = [0.1, 0.2, 0.3]
    worker = _ProcessTask(
        partial(
            solve_fput_recurrence_scaling,
            sweep_variable="alpha",
            parameter_values=values,
            n_particles=4,
            t_end=0.1,
            dt=0.01,
            sample_every=2,
        )
    )
    try:
        worker.start()
        worker.process.join(timeout=30)
        assert not worker.is_alive()
        status, result = worker.read_result()
        assert status == "success", result
        np.testing.assert_array_equal(result.parameter_values, values)
        # A short run may not exhibit recurrence; missing times are intentional.
        assert np.isfinite(result.max_relative_hamiltonian_drift).all()
    finally:
        worker.stop_and_close()
