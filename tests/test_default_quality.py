"""Regression coverage for meaningful built-in defaults."""

from __future__ import annotations

from math import isfinite

import numpy as np
import pytest

from pipeline import SolverResult, run_solver_pipeline
from solver.equation_parser import (
    get_difference_function,
    get_ode_function,
    get_vector_ode_function,
    parse_pde_3d_residual_expression,
    parse_pde_rhs_expression,
    parse_vector_pde_residual_expressions,
)
from solver.predefined import load_predefined_equations


def _catalog_parameters(key: str) -> dict[str, float]:
    return {
        name: float(info["default"])
        for name, info in load_predefined_equations()[key].parameters.items()
    }


def test_simple_pendulum_default_has_physical_gravity_sign() -> None:
    equation = load_predefined_equations()["simple_pendulum"]
    assert _catalog_parameters("simple_pendulum")["g"] > 0
    function = get_ode_function(
        expression=equation.expression,
        function_name=equation.function_name,
        order=equation.order,
        parameters=_catalog_parameters("simple_pendulum"),
    )
    acceleration = function(0.0, np.asarray(equation.default_initial_conditions))[1]
    assert acceleration < 0.0


def test_allee_default_starts_below_threshold_and_declines() -> None:
    equation = load_predefined_equations()["allee_effect"]
    parameters = _catalog_parameters("allee_effect")
    y0 = equation.default_initial_conditions[0]
    assert y0 != parameters["m"] * parameters["K"]
    function = get_ode_function(
        function_name=equation.function_name,
        order=equation.order,
        parameters=parameters,
    )
    assert function(0.0, np.asarray(equation.default_initial_conditions))[0] < 0.0


def test_laplace_default_preset_solves_to_x() -> None:
    equation = load_predefined_equations()["laplace_2d"]
    conditions = equation.default_boundary_conditions
    result = run_solver_pipeline(
        expression=equation.expression,
        function_name=equation.function_name,
        order=equation.order,
        parameters={},
        equation_name=equation.name,
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        y0=[],
        n_points=11,
        n_points_y=11,
        method="fdm",
        selected_stats=set(),
        equation_type=equation.equation_type,
        variables=equation.variables,
        bc_expressions=[
            conditions[face]["expression"] for face in ("bottom", "top", "left", "right")
        ],
        bc_types=[conditions[face]["type"].lower() for face in ("bottom", "top", "left", "right")],
    )
    assert np.isfinite(result.y).all()
    assert not np.allclose(result.y, 0.0)
    assert result.y[5, 5] == pytest.approx(0.5, abs=1e-12)
    np.testing.assert_allclose(result.y, np.broadcast_to(result.x, result.y.shape), atol=0.03)


def test_manufactured_vector_pde_default_is_nontrivial() -> None:
    equation = load_predefined_equations()["coupled_elliptic_system_2d"]
    result = run_solver_pipeline(
        expression=equation.expression,
        function_name=equation.function_name,
        order=equation.order,
        parameters={},
        equation_name=equation.name,
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        y0=[],
        n_points=11,
        n_points_y=11,
        method="fdm",
        selected_stats=set(),
        equation_type=equation.equation_type,
        variables=equation.variables,
        vector_expressions=equation.vector_expressions,
        vector_components=equation.vector_components,
        bc_expressions=["0", "0", "0", "0"],
        bc_types=["dirichlet"] * 4,
    )
    assert np.isfinite(result.y).all()
    assert not np.allclose(result.y[0], 0.0)
    assert not np.allclose(result.y[1], 0.0)
    assert result.y[0, 5, 5] == pytest.approx(1.0, abs=0.04)
    assert result.y[1, 5, 5] == pytest.approx(-1.0, abs=0.04)


def test_catalog_non_pde_defaults_resolve_and_start_finitely() -> None:
    equations = load_predefined_equations()
    for equation in equations.values():
        if equation.equation_type == "ode":
            function = get_ode_function(
                expression=equation.expression,
                function_name=equation.function_name,
                order=equation.order,
                parameters=_catalog_parameters(equation.key),
            )
            values = function(0.0, np.asarray(equation.default_initial_conditions, dtype=float))
            assert np.isfinite(values).all(), equation.key
        elif equation.equation_type == "vector_ode":
            function = get_vector_ode_function(
                vector_expressions=equation.vector_expressions or [],
                function_name=equation.function_name,
                order=equation.order,
                vector_components=equation.vector_components,
                parameters=_catalog_parameters(equation.key),
            )
            values = function(0.0, np.asarray(equation.default_initial_conditions, dtype=float))
            assert np.isfinite(values).all(), equation.key
        elif equation.equation_type == "difference":
            function = get_difference_function(
                expression=equation.expression,
                function_name=equation.function_name,
                order=equation.order,
                parameters=_catalog_parameters(equation.key),
            )
            assert isfinite(
                function(0, np.asarray(equation.default_initial_conditions, dtype=float))
            ), equation.key
        elif equation.equation_type == "pde":
            function = parse_pde_rhs_expression(
                equation.expression or "0", equation.variables, _catalog_parameters(equation.key)
            )
            assert isfinite(function(*([0.0] * len(equation.variables)))), equation.key
        elif equation.equation_type == "pde_3d":
            function = parse_pde_3d_residual_expression(
                equation.expression or "0", equation.variables, _catalog_parameters(equation.key)
            )
            assert isfinite(
                function(
                    0.0,
                    0.0,
                    0.0,
                    f=0.0,
                    fx=0.0,
                    fy=0.0,
                    fz=0.0,
                    fxx=0.0,
                    fxy=0.0,
                    fxz=0.0,
                    fyy=0.0,
                    fyz=0.0,
                    fzz=0.0,
                )
            ), equation.key
        elif equation.equation_type == "vector_pde":
            function = parse_vector_pde_residual_expressions(
                equation.vector_expressions or [],
                equation.vector_components,
                equation.variables,
                _catalog_parameters(equation.key),
            )
            values = function(
                0.0,
                0.0,
                f=np.zeros(equation.vector_components),
                fx=np.zeros(equation.vector_components),
                fy=np.zeros(equation.vector_components),
                fxx=np.zeros(equation.vector_components),
                fxy=np.zeros(equation.vector_components),
                fyy=np.zeros(equation.vector_components),
            )
            assert np.isfinite(values).all(), equation.key


def _run_catalog_ivp(key: str) -> SolverResult:
    equation = load_predefined_equations()[key]
    return run_solver_pipeline(
        expression=equation.expression,
        function_name=equation.function_name,
        order=equation.order,
        parameters=_catalog_parameters(key),
        equation_name=equation.name,
        x_min=equation.default_domain[0],
        x_max=equation.default_domain[1],
        y0=equation.default_initial_conditions,
        n_points=1000,
        method="RK45",
        selected_stats=set(),
        equation_type=equation.equation_type,
        variables=equation.variables,
        vector_components=equation.vector_components,
        vector_expressions=equation.vector_expressions,
    )


@pytest.mark.parametrize(
    ("key", "bound"),
    [
        ("arneodo", 30.0),
        ("bouali_attractor", 50.0),
        ("four_wing", 10.0),
        ("genesi_attractor", 30.0),
        ("rossler_hyperchaos", 100.0),
        ("qi_chaos", 250.0),
        ("t_system", 100.0),
        ("nose_hoover", 20.0),
    ],
)
def test_corrected_chaotic_presets_complete_their_default_interval(key: str, bound: float) -> None:
    equation = load_predefined_equations()[key]
    result = _run_catalog_ivp(key)
    assert result.metadata["solver_success"]
    assert result.x[-1] == pytest.approx(equation.default_domain[1])
    assert np.isfinite(result.y).all()
    # Highest-derivative augmentation includes the RHS; test the state rows only.
    state = result.y[::2]
    assert np.max(np.abs(state)) < bound
    assert np.ptp(state, axis=1).max() > 0.1


@pytest.mark.parametrize(
    ("key", "state", "expected"),
    [
        ("arneodo", [1.0, 2.0, 3.0], [2.0, 3.0, -5.5]),
        ("bouali_attractor", [2.0, 3.0, 4.0], [3.2, 9.0, 4.8]),
        ("four_wing", [1.0, 2.0, 3.0], [6.2, -3.79, -5.0]),
        ("genesi_attractor", [1.0, 2.0, 3.0], [2.0, 3.0, -14.44]),
        ("rossler_hyperchaos", [1.0, 2.0, 3.0, 4.0], [-5.0, 5.5, 6.0, -1.3]),
        ("qi_chaos", [1.0, 2.0, 3.0], [41.0, 75.0, -6.0]),
        ("t_system", [1.0, 2.0, 3.0], [2.1, 21.6, 0.2]),
        ("sprott_s", [1.0, 2.0, 3.0], [6.0, -1.0, -1.0]),
        ("nose_hoover", [1.0, 2.0, 3.0], [2.0, -7.0, 3.0]),
        ("selkov_glycolysis", [1.0, 2.0], [1.1, -1.6]),
    ],
)
def test_corrected_vector_rhs_reference_values(
    key: str, state: list[float], expected: list[float]
) -> None:
    equation = load_predefined_equations()[key]
    function = get_vector_ode_function(
        vector_expressions=equation.vector_expressions or [],
        function_name=equation.function_name,
        order=equation.order,
        vector_components=equation.vector_components,
        parameters=_catalog_parameters(key),
    )
    np.testing.assert_allclose(function(0.0, np.asarray(state)), expected)


def test_harmonic_well_default_matches_the_analytic_ground_state_shape() -> None:
    result = _run_catalog_ivp("stationary_schrodinger_ho")
    expected = np.exp(-(result.x**2) / 2)
    assert result.metadata["solver_success"]
    np.testing.assert_allclose(result.y[0], expected, atol=1e-6, rtol=0)


@pytest.mark.parametrize("key", ["laplace_2d", "poisson_sin"])
def test_default_scalar_pde_grid_matches_analytic_solution(key: str) -> None:
    from frontend.ui_dialogs.parameters_dialog import _default_pde_grid_points

    equation = load_predefined_equations()[key]
    size = _default_pde_grid_points("pde")
    bc = equation.default_boundary_conditions
    faces = ("bottom", "top", "left", "right")
    result = run_solver_pipeline(
        expression=equation.expression,
        order=equation.order,
        parameters=_catalog_parameters(key),
        equation_name=equation.name,
        x_min=0.0,
        x_max=1.0,
        y_min=0.0,
        y_max=1.0,
        y0=[],
        n_points=size,
        n_points_y=size,
        method="fdm",
        selected_stats=set(),
        equation_type="pde",
        variables=equation.variables,
        bc_expressions=[bc.get(face, {}).get("expression", "0") for face in faces],
        bc_types=["dirichlet"] * 4,
    )
    assert result.y.shape == (100, 100)
    assert result.y_grid is not None
    if key == "laplace_2d":
        expected = np.broadcast_to(result.x, result.y.shape)
        tolerance = 1e-10
    else:
        expected = (
            np.sin(np.pi * result.x)[None, :]
            * np.sin(np.pi * result.y_grid)[:, None]
            / (2 * np.pi**2)
        )
        tolerance = 5e-6
    np.testing.assert_allclose(result.y, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize(
    "key",
    [
        "airy_equation",
        "hermite_ode",
        "laguerre_ode",
        "bessel_ode",
        "legendre_ode",
        "kummer_ode",
        "emden_fowler",
    ],
)
def test_special_function_default_matches_reference_solution(key: str) -> None:
    from scipy.special import airy, j0

    result = _run_catalog_ivp(key)
    x = result.x
    expected = {
        "airy_equation": lambda: airy(x)[0],
        "hermite_ode": lambda: 4 * x**2 - 2,
        "laguerre_ode": lambda: 1 - x,
        "bessel_ode": lambda: j0(x),
        "legendre_ode": lambda: (3 * x**2 - 1) / 2,
        "kummer_ode": lambda: np.exp(x),
        "emden_fowler": lambda: (1 + x**2 / 3) ** -0.5,
    }[key]()
    assert result.metadata["solver_success"]
    np.testing.assert_allclose(result.y[0], expected, atol=2e-6, rtol=2e-7)


def test_finite_square_well_default_matches_even_ground_state() -> None:
    result = _run_catalog_ivp("stationary_schrodinger_well")
    params = _catalog_parameters("stationary_schrodinger_well")
    k = np.sqrt(params["E"])
    decay = np.sqrt(params["V0"] - params["E"])
    a = params["a"]
    assert k * np.tan(k * a) == pytest.approx(decay, abs=1e-12)
    x = np.abs(result.x)
    expected = np.where(x <= a, np.cos(k * x), np.cos(k * a) * np.exp(-decay * (x - a)))
    np.testing.assert_allclose(result.y[0], expected, atol=2e-5, rtol=0)


@pytest.mark.parametrize("key", ["sir_epidemic", "sirs_epidemic", "seir_epidemic"])
def test_closed_epidemic_default_conserves_population(key: str) -> None:
    result = _run_catalog_ivp(key)
    state = result.y[::2]
    assert np.min(state) >= -1e-9
    np.testing.assert_allclose(state.sum(axis=0), state[:, 0].sum(), atol=1e-9, rtol=0)


def test_rabi_default_conserves_probability() -> None:
    result = _run_catalog_ivp("rabi_oscillations")
    state = result.y[::2]
    np.testing.assert_allclose(np.sum(state**2, axis=0), 1.0, atol=1e-6, rtol=0)


@pytest.mark.parametrize(
    ("key", "parameter"), [("selkov_glycolysis", "b"), ("goodwin_oscillator", "k")]
)
def test_previously_ignored_parameters_affect_the_rhs(key: str, parameter: str) -> None:
    equation = load_predefined_equations()[key]
    parameters = _catalog_parameters(key)
    state = np.array(equation.default_initial_conditions)

    def vector_field(values: dict[str, float]) -> np.ndarray:
        function = get_vector_ode_function(
            vector_expressions=equation.vector_expressions or [],
            function_name=equation.function_name,
            order=equation.order,
            vector_components=equation.vector_components,
            parameters=values,
        )
        return function(0.0, state)

    initial = vector_field(parameters)
    parameters[parameter] *= 2
    assert not np.allclose(initial, vector_field(parameters))


def test_catalog_legacy_labels_describe_the_implemented_models() -> None:
    equations = load_predefined_equations()
    assert equations["sprott_s"].name == "Sprott B"
    assert equations["holling_tanner"].name.startswith("Rosenzweig-MacArthur")
    assert equations["wang_sun_chaos"].category != "Chaos"
    assert equations["dee_attractor"].category != "Chaos"
