"""Verify an installed DifferentialLab wheel without starting its GUI."""

from __future__ import annotations

from functools import partial
from importlib.metadata import distribution, entry_points
from importlib.util import find_spec
from time import sleep


def main() -> None:
    """Check distribution metadata, entry-point loading, modules, and packaged YAML data."""
    package = distribution("differential-lab")
    assert package.metadata["Name"] == "differential-lab"
    assert package.version

    console_entry = next(
        entry for entry in entry_points(group="console_scripts") if entry.name == "differential-lab"
    )
    assert callable(console_entry.load())

    import main_program
    from config import APP_VERSION
    from solver.predefined import load_predefined_equations

    assert callable(main_program.main)
    assert APP_VERSION == package.version
    assert find_spec("pipeline") is not None
    assert load_predefined_equations()

    # Real spawn and cancellation in the clean-installed wheel, including
    # Windows. No Tk root, frozen executable, or MSIX is built/run here.
    import numpy as np

    from frontend.ui_dialogs.background_task import _ProcessTask
    from pipeline import run_solver_pipeline

    task = partial(
        run_solver_pipeline,
        expression="-f",
        order=1,
        parameters={},
        equation_name="Exponential decay",
        x_min=0.0,
        x_max=1.0,
        y0=[1.0],
        n_points=20,
        method="RK45",
        selected_stats=set(),
    )
    worker = _ProcessTask(task)
    try:
        worker.start()
        worker.process.join(timeout=45)
        assert not worker.is_alive()
        status, result = worker.read_result()
        assert status == "success", result
        np.testing.assert_allclose(result.y[0], np.exp(-result.x), atol=1e-6)
    finally:
        worker.stop_and_close()
    assert not worker.output.parent.exists()

    worker = _ProcessTask(partial(sleep, 60))
    try:
        worker.start()
        assert worker.is_alive()
    finally:
        worker.stop_and_close()
    assert not worker.output.parent.exists()


if __name__ == "__main__":
    main()
