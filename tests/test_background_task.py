"""Process and UI-controller integration tests without opening Tk windows."""

from __future__ import annotations

import multiprocessing as mp
import os
import signal
from functools import partial
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from frontend.ui_dialogs.background_task import (
    BackgroundTaskFailure,
    _ProcessTask,
    run_task_with_loading,
)
from pipeline import run_solver_pipeline
from utils import DifferentialLabError


def _simple_task() -> str:
    return "result"


def _memory_failure() -> str:
    raise MemoryError("out of room")


def _input_failure() -> None:
    raise DifferentialLabError("invalid input")


def _large_task() -> np.ndarray:
    return np.arange(1_000_000, dtype=np.float64)


def _crash_task() -> None:
    os._exit(7)


def _blocking_task(marker: Path) -> None:
    # On POSIX this exercises escalation to kill, not just cooperative shutdown.
    if os.name == "posix":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    marker.touch()
    while True:
        sleep(30)


class _FakeParent:
    def __init__(self) -> None:
        self.exists = True
        self.after_calls: dict[str, Any] = {}
        self.destroy_callbacks: dict[str, Any] = {}
        self._counter = 0

    def winfo_exists(self) -> bool:
        return self.exists

    def after(self, delay_ms: int, callback: Any) -> str:
        self._counter += 1
        key = str(self._counter)
        self.after_calls[key] = callback
        return key

    def after_cancel(self, key: str) -> None:
        self.after_calls.pop(key, None)

    def bind(self, event: str, callback: Any, *, add: str) -> str:
        assert event == "<Destroy>" and add == "+"
        self._counter += 1
        key = str(self._counter)
        self.destroy_callbacks[key] = callback
        return key

    def unbind(self, event: str, key: str) -> None:
        assert event == "<Destroy>"
        self.destroy_callbacks.pop(key, None)

    def destroy(self) -> None:
        self.exists = False
        for callback in list(self.destroy_callbacks.values()):
            callback(SimpleNamespace(widget=self))

    def pump_until(self, predicate: Any, timeout: float = 20) -> None:
        deadline = monotonic() + timeout
        while not predicate():
            assert monotonic() < deadline, "calculation did not finish in time"
            for key, callback in list(self.after_calls.items()):
                if key in self.after_calls:
                    del self.after_calls[key]
                    callback()
            sleep(0.01)


class _FakeLoadingDialog:
    def __init__(self, _parent: object, *, message: str, on_cancel: Any) -> None:
        self.message = message
        self.on_cancel = on_cancel
        self.destroy_calls = 0
        self.cancelling_calls = 0

    def set_cancelling(self) -> None:
        self.cancelling_calls += 1

    def destroy(self) -> None:
        self.destroy_calls += 1


def _start(
    parent: _FakeParent, task: Any, **kwargs: Any
) -> tuple[_FakeLoadingDialog, _ProcessTask]:
    dialogs: list[_FakeLoadingDialog] = []
    workers: list[_ProcessTask] = []

    def loading_factory(*args: Any, **kw: Any) -> _FakeLoadingDialog:
        dialog = _FakeLoadingDialog(*args, **kw)
        dialogs.append(dialog)
        return dialog

    def worker_factory(target: Any) -> _ProcessTask:
        worker = _ProcessTask(target)
        workers.append(worker)
        return worker

    with (
        patch("frontend.ui_dialogs.background_task.LoadingDialog", side_effect=loading_factory),
        patch("frontend.ui_dialogs.background_task._ProcessTask", side_effect=worker_factory),
    ):
        run_task_with_loading(parent=parent, message="Solving...", task=task, **kwargs)
    return dialogs[0], workers[0]


def test_run_task_with_loading_delivers_success_and_cleans_up() -> None:
    parent = _FakeParent()
    on_success = MagicMock()
    on_complete = MagicMock()
    dialog, worker = _start(parent, _simple_task, on_success=on_success, on_complete=on_complete)
    pid = worker.process.pid
    parent.pump_until(lambda: dialog.destroy_calls == 1)
    on_success.assert_called_once_with("result")
    on_complete.assert_called_once()
    assert not parent.destroy_callbacks
    assert not worker.output.parent.exists()
    assert pid not in {child.pid for child in mp.active_children()}


def test_run_task_with_loading_preserves_error_type() -> None:
    parent = _FakeParent()
    on_success = MagicMock()

    def format_error(exc: BaseException) -> BackgroundTaskFailure:
        assert isinstance(exc, MemoryError)
        return BackgroundTaskFailure("Memory Error", f"Formatted: {exc}")

    with patch("frontend.ui_dialogs.background_task.messagebox.showerror") as showerror:
        dialog, worker = _start(
            parent, _memory_failure, on_success=on_success, format_error=format_error
        )
        parent.pump_until(lambda: dialog.destroy_calls == 1)
    showerror.assert_called_once_with("Memory Error", "Formatted: out of room", parent=parent)
    on_success.assert_not_called()
    assert not worker.output.parent.exists()


def test_input_error_transferred_as_differentiallaberror() -> None:
    worker = _ProcessTask(_input_failure)
    try:
        worker.start()
        worker.process.join(timeout=20)
        assert not worker.is_alive()
        status, failure = worker.read_result()
        assert status == "error"
        assert isinstance(failure.as_exception(), DifferentialLabError)
        assert str(failure.as_exception()) == "invalid input"
    finally:
        worker.stop_and_close()


def test_large_result_is_transferred_without_pipe_deadlock() -> None:
    worker = _ProcessTask(_large_task)
    try:
        worker.start()
        worker.process.join(timeout=20)
        assert not worker.is_alive()
        status, result = worker.read_result()
        assert status == "success"
        np.testing.assert_array_equal(result, _large_task())
    finally:
        worker.stop_and_close()
    assert not worker.output.parent.exists()


def test_standard_pipeline_round_trip_in_spawned_child() -> None:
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
        worker.process.join(timeout=20)
        assert not worker.is_alive()
        status, result = worker.read_result()
        assert status == "success"
        np.testing.assert_allclose(result.y[0], np.exp(-result.x), atol=1e-6)
    finally:
        worker.stop_and_close()


def test_cancel_kills_noncooperative_child_and_allows_next_run(tmp_path: Path) -> None:
    parent = _FakeParent()
    marker = tmp_path / "started"
    on_success = MagicMock()
    on_complete = MagicMock()
    with patch("frontend.ui_dialogs.background_task.messagebox.showerror") as showerror:
        dialog, worker = _start(
            parent, partial(_blocking_task, marker), on_success=on_success, on_complete=on_complete
        )
        pid = worker.process.pid
        try:
            parent.pump_until(marker.exists)
            dialog.on_cancel()
            dialog.on_cancel()  # Repeated close/cancel is harmless.
            parent.pump_until(lambda: dialog.destroy_calls == 1, timeout=5)
        finally:
            if dialog.destroy_calls == 0:
                worker.stop_and_close()
        showerror.assert_not_called()
        on_success.assert_not_called()
        on_complete.assert_called_once()
        assert dialog.cancelling_calls == 1
        assert pid not in {child.pid for child in mp.active_children()}
        assert not worker.output.parent.exists()
        next_dialog, _ = _start(parent, _simple_task, on_success=on_success)
        parent.pump_until(lambda: next_dialog.destroy_calls == 1)
        on_success.assert_called_once_with("result")


def test_parent_destroy_terminates_running_child(tmp_path: Path) -> None:
    parent = _FakeParent()
    marker = tmp_path / "started"
    on_success = MagicMock()
    dialog, worker = _start(parent, partial(_blocking_task, marker), on_success=on_success)
    pid = worker.process.pid
    parent.pump_until(marker.exists)
    parent.destroy()
    assert not parent.after_calls
    assert not worker.output.parent.exists()
    assert pid not in {child.pid for child in mp.active_children()}
    on_success.assert_not_called()
    assert dialog.destroy_calls == 0  # Tk destroys descendant dialogs with the parent.


def test_unexpected_child_exit_does_not_leave_spinner() -> None:
    parent = _FakeParent()
    on_success = MagicMock()
    with patch("frontend.ui_dialogs.background_task.messagebox.showerror") as showerror:
        dialog, worker = _start(parent, _crash_task, on_success=on_success)
        parent.pump_until(lambda: dialog.destroy_calls == 1)
    assert "exited unexpectedly" in showerror.call_args.args[1]
    on_success.assert_not_called()
    assert not worker.output.parent.exists()


def test_nonserializable_task_fails_without_starting_child() -> None:
    parent = _FakeParent()
    on_success = MagicMock()
    with patch("frontend.ui_dialogs.background_task.messagebox.showerror") as showerror:
        dialog, worker = _start(parent, lambda: "not picklable", on_success=on_success)
    assert dialog.destroy_calls == 1
    assert not worker.started
    assert not worker.output.parent.exists()
    showerror.assert_called_once()
    on_success.assert_not_called()
