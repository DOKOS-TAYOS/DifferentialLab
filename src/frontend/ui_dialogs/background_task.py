"""Run numerical work in an isolated, cancellable process; Tk stays in the parent."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import tempfile
import tkinter as tk
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from tkinter import messagebox
from typing import Any, TypeVar

from frontend.ui_dialogs.loading_dialog import LoadingDialog
from utils import DifferentialLabError, get_logger

_TResult = TypeVar("_TResult")
logger = get_logger(__name__)
_CANCEL_GRACE_SECONDS = 0.5


@dataclass(frozen=True, slots=True)
class BackgroundTaskFailure:
    """User-facing failure details for a background task."""

    title: str
    message: str


@dataclass(frozen=True, slots=True)
class _WorkerFailure:
    """Data-only exception description; never transport a live traceback."""

    kind: str
    message: str
    details: str

    @classmethod
    def from_exception(cls, exc: Exception) -> _WorkerFailure:
        if isinstance(exc, DifferentialLabError):
            kind = "input"
        elif isinstance(exc, MemoryError):
            kind = "memory"
        elif isinstance(exc, OSError):
            kind = "system"
        else:
            kind = "other"
        return cls(kind, str(exc), traceback.format_exc())

    def as_exception(self) -> Exception:
        if self.kind == "input":
            return DifferentialLabError(self.message)
        if self.kind == "memory":
            return MemoryError(self.message)
        if self.kind == "system":
            return OSError(self.message)
        return RuntimeError(self.message)


def _worker_main(task: Callable[[], Any], output: Path) -> None:
    """Execute exactly one solver call; publish a complete data-only result.

    The output path is created by the parent in its private temporary directory.
    It is not a user-selected file or an import format. The process does not own
    any Tk widgets. Write a partial file first so an interrupted computation can
    never be mistaken for a successful result.
    """
    partial = output.with_suffix(".partial")
    try:
        try:
            result = task()
            with partial.open("wb") as stream:
                pickle.dump(("success", result), stream, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:
            with partial.open("wb") as stream:
                pickle.dump(
                    ("error", _WorkerFailure.from_exception(exc)),
                    stream,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


class _ProcessTask:
    """Own one spawn child and its private result directory."""

    def __init__(self, task: Callable[[], Any]) -> None:
        self._task = task
        self._directory = tempfile.TemporaryDirectory(prefix="differentiallab-calculation-")
        self.output = Path(self._directory.name) / "result.pickle"
        self.process = mp.get_context("spawn").Process(
            target=_worker_main,
            args=(task, self.output),
            daemon=True,
            name="DifferentialLab-calculation",
        )
        self.started = False

    def start(self) -> None:
        # Child modules have their own loggers. Do not let a child and parent
        # rotate the same logfile (especially on Windows). The parent's log
        # remains active; remote error tracebacks are reported there on receipt.
        # Check serialization before spawn: on Windows a pickling failure during
        # Process.start can occur after allocating child process handles.
        pickle.dumps(self._task, protocol=pickle.HIGHEST_PROTOCOL)
        previous = os.environ.get("LOG_FILE")
        os.environ["LOG_FILE"] = ""
        try:
            self.process.start()
            self.started = True
        finally:
            if previous is None:
                os.environ.pop("LOG_FILE", None)
            else:
                os.environ["LOG_FILE"] = previous

    def is_alive(self) -> bool:
        return self.started and self.process.is_alive()

    def terminate(self) -> None:
        if self.is_alive():
            self.process.terminate()

    def kill(self) -> None:
        if self.is_alive():
            self.process.kill()

    def read_result(self) -> tuple[str, Any]:
        """Only read after the child has exited; never wait for IPC on Tk."""
        if self.is_alive():
            raise RuntimeError("The calculation has not finished")
        if self.process.exitcode != 0:
            raise RuntimeError(f"Calculation process exited unexpectedly ({self.process.exitcode})")
        # This is the app's own trusted child output, not external pickle data.
        with self.output.open("rb") as stream:
            return pickle.load(stream)

    def close(self) -> None:
        """Release handles and remove all partial/output files after exit."""
        if self.is_alive():
            raise RuntimeError("Cannot release a running calculation")
        if self.started:
            self.process.join()
        self.process.close()
        self._directory.cleanup()

    def stop_and_close(self) -> None:
        """Emergency cleanup if the parent window is destroyed."""
        self.terminate()
        if self.started:
            self.process.join(timeout=_CANCEL_GRACE_SECONDS)
        if self.is_alive():
            self.kill()
            self.process.join()
        self.close()


def _default_format_error(error_title: str) -> Callable[[BaseException], BackgroundTaskFailure]:
    def _format_error(exc: BaseException) -> BackgroundTaskFailure:
        return BackgroundTaskFailure(error_title, str(exc))

    return _format_error


def _widget_exists(widget: tk.Tk | tk.Toplevel) -> bool:
    try:
        return bool(widget.winfo_exists())
    except (AttributeError, tk.TclError):
        return False


def run_task_with_loading(
    *,
    parent: tk.Tk | tk.Toplevel,
    message: str,
    task: Callable[[], _TResult],
    on_success: Callable[[_TResult], None],
    error_title: str = "Error",
    poll_ms: int = 100,
    format_error: Callable[[BaseException], BackgroundTaskFailure] | None = None,
    on_complete: Callable[[], None] | None = None,
) -> None:
    """Run a picklable solver task in a spawn child, with cancellable modal UI.

    Task and result must be data-only: no widget, bound dialog method or local
    closure. Cancellation terminates native numerical code too. The loading
    dialog remains modal only until the child exits, so another run cannot race
    against a cancelled calculation.
    """
    format_failure = format_error or _default_format_error(error_title)
    worker = _ProcessTask(task)
    cancelled = False
    finished = False
    cancel_deadline = 0.0
    poll_id: str | None = None
    destroy_binding: str | None = None

    def _cancel() -> None:
        nonlocal cancelled, cancel_deadline
        if finished or cancelled:
            return
        cancelled = True
        loading.set_cancelling()
        cancel_deadline = monotonic() + _CANCEL_GRACE_SECONDS
        worker.terminate()

    try:
        loading = LoadingDialog(parent, message=message, on_cancel=_cancel)
    except Exception:
        worker.close()
        raise

    def _finish() -> None:
        nonlocal finished
        finished = True
        if destroy_binding is not None and _widget_exists(parent):
            parent.unbind("<Destroy>", destroy_binding)
        worker.close()
        loading.destroy()
        if on_complete is not None and _widget_exists(parent):
            on_complete()

    def _on_destroy(event: tk.Event) -> None:
        nonlocal finished
        if event.widget is not parent or finished:
            return
        finished = True
        if poll_id is not None:
            try:
                parent.after_cancel(poll_id)
            except tk.TclError:
                pass
        worker.stop_and_close()

    def _show_failure(exc: BaseException) -> None:
        failure = format_failure(exc)
        if _widget_exists(parent):
            messagebox.showerror(failure.title, failure.message, parent=parent)

    def _poll() -> None:
        nonlocal poll_id
        if finished:
            return
        if not _widget_exists(parent):
            worker.stop_and_close()
            return
        if worker.is_alive():
            if cancelled and monotonic() >= cancel_deadline:
                worker.kill()
            poll_id = parent.after(poll_ms, _poll)
            return
        if cancelled:
            _finish()
            logger.info("Calculation cancelled")
            return
        try:
            status, payload = worker.read_result()
        except Exception as exc:
            _finish()
            _show_failure(exc)
            return
        _finish()
        if not _widget_exists(parent):
            return
        if status == "success":
            logger.info("Calculation finished")
            on_success(payload)
        else:
            if isinstance(payload, _WorkerFailure):
                logger.error("Calculation child failed:\n%s", payload.details)
                _show_failure(payload.as_exception())
            else:
                _show_failure(RuntimeError("Invalid calculation result"))

    try:
        worker.start()
    except Exception as exc:
        _finish()
        _show_failure(exc)
        return

    try:
        destroy_binding = parent.bind("<Destroy>", _on_destroy, add="+")
        poll_id = parent.after(poll_ms, _poll)
    except tk.TclError:
        worker.stop_and_close()
        loading.destroy()
        raise
