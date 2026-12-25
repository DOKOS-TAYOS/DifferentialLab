"""Tkinter embedding utilities for matplotlib figures."""

from __future__ import annotations

import tkinter as tk
import warnings
from tkinter import ttk
from typing import TYPE_CHECKING, Callable

from config import get_env_from_schema
from frontend.theme import get_font
from plotting.math_labels import apply_figure_math_labels
from utils import get_logger

logger = get_logger(__name__)
_RESIZE_DEBOUNCE_MS = 75

if TYPE_CHECKING:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure


def _get_max_fps() -> int:
    """Return configured max FPS for animation playback."""
    return int(get_env_from_schema("ANIMATION_MAX_FPS"))


def _bind_resize_handler(
    canvas: FigureCanvasTkAgg,
    fig: Figure,
) -> None:
    """Bind a resize handler to update tight_layout and redraw.

    Args:
        canvas: The FigureCanvasTkAgg object.
        fig: The Matplotlib figure.
    """

    def _redraw(_fig: object = fig, _canvas: object = canvas) -> None:
        setattr(canvas, "_resize_after_id", None)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                from matplotlib.layout_engine import ConstrainedLayoutEngine

                if not isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
                    fig.tight_layout()
            _canvas.draw_idle()  # type: ignore[union-attr]
        except Exception as exc:
            logger.debug("Plot resize handler failed: %s", exc)

    previous_after_id = getattr(canvas, "_resize_after_id", None)
    if previous_after_id is not None:
        try:
            canvas.get_tk_widget().after_cancel(previous_after_id)
        except tk.TclError:
            pass
        setattr(canvas, "_resize_after_id", None)

    previous_handler_id = getattr(canvas, "_resize_handler_id", None)
    if previous_handler_id is not None:
        try:
            canvas.mpl_disconnect(previous_handler_id)
        except Exception:
            logger.debug("Could not disconnect previous resize handler", exc_info=True)

    def _on_resize(
        _event: object,
        _fig: object = fig,
        _canvas: object = canvas,
    ) -> None:
        after_id = getattr(_canvas, "_resize_after_id", None)
        if after_id is not None:
            try:
                _canvas.get_tk_widget().after_cancel(after_id)  # type: ignore[union-attr]
            except tk.TclError:
                pass
        try:
            next_after_id = _canvas.get_tk_widget().after(  # type: ignore[union-attr]
                _RESIZE_DEBOUNCE_MS,
                lambda: _redraw(_fig, _canvas),
            )
        except tk.TclError:
            return
        setattr(_canvas, "_resize_after_id", next_after_id)

    handler_id = canvas.mpl_connect("resize_event", _on_resize)
    setattr(canvas, "_resize_handler_id", handler_id)


def _get_canvas_size_in_pixels(
    canvas: FigureCanvasTkAgg,
    fallback_figure: Figure,
) -> tuple[int, int] | None:
    """Return the current drawable canvas size, when it is available."""
    widget = canvas.get_tk_widget()
    try:
        width_px = int(widget.winfo_width())
        height_px = int(widget.winfo_height())
    except (AttributeError, tk.TclError, TypeError, ValueError):
        width_px = height_px = 0

    if width_px > 1 and height_px > 1:
        return width_px, height_px

    try:
        width_px, height_px = canvas.get_width_height(physical=True)
    except (AttributeError, TypeError, ValueError):
        width_px = height_px = 0

    if width_px > 1 and height_px > 1:
        return int(width_px), int(height_px)

    try:
        width_inches, height_inches = fallback_figure.get_size_inches()
        width_px = round(float(width_inches) * float(fallback_figure.dpi))
        height_px = round(float(height_inches) * float(fallback_figure.dpi))
    except (AttributeError, TypeError, ValueError):
        return None

    if width_px > 1 and height_px > 1:
        return width_px, height_px
    return None


def embed_animation_plot_in_tk(
    fig: Figure,
    parent: tk.Widget,
    *,
    on_export_mp4: Callable[[float], None] | None = None,
) -> FigureCanvasTkAgg:
    """Embed an animation figure with Scale, Play button, duration entry, and Export MP4.

    The figure must have _animation_update(idx) and _animation_n_points attributes.
    Duration (seconds) controls both playback speed and MP4 export length.

    Args:
        fig: Matplotlib figure from create_vector_animation_plot.
        parent: Tkinter parent widget.
        on_export_mp4: Optional callback(duration_seconds) when user clicks Export MP4.

    Returns:
        The canvas object.
    """
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    figure = fig
    apply_figure_math_labels(figure)
    update_fn = getattr(figure, "_animation_update", None)
    n_points = getattr(figure, "_animation_n_points", 0)
    initial_idx = getattr(figure, "_animation_initial_index", 0)

    top_frame = ttk.Frame(parent)
    top_frame.pack(fill=tk.BOTH, expand=True)

    canvas = FigureCanvasTkAgg(figure, master=top_frame)
    tb = NavigationToolbar2Tk(canvas, top_frame)
    tb.update()
    tb.pack(side=tk.BOTTOM, fill=tk.X)

    widget = canvas.get_tk_widget()
    widget.config(width=1, height=1)
    widget.pack(fill=tk.BOTH, expand=True)

    _bind_resize_handler(canvas, figure)
    canvas.draw()

    ctrl_frame = ttk.Frame(parent)
    ctrl_frame.pack(fill=tk.X, pady=(4, 0))

    _play_job: str | None = None
    scale_var = tk.IntVar(value=initial_idx)
    duration_var = tk.StringVar(value="10")
    root = parent.winfo_toplevel()

    def _get_duration_sec() -> float:
        try:
            d = float(duration_var.get())
            return max(0.5, d)
        except (ValueError, TypeError):
            return 10.0

    def _on_scale_change(v: str) -> None:
        idx = int(float(v))
        if update_fn is not None:
            update_fn(idx)

    def _play_tick() -> None:
        nonlocal _play_job
        try:
            idx = scale_var.get()
        except tk.TclError:
            _play_job = None
            return
        if idx >= n_points - 1:
            _play_job = None
            return
        duration_sec = _get_duration_sec()
        max_fps = _get_max_fps()
        ticks_total = max(1, int(max_fps * duration_sec))
        step = max(1, n_points // ticks_total)
        new_idx = min(idx + step, n_points - 1)
        scale_var.set(new_idx)
        if update_fn is not None:
            update_fn(new_idx)
        interval_ms = max(34, int(1000.0 / max_fps))
        _play_job = root.after(interval_ms, _play_tick)

    def _on_play() -> None:
        nonlocal _play_job
        if _play_job is not None:
            try:
                root.after_cancel(_play_job)
            except tk.TclError:
                pass
            _play_job = None
        if scale_var.get() >= n_points - 1:
            scale_var.set(0)
            if update_fn is not None:
                update_fn(0)
        _play_tick()

    def _on_stop() -> None:
        nonlocal _play_job
        if _play_job is not None:
            try:
                root.after_cancel(_play_job)
            except tk.TclError:
                pass
            _play_job = None

    # Result dialogs can replace or close an animation while a playback callback
    # is pending on the toplevel.  Expose its cancellation through the canvas so
    # the shared cleanup path owns the complete animation lifecycle.
    setattr(canvas, "_stop_animation", _on_stop)

    if update_fn is not None and n_points > 0:
        scale = ttk.Scale(
            ctrl_frame,
            from_=0,
            to=max(1, n_points - 1),
            variable=scale_var,
            orient=tk.HORIZONTAL,
            command=_on_scale_change,
        )
        frame_label = getattr(figure, "_animation_frame_label", "x")
        ttk.Label(ctrl_frame, text=f"{frame_label}:").pack(side=tk.LEFT, padx=(0, 4))
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)

        ttk.Label(ctrl_frame, text="Duration (s):").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Entry(ctrl_frame, textvariable=duration_var, width=5, font=get_font()).pack(
            side=tk.LEFT, padx=2
        )

        ttk.Button(
            ctrl_frame,
            text="▶",
            width=3,
            style="Small.TButton",
            command=_on_play,
        ).pack(side=tk.LEFT, padx=4)
        ttk.Button(
            ctrl_frame,
            text="■",
            width=3,
            style="Small.TButton",
            command=_on_stop,
        ).pack(side=tk.LEFT, padx=2)

    if on_export_mp4 is not None:
        btn = ttk.Button(
            ctrl_frame,
            text="Export MP4",
            command=lambda: on_export_mp4(_get_duration_sec()),
        )
        btn.pack(side=tk.RIGHT, padx=4)

    return canvas


def embed_plot_in_tk(
    fig: Figure,
    parent: tk.Widget,
    toolbar: bool = True,
) -> FigureCanvasTkAgg:
    """Embed a matplotlib figure in a Tkinter parent widget.

    Args:
        fig: Figure to embed.
        parent: Tkinter parent (Frame, Toplevel, etc.).
        toolbar: Whether to add the navigation toolbar.

    Returns:
        The canvas object.
    """
    from matplotlib.backends._backend_tk import NavigationToolbar2Tk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    figure = fig
    apply_figure_math_labels(figure)
    canvas = FigureCanvasTkAgg(figure, master=parent)

    if toolbar:
        tb = NavigationToolbar2Tk(canvas, parent)
        tb.update()
        tb.pack(side=tk.BOTTOM, fill=tk.X)

    widget = canvas.get_tk_widget()
    # Override the natural size so tkinter can freely size the widget from
    # available space; FigureCanvasTkAgg redraws at the actual allocated size.
    widget.config(width=1, height=1)
    widget.pack(fill=tk.BOTH, expand=True)

    _bind_resize_handler(canvas, figure)
    canvas.draw()

    return canvas


def replace_plot_in_tk(
    fig: Figure,
    parent: tk.Widget,
    *,
    current_canvas: FigureCanvasTkAgg | None,
    toolbar: bool = True,
) -> FigureCanvasTkAgg:
    """Reuse an existing Tk canvas when swapping figures for the same frame."""
    import matplotlib.pyplot as plt

    if current_canvas is None:
        return embed_plot_in_tk(fig, parent, toolbar=toolbar)

    try:
        if not current_canvas.get_tk_widget().winfo_exists():
            return embed_plot_in_tk(fig, parent, toolbar=toolbar)
    except tk.TclError:
        return embed_plot_in_tk(fig, parent, toolbar=toolbar)

    apply_figure_math_labels(fig)
    old_fig = current_canvas.figure
    if old_fig is fig:
        _bind_resize_handler(current_canvas, fig)
        current_canvas.draw()
        return current_canvas

    canvas_size = _get_canvas_size_in_pixels(current_canvas, old_fig)
    if canvas_size is not None:
        width_px, height_px = canvas_size
        fig.set_size_inches(
            width_px / fig.dpi,
            height_px / fig.dpi,
            forward=False,
        )

    current_canvas.figure = fig
    fig.set_canvas(current_canvas)
    toolbar_widget = getattr(current_canvas, "toolbar", None)
    if toolbar_widget is not None:
        toolbar_widget.canvas = current_canvas
        toolbar_widget.update()
    _bind_resize_handler(current_canvas, fig)
    current_canvas.draw()
    plt.close(old_fig)
    return current_canvas
