"""Environment variable loading, schema definition, and validation."""

import math
import os
from pathlib import Path
from typing import Any, Type, Union

from config.constants import (
    FONT_FAMILIES,
    FONT_SIZES,
    FONT_STYLES,
    FONT_WEIGHTS,
    LINE_STYLES,
    LOG_LEVELS,
    MARKER_FORMATS,
)

_EnvCastType = Type[Union[str, int, float, bool]]

try:
    from dotenv import load_dotenv

    _env_path = Path(__file__).resolve().parent.parent.parent / ".env"
    load_dotenv(dotenv_path=_env_path, override=True)
except ImportError:
    pass


DEFAULT_LOG_LEVEL: str = "INFO"
DEFAULT_LOG_FILE: str = "differential_lab.log"
DEFAULT_LOG_MAX_BYTES: int = 1_048_576
DEFAULT_LOG_BACKUP_COUNT: int = 3

ENV_SCHEMA: list[dict[str, Any]] = [
    # --- ui: general ---
    {
        "key": "UI_BACKGROUND",
        "default": "#181818",
        "cast_type": str,
        "description": "Main background colour of the application (hex colour code).",
    },
    {
        "key": "UI_FOREGROUND",
        "default": "#CCCCCC",
        "cast_type": str,
        "description": "Default text colour throughout the interface (hex colour code).",
    },
    # --- ui: buttons ---
    {
        "key": "UI_BUTTON_BG",
        "default": "#1F1F1F",
        "cast_type": str,
        "description": "Background colour of buttons and input fields (hex colour code).",
    },
    {
        "key": "UI_BUTTON_WIDTH",
        "default": 14,
        "cast_type": int,
        "min": 1,
        "description": "Width of main-menu buttons in characters.",
    },
    {
        "key": "UI_BUTTON_FG",
        "default": "lime green",
        "cast_type": str,
        "description": "Primary button text colour (Tk colour name or hex).",
    },
    {
        "key": "UI_BUTTON_FG_CANCEL",
        "default": "red2",
        "cast_type": str,
        "description": "Text colour for cancel / destructive buttons.",
    },
    {
        "key": "UI_BUTTON_FG_ACCENT2",
        "default": "yellow",
        "cast_type": str,
        "description": "Text colour for secondary accent buttons (Config, Info).",
    },
    # --- ui: text / inputs ---
    {
        "key": "UI_FONT_SIZE",
        "default": 13,
        "cast_type": int,
        "min": 1,
        "description": "Base font size in points used across the UI.",
    },
    {
        "key": "UI_FONT_FAMILY",
        "default": "Bahnschrift",
        "cast_type": str,
        "description": "Font family for the interface (e.g. Segoe UI, Consolas).",
    },
    {
        "key": "UI_PADDING",
        "default": 8,
        "cast_type": int,
        "min": 1,
        "description": "General padding in pixels between UI elements.",
    },
    {
        "key": "UI_TOOLTIP_DELAY_MS",
        "default": 500,
        "cast_type": int,
        "min": 1,
        "description": "Delay in milliseconds before showing a tooltip.",
    },
    {
        "key": "UI_TOOLTIP_WRAPLENGTH",
        "default": 350,
        "cast_type": int,
        "min": 1,
        "description": "Maximum width in pixels before tooltip text wraps.",
    },
    {
        "key": "UI_TOOLTIP_PADX",
        "default": 8,
        "cast_type": int,
        "min": 1,
        "description": "Horizontal padding inside tooltip.",
    },
    {
        "key": "UI_TOOLTIP_PADY",
        "default": 4,
        "cast_type": int,
        "min": 1,
        "description": "Vertical padding inside tooltip.",
    },
    # --- plot: size ---
    {
        "key": "PLOT_FIGSIZE_WIDTH",
        "default": 12,
        "cast_type": int,
        "min": 1,
        "description": "Width of generated plots in inches.",
    },
    {
        "key": "PLOT_FIGSIZE_HEIGHT",
        "default": 6.6,
        "cast_type": float,
        "min": 1,
        "description": "Height of generated plots in inches.",
    },
    {
        "key": "DPI",
        "default": 100,
        "cast_type": int,
        "min": 50,
        "max": 1000,
        "description": "Dots per inch for plot rendering (50\u2013\u20091000).",
    },
    {
        "key": "PLOT_SHOW_TITLE",
        "default": True,
        "cast_type": bool,
        "description": "Show a title above the solution plot.",
    },
    {
        "key": "PLOT_SHOW_GRID",
        "default": True,
        "cast_type": bool,
        "description": "Draw a background grid on the solution plot.",
    },
    # --- plot: line ---
    {
        "key": "PLOT_LINE_COLOR",
        "default": "royalblue",
        "cast_type": str,
        "description": "Colour of the main solution curve (first derivative or y).",
    },
    {
        "key": "PLOT_LINE_WIDTH",
        "default": 1.5,
        "cast_type": float,
        "min": 0.01,
        "max": 20.0,
        "description": "Thickness of the solution curve line in points.",
    },
    {
        "key": "PLOT_LINE_STYLE",
        "default": "-",
        "cast_type": str,
        "options": LINE_STYLES,
        "description": "Line style: solid (-), dashed (--), dash-dot (-.), dotted (:).",
    },
    {
        "key": "PLOT_COLOR_SCHEME",
        "default": "Set1",
        "cast_type": str,
        "description": "Matplotlib colormap for additional derivatives "
        "(Set1, Set2, tab10, Paired, etc.).",
    },
    # --- plot: markers ---
    {
        "key": "PLOT_MARKER_FORMAT",
        "default": "o",
        "cast_type": str,
        "options": MARKER_FORMATS,
        "description": "Shape of data-point markers on the plot.",
    },
    {
        "key": "PLOT_MARKER_SIZE",
        "default": 3,
        "cast_type": int,
        "min": 1,
        "description": "Size of the data-point markers in points.",
    },
    {
        "key": "PLOT_MARKER_FACE_COLOR",
        "default": "crimson",
        "cast_type": str,
        "description": "Fill colour of data-point markers.",
    },
    {
        "key": "PLOT_MARKER_EDGE_COLOR",
        "default": "crimson",
        "cast_type": str,
        "description": "Edge colour of data-point markers.",
    },
    {
        "key": "PLOT_PHASE_START_COLOR",
        "default": "green",
        "cast_type": str,
        "description": "Colour of the start marker in phase-space plots.",
    },
    {
        "key": "PLOT_PHASE_END_COLOR",
        "default": "red",
        "cast_type": str,
        "description": "Colour of the end marker in phase-space plots.",
    },
    {
        "key": "PLOT_PHASE_MARKER_SIZE",
        "default": 8,
        "cast_type": int,
        "min": 1,
        "description": "Size of start/end markers in phase-space plots.",
    },
    {
        "key": "PLOT_SURFACE_CMAP",
        "default": "viridis",
        "cast_type": str,
        "description": "Matplotlib colormap for 3D surface and contour plots.",
    },
    {
        "key": "PLOT_CONTOUR_LEVELS",
        "default": 20,
        "cast_type": int,
        "min": 1,
        "description": "Number of contour levels in 2D contour plots.",
    },
    {
        "key": "PLOT_GRID_ALPHA",
        "default": 0.3,
        "cast_type": float,
        "description": "Transparency of the grid lines (0\u20131).",
    },
    {
        "key": "PLOT_SURFACE_ALPHA",
        "default": 0.9,
        "cast_type": float,
        "description": "Transparency of 3D surfaces (0\u20131).",
    },
    {
        "key": "PLOT_COLORBAR_SHRINK",
        "default": 0.6,
        "cast_type": float,
        "min": 0.01,
        "max": 1.0,
        "description": "Shrink factor for the colorbar (0\u20131).",
    },
    {
        "key": "PLOT_ANIMATION_LINE_WIDTH",
        "default": 2.0,
        "cast_type": float,
        "description": "Line width for vector animation plot.",
    },
    {
        "key": "PLOT_VLINES_LINE_WIDTH",
        "default": 1.5,
        "cast_type": float,
        "description": "Line width for vertical lines in animation.",
    },
    {
        "key": "PLOT_VLINES_ALPHA",
        "default": 0.6,
        "cast_type": float,
        "description": "Transparency of vertical lines in animation (0\u20131).",
    },
    {
        "key": "PLOT_ANIMATION_Y_MARGIN",
        "default": 0.1,
        "cast_type": float,
        "description": "Margin added to y-axis limits in animation plots.",
    },
    {
        "key": "ANIMATION_MAX_FPS",
        "default": 30,
        "cast_type": int,
        "min": 1,
        "description": "Maximum frames per second for embedded animation playback.",
    },
    # --- font (plots) ---
    {
        "key": "FONT_FAMILY",
        "default": "serif",
        "cast_type": str,
        "options": FONT_FAMILIES,
        "description": "Font family used inside Matplotlib plots.",
    },
    {
        "key": "FONT_TITLE_SIZE",
        "default": "xx-large",
        "cast_type": str,
        "options": FONT_SIZES,
        "description": "Font size for the plot title.",
    },
    {
        "key": "FONT_TITLE_WEIGHT",
        "default": "semibold",
        "cast_type": str,
        "options": FONT_WEIGHTS,
        "description": "Font weight (boldness) for the plot title.",
    },
    {
        "key": "FONT_AXIS_SIZE",
        "default": 16,
        "cast_type": int,
        "min": 1,
        "description": "Font size in points for axis labels.",
    },
    {
        "key": "FONT_AXIS_STYLE",
        "default": "italic",
        "cast_type": str,
        "options": FONT_STYLES,
        "description": "Font style for axis labels (normal, italic, oblique).",
    },
    {
        "key": "FONT_TICK_SIZE",
        "default": 12,
        "cast_type": int,
        "min": 1,
        "description": "Font size in points for tick labels on the axes.",
    },
    # --- solver ---
    {
        "key": "SOLVER_MAX_STEP",
        "default": 0.0,
        "cast_type": float,
        "description": "Maximum step size (0 = automatic). Decrease for stiff problems.",
    },
    {
        "key": "SOLVER_RTOL",
        "default": 1e-8,
        "cast_type": float,
        "description": "Relative tolerance for the solver. Smaller values give higher accuracy.",
    },
    {
        "key": "SOLVER_ATOL",
        "default": 1e-10,
        "cast_type": float,
        "description": "Absolute tolerance for the solver. Smaller values give higher accuracy.",
    },
    {
        "key": "SOLVER_NUM_POINTS",
        "default": 1000,
        "cast_type": int,
        "min": 1,
        "description": "Number of evaluation points in the output grid.",
    },
    # --- logging ---
    {
        "key": "LOG_LEVEL",
        "default": DEFAULT_LOG_LEVEL,
        "cast_type": str,
        "options": LOG_LEVELS,
        "description": "Logging verbosity: DEBUG, INFO, WARNING, ERROR, CRITICAL.",
    },
    {
        "key": "LOG_FILE",
        "default": DEFAULT_LOG_FILE,
        "cast_type": str,
        "description": "Name of the log file written to the project root.",
    },
    {
        "key": "LOG_MAX_BYTES",
        "default": DEFAULT_LOG_MAX_BYTES,
        "cast_type": int,
        "min": 1,
        "description": "Maximum size in bytes of the active log file before rotation.",
    },
    {
        "key": "LOG_BACKUP_COUNT",
        "default": DEFAULT_LOG_BACKUP_COUNT,
        "cast_type": int,
        "min": 0,
        "description": "Number of rotated log-file backups to keep.",
    },
    {
        "key": "LOG_CONSOLE",
        "default": False,
        "cast_type": bool,
        "description": "Also print log messages to the terminal console.",
    },
    # --- update checker ---
    {
        "key": "CHECK_UPDATES",
        "default": True,
        "cast_type": bool,
        "description": "Check for updates on startup (once per week).",
    },
    {
        "key": "UPDATE_CHECK_INTERVAL_DAYS",
        "default": 7,
        "cast_type": int,
        "min": 1,
        "description": "Days between automatic update checks.",
    },
    {
        "key": "CHECK_UPDATES_FORCE",
        "default": False,
        "cast_type": bool,
        "description": "Force update check on every startup (ignore interval).",
    },
    {
        "key": "UPDATE_CHECK_URL",
        "default": "https://raw.githubusercontent.com/DOKOS-TAYOS/DifferentialLab/main/pyproject.toml",
        "cast_type": str,
        "description": "URL to pyproject.toml for version check.",
    },
]

SCHEMA_BY_KEY: dict[str, dict[str, Any]] = {item["key"]: item for item in ENV_SCHEMA}

# Cache of validated values, populated at startup. Avoids repeated os.getenv + validation.
_VALIDATED_CACHE: dict[str, Any] = {}


def _validate_env_value(
    key: str,
    value: Any,
    schema_item: dict[str, Any],
) -> tuple[bool, Any]:
    """Validate an environment variable value according to its schema.

    Args:
        key: Environment variable name.
        value: The value to validate (already cast).
        schema_item: Schema item from ``ENV_SCHEMA``.

    Returns:
        Tuple of ``(is_valid, corrected_value)``.
    """
    default = schema_item["default"]
    cast_type = schema_item["cast_type"]

    if value is None:
        return False, default

    if key == "LOG_LEVEL" and cast_type is str:
        try:
            upper = str(value).strip().upper()
            if upper not in LOG_LEVELS:
                return False, default
            return True, upper
        except (AttributeError, TypeError, ValueError):
            return False, default

    if "options" in schema_item:
        options = schema_item["options"]
        try:
            if cast_type is str:
                if str(value) not in options:
                    return False, default
            else:
                if value not in options:
                    return False, default
        except (AttributeError, TypeError, ValueError):
            return False, default

    if cast_type is int:
        try:
            int_value = int(value)
        except (TypeError, ValueError, OverflowError):
            return False, default
        min_val = schema_item.get("min")
        max_val = schema_item.get("max")
        if min_val is not None and int_value < min_val:
            return False, default
        if max_val is not None and int_value > max_val:
            return False, default

    elif cast_type is float:
        try:
            float_value = float(value)
        except (TypeError, ValueError, OverflowError):
            return False, default
        min_val = schema_item.get("min")
        max_val = schema_item.get("max")
        if not math.isfinite(float_value):
            return False, default
        if min_val is not None and float_value < min_val:
            return False, default
        if max_val is not None and float_value > max_val:
            return False, default

    elif cast_type is str:
        try:
            str_value = str(value).strip()
        except (AttributeError, TypeError):
            return False, default
        if not str_value:
            return False, default

    return True, value


def get_env(
    key: str,
    default: Any,
    cast_type: _EnvCastType = str,
) -> Union[str, int, float, bool]:
    """Get environment variable with type casting, validation, and fallback.

    Args:
        key: Environment variable name.
        default: Default value if variable not found or invalid.
        cast_type: Type to cast the value to.

    Returns:
        The validated value, or *default* if missing/invalid.
    """
    value = os.getenv(key)
    if value is None:
        return default

    schema_item = SCHEMA_BY_KEY.get(key)
    if schema_item is None:
        try:
            if cast_type is bool:
                return value.lower() in ("true", "1", "yes")
            return cast_type(value)
        except (ValueError, TypeError):
            return default

    try:
        if cast_type is bool:
            casted = value.lower() in ("true", "1", "yes")
        else:
            casted = cast_type(value)
    except (ValueError, TypeError):
        return default

    _, corrected = _validate_env_value(key, casted, schema_item)
    return corrected


def get_env_from_schema(key: str) -> Any:
    """Get environment variable using ``ENV_SCHEMA`` defaults.

    Uses validated cache when available (after startup) for performance.

    Args:
        key: Environment variable name (must exist in ``ENV_SCHEMA``).

    Returns:
        The validated value.

    Raises:
        KeyError: If *key* is not in ``ENV_SCHEMA``.
    """
    if key in _VALIDATED_CACHE:
        return _VALIDATED_CACHE[key]
    item = SCHEMA_BY_KEY.get(key)
    if item is None:
        raise KeyError(f"Unknown env key: {key}")
    value = get_env(key, item["default"], item["cast_type"])
    _VALIDATED_CACHE[key] = value
    return value


def _validate_all_env_values() -> dict[str, tuple[Any, bool]]:
    """Validate all environment values, populate cache, and report corrections.

    Returns:
        Mapping of key to ``(corrected_value, was_corrected)``.
    """
    results: dict[str, tuple[Any, bool]] = {}
    for item in ENV_SCHEMA:
        key = item["key"]
        default = item["default"]
        cast_type = item["cast_type"]
        current = get_env(key, default, cast_type)
        _VALIDATED_CACHE[key] = current
        original_raw = os.getenv(key)
        was_corrected = False
        if original_raw is not None:
            try:
                if cast_type is bool:
                    original_casted = original_raw.lower() in ("true", "1", "yes")
                else:
                    original_casted = cast_type(original_raw)
                is_valid, validated = _validate_env_value(key, original_casted, item)
                was_corrected = not is_valid or validated != current
            except (ValueError, TypeError):
                was_corrected = True
        results[key] = (current, was_corrected)
    return results


def get_current_env_values() -> dict[str, str]:
    """Collect current environment values as strings for all schema keys.

    Uses validated cache when populated for performance.

    Returns:
        Dictionary mapping each schema key to its string value.
    """
    result: dict[str, str] = {}
    for item in ENV_SCHEMA:
        key = item["key"]
        val = get_env_from_schema(key)
        if item["cast_type"] is bool:
            result[key] = "true" if val else "false"
        else:
            result[key] = str(val)
    return result


def write_env_file(env_path: Path, values: dict[str, str]) -> None:
    """Write a ``.env`` file with the given key=value pairs.

    Args:
        env_path: Destination path for the ``.env`` file.
        values: Mapping from environment keys to string values.
    """
    lines = [
        "# DifferentialLab settings - generated by the application",
        "# Edit this file directly or use Settings from the main menu.",
        "",
    ]
    for item in ENV_SCHEMA:
        key = item["key"]
        if key not in values:
            continue
        value = values[key].strip()
        if " " in value or "#" in value or "\n" in value:
            value = f'"{value}"'
        lines.append(f"{key}={value}")
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def initialize_and_validate_config() -> None:
    """Initialize and validate all configuration values at startup.

    Invalid values are silently corrected to defaults with a log warning.
    """

    try:
        from utils import get_logger

        log = get_logger(__name__)
    except ImportError:
        import logging

        log = logging.getLogger("differential_lab.config")

    results = _validate_all_env_values()
    corrected = [k for k, (_, was) in results.items() if was]

    if corrected:
        log.warning(
            "Corrected %d invalid env variable(s) to defaults: %s",
            len(corrected),
            ", ".join(corrected),
        )
