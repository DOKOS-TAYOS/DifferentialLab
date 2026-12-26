"""Conservative MathText formatting for known scientific plot labels."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.figure import Figure

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_PRIMES = {"′": 1, "″": 2, "‴": 3}
_KNOWN = {
    "|ψ|²": r"$|\psi|^2$",
    "ψ": r"$\psi$",
    "θ": r"$\theta$",
    "φ": r"$\phi$",
    "ω": r"$\omega$",
    "ΔE": r"$\Delta E$",
    "relative ΔE": r"relative $\Delta E$",
    "r from COM": r"$r$ from COM",
    "2K/|U|": r"$2K/|U|$",
    "Virial ratio 2K/|U|": r"Virial ratio $2K/|U|$",
    "f(x)": r"$f(x)$",
    "f(x, y)": r"$f(x,y)$",
    "f(r, θ)": r"$f(r,\theta)$",
    "f_i(x)": r"$f_i(x)$",
    "f_i(x) vs component": r"$f_i(x)$ vs component",
    "Component index i": r"Component index $i$",
    "kₓ": r"$k_x$",
    "kᵧ": r"$k_y$",
    "θ (deg)": r"$\theta$ (deg)",
    "φ (deg)": r"$\phi$ (deg)",
    "ω centerline": r"$\omega$ centerline",
    "u centerline": r"$u$ centerline",
    "Numerical u": r"Numerical $u$",
    "x index": r"$x$ index",
    "y index": r"$y$ index",
    "x [m]": r"$x$ [m]",
    "Q [m³/s]": r"$Q$ [$\mathrm{m^3/s}$]",
    "Q(x)": r"$Q(x)$",
    "Q mean": r"$\overline{Q}$",
    "Q std": r"$\sigma_Q$",
    "Q - Q mean": r"$Q-\overline{Q}$",
    "Q - Q_mean [m³/s]": r"$Q-\overline{Q}$ [$\mathrm{m^3/s}$]",
    "p(x)": r"$p(x)$",
    "Re": r"$\mathrm{Re}$",
    "L2": r"$L^2$",
    "divergence L2": r"divergence $L^2$",
    "relative H error": r"relative $H$ error",
    "Area [m²]": r"Area [$\mathrm{m^2}$]",
}


def format_math_label(label: str) -> str:
    """Format known symbols, not arbitrary descriptive or user-entered text.

    This is presentation-only; never use the result for data keys or exports.
    Existing MathText is preserved and plain prose remains plain.
    """
    if "$" in label:
        return label
    if label in _KNOWN:
        return _KNOWN[label]
    match = re.fullmatch(r"([A-Za-z])([′″‴]|\([0-9]+\))?([₀₁₂₃₄₅₆₇₈₉]+)?", label)
    if match:
        symbol, prime, subscript = match.groups()
        if subscript:
            symbol += "_{" + subscript.translate(_SUBSCRIPTS) + "}"
        if prime is not None and prime in _PRIMES:
            symbol += "^{" + r"\prime" * _PRIMES[prime] + "}"
        elif prime:
            symbol += "^{" + prime + "}"
        return f"${symbol}$"
    match = re.fullmatch(r"([A-Za-z])(?:_([A-Za-z0-9]+)|\[([0-9]+)\])", label)
    if match:
        symbol, subscript, index = match.groups()
        if index:
            return f"${symbol}_{{{index}}}$"
        if subscript and len(subscript) > 1 and subscript.isalpha():
            subscript = r"\mathrm{" + subscript + "}"
        return f"${symbol}_{{{subscript}}}$"
    return label


def apply_figure_math_labels(figure: Figure) -> None:
    """Format existing axis labels, titles and legends before GUI display/export."""
    from mpl_toolkits.mplot3d import Axes3D

    for ax in figure.axes:
        for text in (ax.xaxis.label, ax.yaxis.label, ax.title):
            text.set_text(format_math_label(text.get_text()))
        if isinstance(ax, Axes3D):
            zlabel = ax.zaxis.label
            zlabel.set_text(format_math_label(zlabel.get_text()))
        legend = ax.get_legend()
        if legend is not None:
            title = legend.get_title()
            title.set_text(format_math_label(title.get_text()))
            for text in legend.get_texts():
                text.set_text(format_math_label(text.get_text()))
