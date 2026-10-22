"""Plots for the spatial autocorrelation diagnostics.

The functions here consume the reduced products of `lulc.validation.autocorrelation`: a `Curves`
instance and, optionally, the `VariogramFit` objects fitted to it.

Every plot puts the lag on a logarithmic axis, because the lag bins themselves
are logarithmically spaced. This decision is driven by the assumption that spatial correlation
decreases with the increase of the distance, and so we will have more more bins closer to the
left side of the plot.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from lulc.validation.autocorrelation import VARIOGRAM_MODELS, Curves, VariogramFit

# Colour of the vertical marker drawn at the inter-split gap.
GAP_COLOR = "#c0392b"


def _new_axes(ax: Axes | None, **kwargs) -> Axes:
    """Return the provided axes, or create a standalone one."""
    if ax is not None:
        return ax
    _, new_ax = plt.subplots(**kwargs)
    return new_ax


def _mark_gap(ax: Axes, gap_m: float | None, label: str = "inter-split gap") -> None:
    """Draw the vertical line at the buffer distance the splits are separated by."""
    if gap_m is None:
        return
    ax.axvline(
        gap_m,
        color=GAP_COLOR,
        linestyle="--",
        linewidth=1.2,
        label=f"{label} ({gap_m / 1000:.2f} km)",
    )


def plot_pair_counts(curves: Curves, ax: Axes | None = None) -> Axes:
    """Plot how many pairs survived in each lag bin.

    This is the diagnostic to read first. A bin whose count has collapsed —
    because its partner pixels fall outside the raster, or land on NaN — carries
    an estimate that is noise, and every other curve at that lag must be
    discounted accordingly.

    Parameters
    ----------
    curves : Curves
        The reduced pair statistics.
    ax : Axes, optional
        Axes to draw on. A new figure is created when omitted.

    Returns
    -------
    Axes
        The axes drawn on.
    """
    ax = _new_axes(ax)
    ax.plot(curves.lag_centers, curves.counts, marker="o", markersize=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("lag h [m]")
    ax.set_ylabel("surviving pairs")
    ax.set_title("Pairs per lag bin")
    ax.grid(True, which="both", alpha=0.2)

    return ax


def plot_variogram(
    curves: Curves,
    fits: list[VariogramFit] | None = None,
    gap_m: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot the empirical semivariogram and any fitted models.

    Parameters
    ----------
    curves : Curves
        The reduced pair statistics.
    fits : list[VariogramFit], optional
        Fitted models to overlay. Each is drawn as a smooth curve with its
        practical range marked, and labelled with its residual sum of squares so
        the better fit can be read straight off the legend.
    gap_m : float, optional
        Distance between splits, drawn as a vertical marker.
    ax : Axes, optional
        Axes to draw on. A new figure is created when omitted.

    Returns
    -------
    Axes
        The axes drawn on.
    """
    ax = _new_axes(ax)
    ax.plot(
        curves.lag_centers,
        curves.gamma,
        marker="o",
        markersize=3,
        linestyle="none",
        color="black",
        label="empirical",
    )

    for fit in fits or []:
        model = VARIOGRAM_MODELS[fit.name]
        # A dense grid so the spherical elbow at the range is not chamfered by
        # the sparse lag centres.
        h = np.geomspace(curves.lag_centers[0], curves.lag_centers[-1], 512)
        scale = (
            fit.practical_range
            if fit.name == "spherical"
            else fit.practical_range / 3.0
        )
        (line,) = ax.plot(
            h,
            model(h, fit.nugget, fit.sill, scale),
            label=f"{fit.name} (a={fit.practical_range:,.0f} m, rss={fit.rss:.3g})",
        )
        ax.axvline(
            fit.practical_range, color=line.get_color(), linestyle=":", linewidth=1.0
        )

    _mark_gap(ax, gap_m)

    ax.set_xscale("log")
    ax.set_xlabel("lag h [m]")
    ax.set_ylabel(r"$\gamma(h)$")
    ax.set_title("Semivariogram")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8)

    return ax


def plot_correlogram(
    curves: Curves,
    gap_m: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Plot both correlogram estimates together, as a stationarity check.

    The correlogram is computed from the variogram, the `rho_variogram`, which assumes second-order
    stationariery, and diretly from the covariance, the `rho_covariance`.
    Where the two separate, the field carries a **trend** across the AOI rather
    than pure autocorrelation, and a buffer does not fix a trend.

    Parameters
    ----------
    curves : Curves
        The reduced pair statistics.
    gap_m : float, optional
        Distance between splits, drawn as a vertical marker.
    ax : Axes, optional
        Axes to draw on. A new figure is created when omitted.

    Returns
    -------
    Axes
        The axes on which the correlograms are drawn.
    """
    ax = _new_axes(ax)

    ax.plot(
        curves.lag_centers,
        curves.rho_variogram,
        marker="o",
        markersize=3,
        label=r"$\rho$ from variogram",
    )

    ax.plot(
        curves.lag_centers,
        curves.rho_covariance,
        marker="s",
        markersize=3,
        label=r"$\rho$ from covariance",
    )
    ax.axhline(0.0, color="grey", linewidth=1.0)
    _mark_gap(ax, gap_m)

    ax.set_xscale("log")
    ax.set_xlabel("lag h [m]")
    ax.set_ylabel(r"$\rho(h)$")
    ax.set_title("Correlogram")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8)

    return ax


def plot_autocorrelation_summary(
    curves: Curves,
    fits: list[VariogramFit],
    gap_m: float | None = None,
    title: str | None = None,
) -> Figure:
    """Draw the three diagnostics side by side for a single field.

    The three genertated plots are: the variogram, the correlogram, and the pair per bin counts.

    Parameters
    ----------
    curves : Curves
        The reduced pair statistics.
    fits : list[VariogramFit]
        Fitted models to overlay on the variogram panel.
    gap_m : float, optional
        Distance between splits, drawn as a vertical marker. It should be the gap used in the
        buffer of the datasets.
    title : str, optional
        Figure-level title.

    Returns
    -------
    Figure
        The figure containing the three panels.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    plot_variogram(curves, fits, gap_m, ax=axes[0])
    plot_correlogram(curves, gap_m, ax=axes[1])
    plot_pair_counts(curves, ax=axes[2])

    if title is not None:
        fig.suptitle(title.title())

    fig.tight_layout()

    return fig


def plot_correlogram_comparison(
    curves_by_name: dict[str, Curves],
    gap_m: float | None = None,
    ax: Axes | None = None,
) -> Axes:
    """Overlay the correlograms of several fields on one axis.

    Used to compare channels — a spectral band against an index, or the same
    band across seasons — where the interesting quantity is which field
    decorrelates first, not the absolute level of any single curve.

    Parameters
    ----------
    curves_by_name : dict[str, Curves]
        Field name to its reduced pair statistics.
    gap_m : float, optional
        Distance between splits, drawn as a vertical marker.
    ax : Axes, optional
        Axes to draw on. A new figure is created when omitted.

    Returns
    -------
    Axes
        The axes drawn on.
    """
    ax = _new_axes(ax, figsize=(7, 4.5))

    for name, curves in curves_by_name.items():
        ax.plot(
            curves.lag_centers,
            curves.rho_variogram,
            marker="o",
            markersize=3,
            label=name,
        )

    ax.axhline(0.0, color="grey", linewidth=1.0)
    _mark_gap(ax, gap_m)

    ax.set_xscale("log")
    ax.set_xlabel("lag h [m]")
    ax.set_ylabel(r"$\rho(h)$")
    ax.set_title("Correlogram by channel")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(fontsize=8)

    return ax
