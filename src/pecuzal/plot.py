"""
# Plots
Plots of the steps of PECUZAL.

Each function takes the steps to plot, in the order to plot them, and returns a new figure.
It plots exactly the given steps; to plot the selected embeddings only, pass

    ``[step for step in steps if step.selected >= 0] + [steps[-1]]``

Steps are ordered, so curves are colored with a single hue from light to dark.
Values at fiducial points are colored with a perceptually uniform colormap in which a larger value is darker.
Fiducial points are numbered ``t = 0, ..., n - 1``, as in ``data[t]``.

Time series are numbered from zero in the labels, as in the columns of ``data``.

Figures are sized as in a paper: as wide as the text of the ICML style, so that they are read without scaling.
The parts of a figure are labeled A, B, C, ... to refer to them.
``STYLE`` gives the matching fonts, font sizes, line widths, and spacing.
Matplotlib reads some of them when a figure is drawn, so both create and save the figures within the style:

    ``with matplotlib.rc_context(STYLE): plot_L(data, steps, projection).savefig("L.png")``

Requires ``matplotlib``. Figures are created without ``pyplot``, so no global state is touched.
"""

from collections.abc import Sequence
from string import ascii_uppercase
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Colormap, LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.figure import Figure, SubFigure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
from matplotlib.typing import RcKeyType

from .l_statistic import alpha
from .pecuzal import L, apply, first_negative_local_minimum
from .step import Step

# inches
TEXT_WIDTH = 6.75  # ICML; NeurIPS has 5.5
CURVE_HEIGHT = 3.0  # axes of curves
HEATMAP_HEIGHT = 1.2  # row of heatmaps
COLORBAR_THICKNESS = 0.08
COLORBAR_ROOM = 0.6  # color bar below a grid of axes, with its ticks and its label

# points
FONT_SIZE = 8.0
MARKER_SIZE = 4.5
RING_WIDTH = 1.0

# height in inches of a legend entry: a line and the default spacing of half a line
LEGEND_ROW = 1.5 * FONT_SIZE / 72.0
# height in inches of the tick labels and the label of a horizontal axis
AXIS_ROOM = 2.5 * FONT_SIZE / 72.0
# distance in inches between stacked heatmaps: a line, for the halves of the tick labels at their edges
STACK_GAP = FONT_SIZE / 72.0
# height in inches of a title: a line and its distance from the axes
TITLE_ROOM = 1.5 * FONT_SIZE / 72.0

STYLE: dict[RcKeyType, Any] = {
    # Times-compatible fonts bundled with matplotlib, as in the body text of the NeurIPS and the ICML styles
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": FONT_SIZE,
    "axes.titlesize": "medium",
    "axes.labelsize": "medium",
    "legend.fontsize": "medium",
    "xtick.labelsize": FONT_SIZE - 1.0,
    "ytick.labelsize": FONT_SIZE - 1.0,
    # half the default distance of the titles and the labels from the axes
    "axes.titlepad": 3.0,
    "axes.labelpad": 2.0,
    "lines.linewidth": 1.25,
    "axes.linewidth": 0.6,
    "grid.linewidth": 0.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    # embed TrueType fonts instead of Type 3 fonts, which the ICML style forbids
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    # resolution of the rasterized heatmaps and points
    "savefig.dpi": 300,
}

SURFACE = "white"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# one hue, from light to dark
ORDINAL = LinearSegmentedColormap.from_list(
    "ordinal", ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
)
# perceptually uniform, with monotone lightness, and distinguishable with color vision deficiencies;
# reversed so that a larger value is darker, that is, more salient on the light surface
SEQUENTIAL = colormaps["viridis_r"]
# two hues with a neutral midpoint, which recedes into the light surface: blue for a decrease and red for an increase
DIVERGING = colormaps["RdBu_r"]


def colors(count: int) -> npt.NDArray[np.floating]:
    """RGBA color of each of ``count`` ordered items, shape ``(count, 4)``."""
    return ORDINAL(np.linspace(0.0, 1.0, count) if count > 1 else np.array([0.5]))


def coordinate(delay: int, series: int) -> str:
    """Label of the coordinate ``s_j(t + tau)``."""
    return f"$s_{{{series}}}(t)$" if delay == 0 else f"$s_{{{series}}}(t + {delay})$"


def embedding(coordinates: npt.NDArray[np.intp]) -> str:
    """Label of the embedding ``x(t)`` by ``coordinates``, shape ``(2, d)``."""
    return "(" + ", ".join(coordinate(delay, series) for delay, series in coordinates.T.tolist()) + ")"


def delay_label(series: int) -> str:
    """Label of the delay ``tau`` of the time series ``j``."""
    return f"$\\tau$ of $s_{{{series}}}$"


def candidate(x, y, color, *, selected: bool, marker: Literal["v", "<"] = "v", label: str | None = None) -> Line2D:
    """Marker of a candidate: a hollow triangle, or a filled triangle with a ring in the surface color if it is selected."""
    if selected:
        return Line2D(
            x,
            y,
            linestyle="none",
            marker=marker,
            color=color,
            # as large as the hollow triangle without the ring
            markersize=MARKER_SIZE + 2.0 * RING_WIDTH,
            markeredgecolor=SURFACE,
            markeredgewidth=RING_WIDTH,
            zorder=3.0,
            label=label,
        )
    return Line2D(
        x, y, linestyle="none", marker=marker, color=color, markersize=MARKER_SIZE, markerfacecolor=SURFACE, markeredgewidth=RING_WIDTH, label=label
    )


def candidate_handles(marker: Literal["v", "<"]) -> list[Line2D]:
    """Legend entries of the markers of ``candidate``."""
    return [
        candidate([], [], TEXT_SECONDARY, selected=False, marker=marker, label="candidate"),
        candidate([], [], TEXT_SECONDARY, selected=True, marker=marker, label="selected"),
    ]


def point(x, y, color, *, linestyle: Literal["none", ":"] = "none", label: str | None = None) -> Line2D:
    """Points with a ring in the surface color, optionally joined by a line."""
    return Line2D(
        x,
        y,
        linestyle=linestyle,
        marker="o",
        color=color,
        markersize=MARKER_SIZE + RING_WIDTH,
        markeredgecolor=SURFACE,
        markeredgewidth=RING_WIDTH,
        zorder=4.0,
        label=label,
    )


def panel(ax: Axes, label: str) -> None:
    """Bold ``label`` of a part of a figure, before the left title of ``ax``, which is the first axes of the part."""
    ax.set_title(f"$\\mathbf{{{label}}}$  {ax.get_title(loc='left')}".rstrip(), loc="left", fontsize="medium")


def stack(host: Axes, gaps: Sequence[float]) -> list[Axes]:
    """
    Axes of equal height that fill ``host`` from top to bottom, with ``gaps[i]`` of the height of ``host`` between the axes ``i`` and ``i + 1``.

    Only the title of ``host`` is drawn.
    """
    host.set_axis_off()
    height = (1.0 - sum(gaps)) / (len(gaps) + 1)
    tops = np.cumsum([0.0, *(height + gap for gap in gaps)])
    axes = [host.inset_axes((0.0, 1.0 - top - height, 1.0, height)) for top in tops.tolist()]
    for ax in axes:
        style(ax)
    return axes


def style(ax: Axes) -> None:
    """Colors of ``ax``, with a grid and without the top and the right spines."""
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_SECONDARY, color=AXIS)
    ax.xaxis.label.set_color(TEXT_SECONDARY)
    ax.yaxis.label.set_color(TEXT_SECONDARY)
    ax.title.set_color(TEXT_PRIMARY)


def grid(fig: Figure | SubFigure, widths: Sequence[float], heights: Sequence[float]) -> list[list[Axes]]:
    """Grid of axes of the given relative widths and heights in ``fig``, as a list of rows."""
    axes = fig.subplots(len(heights), len(widths), sharex=True, sharey=True, squeeze=False, width_ratios=widths, height_ratios=heights)
    for ax in axes.flat:
        style(ax)
    return axes.tolist()


def figure(widths: Sequence[float], heights: Sequence[float], *, footer: float = 0.0) -> tuple[Figure, list[list[Axes]]]:
    """Figure with a grid of axes of the given widths and heights, as a list of rows, and ``footer`` more inches for what is placed below it."""
    fig = Figure(figsize=(sum(widths), sum(heights) + footer), layout="constrained", facecolor=SURFACE)
    return fig, grid(fig, widths, heights)


def colorbar(
    fig: Figure | SubFigure,
    norm: Normalize,
    axes: Sequence[Axes],
    *,
    label: str,
    extend: Literal["both", "max"],
    cmap: Colormap = SEQUENTIAL,
    location: Literal["right", "bottom"] = "right",
) -> None:
    """
    Color bar of ``cmap`` with ``norm``, shared by ``axes`` and placed at their ``location``.

    It is as long as ``axes`` and ``COLORBAR_THICKNESS`` thick before the layout makes room for the labels, which scales it down.
    """
    extent = Bbox.union([ax.get_position() for ax in axes])
    width, height = extent.width * fig.bbox.width / fig.dpi, extent.height * fig.bbox.height / fig.dpi
    length, across = (width, height) if location == "bottom" else (height, width)

    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        label=label,
        extend=extend,
        location=location,
        fraction=COLORBAR_THICKNESS / across,
        aspect=length / COLORBAR_THICKNESS,
        pad=0.02,
        # keep the anchors of ``axes``
        panchor=False,
    )
    style_colorbar(bar)


def style_colorbar(bar: Colorbar) -> None:
    """Colors of ``bar``, without its outline."""
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=TEXT_SECONDARY, color=AXIS, which="both")
    bar.long_axis.label.set_color(TEXT_SECONDARY)


def label_panels(axes: Sequence[Axes]) -> None:
    """Bold labels A, B, C, ... of ``axes``, if there are several."""
    if len(axes) > 1:
        for label, ax in zip(ascii_uppercase, axes, strict=False):
            panel(ax, label)


def local_cost(step: Step) -> npt.NDArray[np.floating]:
    """
    Local cost ``c(t, T_M) = alpha^2 E^2(t, T_M) / V_x(t)`` of ``step`` for ``T_M = 2, ..., max_delay``.

    Parameters
    ----------
    step : Step
        Step to compute the local cost of.

    Returns
    -------
    np.ndarray, shape (max_delay - 1, n)
        ``c(t, T_M)`` at ``[T_M - 2, t]``.
    """
    E_sq = np.cumsum(step.V_y, axis=0) / np.arange(1, len(step.V_y) + 1, dtype=step.V_y.dtype)[:, None]
    return E_sq[1:] / step.V_x * alpha(step.V_x) ** 2


def log_norm(values: npt.NDArray[np.floating]) -> LogNorm:
    """Logarithmic color scale from the 1st to the 99th percentile of the positive ``values``."""
    positive = values[values > 0]
    return LogNorm(*np.percentile(positive, [1.0, 99.0]), clip=True) if positive.size > 0 else LogNorm()


def ratio_norm(ratios: npt.NDArray[np.floating]) -> LogNorm:
    """Logarithmic color scale symmetric about 1, up to the 99th percentile of the absolute logarithm of the positive finite ``ratios``."""
    finite = ratios[np.isfinite(ratios) & (ratios > 0)]
    spread = float(np.exp(np.percentile(np.abs(np.log(finite)), 99.0))) if finite.size > 0 else 10.0
    return LogNorm(1.0 / spread, spread, clip=True)


def epsilon_norm(steps: Sequence[Step]) -> Normalize:
    """Linear color scale from zero to the 99th percentile of the continuity statistics of ``steps``."""
    return Normalize(0.0, float(np.percentile(np.stack([step.epsilon for step in steps]), 99.0)), clip=True)


def heatmap(ax: Axes, values: npt.NDArray[np.floating], norm: Normalize, first: int) -> None:
    """Heatmap of ``values[i, t]`` at the vertical position ``first + i`` and the horizontal position ``t``."""
    rows, n = values.shape
    ax.imshow(
        values, cmap=SEQUENTIAL, norm=norm, aspect="auto", origin="lower", extent=(-0.5, n - 0.5, first - 0.5, first + rows - 0.5), rasterized=True
    )
    ax.grid(False)


def continuity_heatmap(ax: Axes, step: Step, j: int, norm: Normalize) -> None:
    """Heatmap of ``epsilon(tau, j, t)`` of ``step``, with its candidates in the time series ``j`` marked at the right."""
    heatmap(ax, step.epsilon[:, j], norm, 0)

    delays, series = step.candidates
    for p in np.flatnonzero(series == j).tolist():
        # at the right of the heatmap: horizontal position in the axes coordinates, vertical position in the data coordinates
        marker = candidate([1.02], [delays[p]], TEXT_SECONDARY, selected=p == step.selected, marker="<")
        marker.set_transform(ax.get_yaxis_transform())
        marker.set_clip_on(False)
        ax.add_line(marker)


def scatter(
    ax: Axes,
    horizontal: npt.NDArray[np.floating],
    vertical: npt.NDArray[np.floating],
    values: npt.NDArray[np.floating],
    norm: Normalize,
    *,
    cmap: Colormap = SEQUENTIAL,
) -> None:
    """Points colored by the positive finite ``values``, those farther from the center of ``norm`` on top."""
    distance = np.abs(norm(values) - 0.5) if cmap is DIVERGING else values
    order = np.argsort(distance)
    order = order[np.isfinite(values[order]) & (values[order] > 0)]
    ax.scatter(horizontal[order], vertical[order], c=values[order], cmap=cmap, norm=norm, s=1.0, linewidths=0.0, rasterized=True)


def validate_projection(data: npt.NDArray[np.floating], projection: npt.NDArray[np.intp], n: int) -> None:
    """
    Check that ``projection`` embeds ``data`` at the fiducial points ``t = 0, ..., n - 1``.

    Parameters
    ----------
    data : np.ndarray, shape (N, M)
        Time series given to ``pecuzal``.
    projection : np.ndarray, shape (2, 2)
        Delays (row 0) and time series (row 1) of the horizontal and the vertical axes.
    n : int
        Number of the fiducial points.

    Raises
    ------
    ValueError
        If ``data`` is not a 2D array.
    ValueError
        If ``projection`` does not have the shape ``(2, 2)``.
    ValueError
        If ``projection`` is out of the range of ``data``.
    """
    if data.ndim != 2:
        raise ValueError(f"data must be a 2D array, got data.ndim={data.ndim}")
    if projection.shape != (2, 2):
        raise ValueError(f"projection must have the shape (2, 2), got projection.shape={projection.shape}")

    delays, series = projection
    if (projection < 0).any() or n + delays.max() > len(data) or series.max() >= data.shape[1]:
        raise ValueError(f"projection must be in the range of data, got projection={projection.tolist()} and data.shape={data.shape}")


def transitions[T: (np.float32, np.float64)](
    steps: Sequence[Step[T]],
    Ls: npt.NDArray[T],
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """
    Steps ``k`` whose selected candidate ``c`` gives another step ``k_c``, and the position ``m`` of ``Delta L_c`` of ``c``.

    The embedding of ``steps[k_c]`` is that of ``steps[k]`` with ``c`` appended,
    and ``Delta L_c`` is attained at ``T_M = m + 2``.

    Parameters
    ----------
    steps : sequence of Step
        Steps to search in.
    Ls : np.ndarray, shape (len(steps), max_delay - 1)
        ``L(T_M)`` of each step at ``[k, T_M - 2]``.

    Returns
    -------
    k : np.ndarray, shape (P,)
        Index of the step.
    k_c : np.ndarray, shape (P,)
        Index of the step with the selected candidate appended.
    m : np.ndarray, shape (P,)
        Position of ``Delta L_c`` in ``Ls[k_c] - Ls[k]``.
    """
    appended = {k: np.column_stack((step.coordinates, step.candidates[:, step.selected])) for k, step in enumerate(steps) if step.selected >= 0}
    pairs = [(k, k_c) for k, x in appended.items() for k_c, step in enumerate(steps) if np.array_equal(x, step.coordinates)]
    k, k_c = np.array(pairs, dtype=np.intp).reshape(-1, 2).T
    (m, *_) = first_negative_local_minimum((Ls[k_c] - Ls[k]).T)
    return k, k_c, m


def plot_L[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    steps: Sequence[Step[T]],
    projection: npt.NDArray[np.intp],
) -> Figure:
    """
    L statistic ``L(T_M)`` of each step as a function of ``T_M = 2, ..., max_delay``,
    and the local cost before and after each selected candidate is appended.

    The upper part corresponds to Uzal et al. (2011), Fig. 1, which plots the L statistic of one embedding per curve,
    and to Kraemer et al. (2021), Fig. 4. Here each curve is a step, and the horizontal axis is ``T_M``,
    because the delays of each step are already chosen.

    For each step whose selected candidate gives another of the given steps, ``Delta L_c`` of the selected candidate is plotted
    as a vertical dotted line between the two curves at the ``T_M`` at which it is attained, with a point on each curve.
    This is the value used by PECUZAL to select the candidate.

    The lower part corresponds to Uzal et al. (2011), Fig. 2, and is the upper part without the mean over the fiducial points:
    one row of axes for each vertical dotted line, at its ``T_M``, color-coded on a two-dimensional projection of the time series.

    The local cost at the fiducial point ``t`` is defined by

        ``c(t, T_M) = ( E^2(t, T_M) / V_x(t) ) / ( (1 / n) sum_t' ( 1 / V_x(t') ) )``

    so that its mean over ``t`` satisfies ``L(T_M) = (1 / 2) log10( (1 / n) sum_t c(t, T_M) )``.

    Each row consists of, from left to right,

      1. the local cost ``c(t, T_M)`` of the step,
      2. the local cost ``c_c(t, T_M)`` of the step with the selected candidate ``c`` appended,
      3. their ratio ``r(t) = c_c(t, T_M) / c(t, T_M)``.

    The titles give ``T_M``, the selected candidate ``c`` after a plus sign, and ``Delta L_c``.
    The curves are labeled A, and the local costs and the ratio of the step ``k``, numbered from one, are labeled kB and kC.

    The means over ``t`` of 1 and 2 give the two points of the vertical dotted line, and the ratio decomposes ``Delta L_c`` into the fiducial points:

        ``Delta L_c = (1 / 2) log10( sum_t w(t) r(t) )``, ``w(t) = c(t, T_M) / sum_t' c(t', T_M)``

    Each fiducial point ``t`` is plotted at ``data[t + delays, series]``, where ``delays, series = projection``,
    in the same way as the coordinates of a step.

    The local costs share the color scale, which is logarithmic and spans from the 1st to the 99th percentile of the positive local costs of all rows.
    The color scale of the ratio is logarithmic and symmetric about 1, and spans up to the 99th percentile of ``| log r(t) |`` of all rows.
    Values outside a color scale are drawn in the color of the nearest end.
    Points with a larger local cost, or with a ratio farther from 1, are drawn on top. Points with zero local cost are not drawn.

    Parameters
    ----------
    data : np.ndarray, shape (N, M)
        Time series given to ``pecuzal``.
    steps : sequence of Step
        Steps to plot, one curve per step.
    projection : np.ndarray, shape (2, 2)
        Delays (row 0) and time series (row 1) of the horizontal and the vertical axes of the lower part.
        Delays must be in ``0, ..., 2 * max_delay``.

    Returns
    -------
    Figure
        Figure with the axes of the curves, and below it a grid of axes with two color bars if there is a vertical dotted line.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    ValueError
        If ``data`` is not a 2D array.
    ValueError
        If ``projection`` does not have the shape ``(2, 2)``.
    ValueError
        If ``projection`` is out of the range of ``data``.
    """
    if len(steps) == 0:
        raise ValueError("steps must be nonempty.")
    n = len(steps[0].V_x)
    validate_projection(data, projection, n)

    palette = colors(len(steps))
    Ls = np.stack([L(step.V_x, step.V_y) for step in steps])
    ks, kcs, ms = transitions(steps, Ls)
    has_transitions = len(ks) > 0

    side = TEXT_WIDTH / 3
    heights = [CURVE_HEIGHT + LEGEND_ROW * (len(steps) + 1)] + [side * len(ks) + COLORBAR_ROOM] * has_transitions
    fig = Figure(figsize=(TEXT_WIDTH, sum(heights)), layout="constrained", facecolor=SURFACE)
    upper, *lower = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]

    ((ax,),) = grid(upper, [1.0], [1.0])

    for step, color, curve in zip(steps, palette, Ls, strict=True):
        ax.plot(np.arange(2, Ls.shape[1] + 2), curve, color=color, label=embedding(step.coordinates))

    for k, k_c, m in zip(ks.tolist(), kcs.tolist(), ms.tolist(), strict=True):
        ax.plot([m + 2, m + 2], [Ls[k, m], Ls[k_c, m]], color=palette[k_c], linestyle=":", zorder=3.0)
        ax.add_line(point([m + 2], [Ls[k, m]], palette[k]))
        ax.add_line(point([m + 2], [Ls[k_c, m]], palette[k_c]))
    if has_transitions:
        ax.add_line(point([], [], TEXT_SECONDARY, linestyle=":", label="$\\Delta L_c$ of the selected candidate"))

    ax.set_xlabel("$T_M$")
    ax.set_ylabel("$L$")
    panel(ax, "A")
    upper.legend(loc="outside lower left", frameon=False, labelcolor=TEXT_PRIMARY)

    if not has_transitions:
        return fig

    horizontal, vertical = apply(projection, data)[:n].T

    costs = np.stack([local_cost(step) for step in steps])
    cost, cost_c = costs[ks, ms], costs[kcs, ms]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = cost_c / cost
    delta_L = Ls[kcs, ms] - Ls[ks, ms]

    cost_norm = log_norm(np.stack((cost, cost_c)))
    r_norm = ratio_norm(ratios)

    x_label, y_label = (coordinate(delay, j) for delay, j in projection.T.tolist())
    axes = grid(lower[0], [1.0] * 3, [1.0] * len(ks))

    for row, k, m, c, c_c, r, dL in zip(axes, ks.tolist(), ms.tolist(), cost, cost_c, ratios, delta_L.tolist(), strict=True):
        scatter(row[0], horizontal, vertical, c, cost_norm)
        scatter(row[1], horizontal, vertical, c_c, cost_norm)
        scatter(row[2], horizontal, vertical, r, r_norm, cmap=DIVERGING)

        delay, j = steps[k].candidates[:, steps[k].selected].tolist()
        row[0].set_title(f"$T_M = {m + 2}$", loc="left")
        row[1].set_title(f"$+$ {coordinate(delay, j)}", loc="left")
        row[2].set_title(f"$\\Delta L_c = {dL:.3f}$", loc="left")
        # numbered as the steps are in ``plot_steps``
        panel(row[0], f"{k + 1}B")
        panel(row[2], f"{k + 1}C")
        row[0].set_ylabel(y_label)

    for ax in axes[-1]:
        ax.set_xlabel(x_label)

    # below the columns, so that the columns are equally spaced
    colorbar(lower[0], cost_norm, [ax for row in axes for ax in row[:2]], label="local cost", extend="both", location="bottom")
    colorbar(lower[0], r_norm, [row[2] for row in axes], label="ratio of local costs", extend="both", cmap=DIVERGING, location="bottom")

    return fig


def plot_continuity(steps: Sequence[Step]) -> Figure:
    """
    Mean continuity statistic ``< epsilon >(tau, j)`` of each step as a function of the delay ``tau = 0, ..., max_delay``.

    Corresponds to Kraemer et al. (2021), Fig. 3 (A).

    Candidates are marked with hollow triangles, and the selected candidate with a filled triangle.

    Parameters
    ----------
    steps : sequence of Step
        Steps to plot, one curve per step in each axes.

    Returns
    -------
    Figure
        Figure with a row of axes, one for each time series ``j``, labeled A, B, C, ... if there are several.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    """
    if len(steps) == 0:
        raise ValueError("steps must be nonempty.")

    M = steps[0].epsilon.shape[1]
    fig, (axes,) = figure([TEXT_WIDTH / M] * M, [CURVE_HEIGHT], footer=LEGEND_ROW * len(steps))
    palette = colors(len(steps))

    for step, color in zip(steps, palette, strict=True):
        mean = step.epsilon.mean(axis=-1)

        for j, ax in enumerate(axes):
            ax.plot(mean[:, j], color=color)
        for p, (delay, j) in enumerate(step.candidates.T.tolist()):
            axes[j].add_line(candidate([delay], [mean[delay, j]], color, selected=p == step.selected))

    for j, ax in enumerate(axes):
        ax.set_title(f"$s_{{{j}}}(t + \\tau)$", fontsize="medium")
        ax.set_xlabel("$\\tau$")
    axes[0].set_ylabel("$\\langle \\varepsilon \\rangle$")
    label_panels(axes)

    handles = [Line2D([], [], color=color, label=embedding(step.coordinates)) for step, color in zip(steps, palette, strict=True)]
    fig.legend(handles=handles, loc="outside lower left", frameon=False, labelcolor=TEXT_PRIMARY)
    fig.legend(handles=candidate_handles("v"), loc="outside lower right", frameon=False, labelcolor=TEXT_PRIMARY)

    return fig


def plot_L_heatmap(steps: Sequence[Step]) -> Figure:
    """
    Local cost ``c(t, T_M)`` of each step at each fiducial point ``t`` and each ``T_M = 2, ..., max_delay``, as heatmaps.

    This is ``plot_L`` without the mean over the fiducial points:
    ``L(T_M) = (1 / 2) log10( (1 / n) sum_t c(t, T_M) )``, where ``c(t, T_M)`` is the local cost defined in ``plot_L``.

    All steps share the color scale, which is logarithmic and spans from the 1st to the 99th percentile
    of the positive local costs of all steps. Values outside it are drawn in the color of the nearest end.

    Parameters
    ----------
    steps : sequence of Step
        Steps to plot, one heatmap per step.

    Returns
    -------
    Figure
        Figure with a column of axes, one for each step, and a color bar.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    """
    if len(steps) == 0:
        raise ValueError("steps must be nonempty.")

    costs = np.stack([local_cost(step) for step in steps])
    norm = log_norm(costs)

    fig, axes = figure([TEXT_WIDTH], [HEATMAP_HEIGHT] * len(steps))

    for (ax,), step, cost in zip(axes, steps, costs, strict=True):
        heatmap(ax, cost, norm, 2)
        ax.set_title(embedding(step.coordinates), fontsize="medium", loc="left")
        ax.set_ylabel("$T_M$")
    axes[-1][0].set_xlabel("$t$")

    colorbar(fig, norm, [ax for row in axes for ax in row], label="local cost", extend="both")

    return fig


def plot_continuity_heatmap(steps: Sequence[Step]) -> Figure:
    """
    Continuity statistic ``epsilon(tau, j, t)`` of each step at each fiducial point ``t`` and each delay ``tau = 0, ..., max_delay``, as heatmaps.

    This is ``plot_continuity`` without the mean over the fiducial points.

    Candidates are marked at the right of the heatmaps with hollow triangles, and the selected candidate with a filled triangle.

    All axes share the color scale, which is linear and spans from zero to the 99th percentile of the continuity statistics of all steps.
    Values above it are drawn in the color of the upper end.

    Parameters
    ----------
    steps : sequence of Step
        Steps to plot, one row of heatmaps per step.

    Returns
    -------
    Figure
        Figure with a grid of axes, one row for each step and one column for each time series ``j``, and a color bar.
        The columns are labeled A, B, C, ... if there are several.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    """
    if len(steps) == 0:
        raise ValueError("steps must be nonempty.")

    M = steps[0].epsilon.shape[1]
    norm = epsilon_norm(steps)

    fig, axes = figure([TEXT_WIDTH / M] * M, [HEATMAP_HEIGHT] * len(steps), footer=LEGEND_ROW)

    for row, step in zip(axes, steps, strict=True):
        for j, ax in enumerate(row):
            continuity_heatmap(ax, step, j, norm)
            ax.set_ylabel(delay_label(j))
        row[0].set_title(embedding(step.coordinates), fontsize="medium", loc="left")

    for ax in axes[-1]:
        ax.set_xlabel("$t$")
    label_panels(axes[0])

    colorbar(fig, norm, [ax for row in axes for ax in row], label="$\\varepsilon$", extend="max")
    fig.legend(handles=candidate_handles("<"), loc="outside lower center", ncols=2, frameon=False, labelcolor=TEXT_PRIMARY)

    return fig


def plot_steps[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    steps: Sequence[Step[T]],
    projection: npt.NDArray[np.intp],
) -> Figure:
    """
    The continuity statistic and the local cost of each step at each fiducial point in one figure.

    The steps are numbered from one and separated by dotted lines. Step ``k`` consists of

      kA. on the left, from top to bottom, the continuity statistic ``epsilon(tau, j, t)`` of each time series ``j``,
          as in ``plot_continuity_heatmap``,
      kB. below it, the local cost ``c(t, T_M)`` for ``T_M = 2, ..., max_delay``, as in ``plot_L_heatmap``,
      kC. in the middle, the local cost ``c(t, T_M)`` of the step above the local cost ``c_c(t, T_M)`` of the step
          with its selected candidate ``c`` appended, at the ``T_M`` at which ``Delta L_c`` is attained, which is the title,
          color-coded on a two-dimensional projection of the time series, as in the lower part of ``plot_L``,
      kD. on the right, their ratio ``c_c(t, T_M) / c(t, T_M)`` on the same projection, with ``Delta L_c`` as the title.

    kC and kD are left blank for a step whose selected candidate does not give another of the given steps.

    The axes are the same in all steps, so they are named once, below the color bars, and the projections have no ticks.

    The heatmaps are stacked, so that they share the horizontal axis ``t``. The local costs of kB and kC share the color scale,
    which is logarithmic and spans from the 1st to the 99th percentile of the positive local costs of all steps and all ``T_M = 2, ..., max_delay``.
    The color scales of the continuity statistic and of the ratio are those of ``plot_continuity_heatmap`` and ``plot_L``.

    Parameters
    ----------
    data : np.ndarray, shape (N, M)
        Time series given to ``pecuzal``.
    steps : sequence of Step
        Steps to plot, one row of axes per step.
    projection : np.ndarray, shape (2, 2)
        Delays (row 0) and time series (row 1) of the horizontal and the vertical axes of kC and kD.
        Delays must be in ``0, ..., 2 * max_delay``.

    Returns
    -------
    Figure
        Figure with one part per step, and below them three color bars and the legend.

    Raises
    ------
    ValueError
        If ``steps`` is empty.
    ValueError
        If ``data`` is not a 2D array.
    ValueError
        If ``projection`` does not have the shape ``(2, 2)``.
    ValueError
        If ``projection`` is out of the range of ``data``.
    """
    if len(steps) == 0:
        raise ValueError("steps must be nonempty.")
    n = len(steps[0].V_x)
    validate_projection(data, projection, n)

    horizontal, vertical = apply(projection, data)[:n].T

    M = steps[0].epsilon.shape[1]
    Ls = np.stack([L(step.V_x, step.V_y) for step in steps])
    ks, kcs, ms = transitions(steps, Ls)

    costs = np.stack([local_cost(step) for step in steps])
    cost, cost_c = costs[ks, ms], costs[kcs, ms]
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = cost_c / cost
    delta_L = Ls[kcs, ms] - Ls[ks, ms]

    continuity_norm = epsilon_norm(steps)
    cost_norm = log_norm(costs)
    r_norm = ratio_norm(ratios)

    x_label, y_label = (coordinate(delay, j) for delay, j in projection.T.tolist())
    # what the axes are, once for all steps instead of on each of them
    notes = [
        f"A: {', '.join(delay_label(j) for j in range(M))} against $t$" + ", from top to bottom" * (M > 1) + "; B: $T_M$ against $t$",
        "C: local cost at $T_M$ without (top) and with (bottom) the selected candidate; D: their ratio",
        f"C, D: {y_label} against {x_label}",
    ]

    # one part per step, the last of which also has the labels of the axis ``t``, and one for the color bars and the legend
    side = TEXT_WIDTH / 3
    widths = [TEXT_WIDTH / 2, side / 2, side]
    # the legend has the notes, a row of markers, and its padding
    heights = [side] * (len(steps) - 1) + [side + AXIS_ROOM, COLORBAR_ROOM + LEGEND_ROW * (len(notes) + 2)]
    fig = Figure(figsize=(TEXT_WIDTH, sum(heights)), layout="constrained", facecolor=SURFACE)
    *blocks, footer = fig.subfigures(len(heights), 1, height_ratios=heights, squeeze=False)[:, 0]

    # each step: on the left half, the heatmaps of A and B; on the right half, the two square axes of C, one above the other, and the square axes of D
    strips, projections = [], []
    for k, (block, step) in enumerate(zip(blocks, steps, strict=True)):
        cells = block.add_gridspec(2, 3, width_ratios=widths)
        host = block.add_subplot(cells[:, 0])
        host.set_title(embedding(step.coordinates), loc="left")
        panel(host, f"{k + 1}A")

        # the heatmaps of A, and that of B below its label
        strips.append(stack(host, [STACK_GAP / side] * (M - 1) + [TITLE_ROOM / side]))
        panel(strips[-1][M], f"{k + 1}B")
        for j, ax in enumerate(strips[-1][:M]):
            continuity_heatmap(ax, step, j, continuity_norm)
        heatmap(strips[-1][M], costs[k], cost_norm, 2)

        projections.append([block.add_subplot(cells[0, 1]), block.add_subplot(cells[1, 1]), block.add_subplot(cells[:, 2])])
        for ax in projections[-1]:
            style(ax)
            ax.set_visible(False)
            ax.set_box_aspect(1.0)
            ax.tick_params(length=0.0, labelbottom=False, labelleft=False)

    bottom = strips[-1][-1]
    for ax in [ax for block in strips for ax in block]:
        # few ticks, because the heatmaps are low
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(bottom=False, labelbottom=False)
        if ax is not bottom:
            ax.sharex(bottom)
    bottom.tick_params(bottom=True, labelbottom=True)
    bottom.set_xlabel("$t$")

    for ax in [ax for block in projections for ax in block][1:]:
        ax.sharex(projections[0][0])
        ax.sharey(projections[0][0])

    for k, m, c, c_c, r, dL in zip(ks.tolist(), ms.tolist(), cost, cost_c, ratios, delta_L.tolist(), strict=True):
        before, after, ratio = projections[k]
        scatter(before, horizontal, vertical, c, cost_norm)
        scatter(after, horizontal, vertical, c_c, cost_norm)
        scatter(ratio, horizontal, vertical, r, r_norm, cmap=DIVERGING)

        before.set_title(f"$T_M = {m + 2}$", loc="left")
        ratio.set_title(f"$\\Delta L_c = {dL:.3f}$", loc="left")
        panel(before, f"{k + 1}C")
        panel(ratio, f"{k + 1}D")
        for ax in (before, after, ratio):
            ax.set_visible(True)

    for block in blocks[1:]:
        block.add_artist(Line2D([0.0, 1.0], [1.0, 1.0], transform=block.transSubfigure, color=AXIS, linestyle=":"))

    bars = [(continuity_norm, "$\\varepsilon$", "max", SEQUENTIAL), (cost_norm, "local cost", "both", SEQUENTIAL)]
    if len(ks) > 0:
        bars.append((r_norm, "ratio of local costs", "both", DIVERGING))

    cells = footer.add_gridspec(1, 3, width_ratios=widths)
    for column, (width, (norm, label, extend, cmap)) in enumerate(zip(widths, bars, strict=False)):
        cax = footer.add_subplot(cells[0, column])
        cax.set_box_aspect(COLORBAR_THICKNESS / width)
        cax.set_anchor("N")
        style_colorbar(footer.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", label=label, extend=extend))

    legend = footer.legend(
        handles=candidate_handles("<"), title="\n".join(notes), loc="outside lower center", ncols=2, frameon=False, labelcolor=TEXT_PRIMARY
    )
    legend.get_title().set(color=TEXT_SECONDARY, multialignment="center")

    return fig


__all__ = ["STYLE", "plot_L", "plot_L_heatmap", "plot_continuity", "plot_continuity_heatmap", "plot_steps"]
