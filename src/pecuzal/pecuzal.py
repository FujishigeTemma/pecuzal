"""
# PECUZAL
PECUZAL answers "Which delayed copies of which time series should form the embedding?".

## 1. Embedding

Let ``s_1, ..., s_M`` be time series of length ``N``, given as the columns of ``data``,
and ``D`` be the maximum delay.

An embedding is defined by ``d`` coordinates ``(tau_1, j_1), ..., (tau_d, j_d)``,
each of which is a pair of a delay ``0 <= tau <= D`` and a time series ``j``:

    ``x(t) = ( s_{j_1}(t + tau_1), ..., s_{j_d}(t + tau_d) )``

All statistics are computed at the same fiducial points

    ``t = 0, ..., n - 1``, ``n = N - 2 D``

so that ``s_j(t + tau + T)`` exists for any delay ``tau <= D`` and horizon ``T <= D``.
Neighbors of ``x(t)`` are searched among the fiducial points outside the Theiler window.

## 2. Candidates

A coordinate ``(tau, j)`` adds no information to ``x`` if ``s_j(t + tau)`` is a function of ``x(t)``.
The continuity statistic ``epsilon(tau, j, t)`` of the mapping

    ``x(t) -> s_j(t + tau)``

quantifies how far ``s_j(t + tau)`` is from being a continuous function of ``x(t)`` at ``x(t)``.

The candidates are the coordinates ``(tau, j)``, not yet in ``x``, at which

    ``< epsilon >(tau, j) = (1 / n) sum_t epsilon(tau, j, t)``

has a local maximum with respect to ``tau``.
If the maximum is attained on consecutive delays, the smallest of them is taken,
and ``tau = D`` is never a local maximum because ``< epsilon >(D + 1, j)`` is unknown.

## 3. Delta L

An embedding is good if the future ``x(t + T)`` is a smooth function of ``x(t)``.

For each horizon ``T = 1, ..., D``, let ``V_x(t)`` and ``V_y(t, T)`` be the variances of the mapping

    ``x(t) -> x(t + T)``

at ``x(t)``, and ``alpha`` be the distance, as defined in the L statistic.
Averaging ``V_y`` over the first ``T_M`` horizons gives the L statistic for ``T_M = 2, ..., D``:

    ``E^2(t, T_M) = (1 / T_M) sum_{T = 1}^{T_M} V_y(t, T)``
    ``g^2(T_M) = (1 / n) sum_t E^2(t, T_M) / V_x(t)``
    ``L(T_M) = log10(alpha g(T_M))``

``T_M = 1`` is excluded because a single time step is too short to distinguish deterministic from stochastic time series.

``L(T_M)`` depends on ``T_M``, so embeddings are compared by the change of ``L`` instead.
For a candidate ``c``, let ``L_c(T_M)`` be the L statistic of ``x`` with ``c`` appended, and

    ``Delta L_c(T_M) = L_c(T_M) - L(T_M)``

``Delta L_c`` is its first negative local minimum, that is, ``Delta L_c(T_M)`` at the smallest ``T_M`` such that

    ``Delta L_c(T_M) < 0`` and ``Delta L_c(T_M) < Delta L_c(T_M + 1)``

or ``Delta L_c(D)`` if there is no such ``T_M``.

## 4. Algorithm

A step evaluates one embedding: its continuity statistics, variances, candidates, and their ``Delta L_c``.
In a step, the candidate with the smallest ``Delta L_c`` is selected if its ``Delta L_c < 0``.

  1. Evaluate ``x(t) = ( s_j(t) )`` for each ``j = 1, ..., M``,
     and select in the step that has the smallest ``Delta L_c`` among all of them.
  2. While a candidate is selected, evaluate ``x`` with it appended, and select in that step.

The embedding of the last step is the result.
If no candidate is selected in 1, no embedding is better than a single time series.

A candidate is not yet in ``x``, so ``x`` has at most ``(D + 1) M`` coordinates, and the algorithm stops.
"""

from collections.abc import Iterator

import numpy as np
import numpy.typing as npt

from .continuity_statistic import continuity_statistic
from .l_statistic import alpha, variances
from .step import Step


def apply[T: (np.float32, np.float64)](coordinates: npt.NDArray[np.intp], data: npt.NDArray[T]) -> npt.NDArray[T]:
    """
    Embedding ``x(t) = ( s_{j_1}(t + tau_1), ..., s_{j_d}(t + tau_d) )`` of ``data`` by ``coordinates``.

    Parameters
    ----------
    coordinates : np.ndarray, shape (2, d)
        Delays ``tau_1, ..., tau_d`` (row 0) and time series ``j_1, ..., j_d`` (row 1).
    data : np.ndarray, shape (N, M)
        Time series ``s_1, ..., s_M`` as columns.

    Returns
    -------
    np.ndarray, shape (N - max(tau), d)
        ``x(t)`` at ``[t]`` for every ``t`` at which it exists.
    """
    delays, series = coordinates
    t = np.arange(len(data) - delays.max())
    return data[t[:, None] + delays, series]


def local_maxima(curves: npt.NDArray[np.floating]) -> tuple[npt.NDArray[np.intp], ...]:
    """
    Local maxima of each curve ``curves[:, ...]`` with respect to the first axis.

    ``curves[i, ...]`` is a local maximum if::

        curves[i - 1, ...] < curves[i, ...] = ... = curves[i', ...] > curves[i' + 1, ...]   for some i' >= i

    where the first inequality is not required for ``i = 0``.
    That is, if the maximum is attained on consecutive rows, the first of them is taken,
    and the last row is never a local maximum.

    Parameters
    ----------
    curves : np.ndarray, shape (R, ...)
        Curves along the first axis.

    Returns
    -------
    tuple of np.ndarray
        Fancy index of the local maxima, in the order of ``np.nonzero``.
    """
    change = np.sign(np.diff(curves, axis=0))  # change[i] is the sign of curves[i + 1] - curves[i]
    first = np.ones_like(change[:1], dtype=np.bool_)

    preceded = np.concatenate((first, change[:-1] > 0))

    # the first nonzero change at or after each row, or the last change if there is none
    rows = np.arange(len(change)).reshape(-1, *[1] * (change.ndim - 1))
    nonzero = np.where(change != 0, rows, len(change) - 1)
    following = np.take_along_axis(change, np.minimum.accumulate(nonzero[::-1])[::-1], axis=0)

    return np.nonzero(np.concatenate((preceded & (following < 0), ~first)))


def first_negative_local_minimum(curves: npt.NDArray[np.floating]) -> tuple[npt.NDArray[np.intp], ...]:
    """
    First negative local minimum of each curve ``curves[:, ...]`` with respect to the first axis.

    It is ``curves[i, ...]`` at the smallest ``i`` such that::

        curves[i, ...] < 0 and curves[i, ...] < curves[i + 1, ...]

    or the last row if there is no such ``i``.

    Parameters
    ----------
    curves : np.ndarray, shape (R, ...)
        Curves along the first axis.

    Returns
    -------
    tuple of np.ndarray
        Fancy index of the first negative local minima, one for each curve.
        ``curves[first_negative_local_minimum(curves)]`` has the shape ``curves.shape[1:]``.
    """
    minima = (curves[:-1] < 0) & (curves[:-1] < curves[1:])
    rows = np.argmax(np.concatenate((minima, np.ones_like(minima[:1]))), axis=0)
    return (rows, *np.indices(rows.shape, sparse=True))


def L[T: (np.float32, np.float64)](V_x: npt.NDArray[T], V_y: npt.NDArray[T]) -> npt.NDArray[T]:
    """
    L statistic ``L(T_M) = log10(alpha g(T_M))`` for ``T_M = 2, ..., max_delay``.

    Parameters
    ----------
    V_x : np.ndarray, shape (n,)
        ``V_x(t)``.
    V_y : np.ndarray, shape (max_delay, n)
        ``V_y(t, T)`` at ``[T - 1, t]``.

    Returns
    -------
    np.ndarray, shape (max_delay - 1,)
        ``L(T_M)`` at ``[T_M - 2]``.
    """
    E_sq = np.cumsum(V_y, axis=0) / np.arange(1, len(V_y) + 1, dtype=V_y.dtype)[:, None]
    return np.log10(alpha(V_x) * np.sqrt(np.mean(E_sq[1:] / V_x, axis=-1)))


def evaluate[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    coordinates: npt.NDArray[np.intp],
    max_delay: int,
    theiler_window: int,
) -> Step[T]:
    """Step of the embedding by ``coordinates``, with no candidate selected."""
    n = len(data) - 2 * max_delay
    t = np.arange(n)
    horizons = np.arange(1, max_delay + 1)[:, None]

    x = apply(coordinates, data)
    every = np.indices((max_delay + 1, data.shape[1])).reshape(2, -1)
    epsilon = continuity_statistic(x[t], apply(every, data)[t].T[..., None], t, theiler_window=theiler_window).reshape(max_delay + 1, -1, n)

    candidates = np.stack(local_maxima(epsilon.mean(axis=-1)))
    candidates = candidates[:, ~(candidates[:, :, None] == coordinates[:, None, :]).all(axis=0).any(axis=-1)]

    embeddings = [x] + [apply(np.column_stack((coordinates, c)), data) for c in candidates.T]
    V = [variances(x[t], x[t + horizons], t, theiler_window=theiler_window) for x in embeddings]
    Ls = np.stack([L(V_x, V_y) for V_x, V_y in V], axis=-1)
    delta_L = np.subtract(Ls[:, 1:], Ls[:, :1])

    return Step(coordinates, epsilon, *V[0], candidates, delta_L[first_negative_local_minimum(delta_L)], -1)


def select[T: (np.float32, np.float64)](step: Step[T]) -> Step[T]:
    """``step`` with its candidate of the smallest ``Delta L_c`` selected if it is negative, or ``step`` itself otherwise."""
    if step.delta_L.min(initial=np.inf) >= 0:
        return step
    return step._replace(selected=int(np.argmin(step.delta_L)))


def pecuzal[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    max_delay: int,
    *,
    theiler_window: int = 0,
) -> Iterator[Step[T]]:
    """
    PECUZAL embedding of ``data``, as a sequence of steps.

    Yields the ``M`` steps of the single time series first, in the order of the columns of ``data``,
    and then one step for each appended coordinate.
    The embedding of the last step is the result, unless no candidate is selected in the first ``M`` steps.

    Time series are used as given; normalize them beforehand if their scales are not comparable.

    The arrays of a yielded step are never modified afterwards.

    Parameters
    ----------
    data : np.ndarray, shape (N, M)
        Time series ``s_1, ..., s_M`` as columns.
    max_delay : int
        Maximum delay ``D``. Delays ``tau = 0, ..., D`` and horizons ``T = 1, ..., D`` are considered.
    theiler_window : int, optional
        For each index ``t``, ``| t' - t | <= theiler_window`` are excluded from the neighbor search (default is 0).

    Yields
    ------
    Step
        Evaluation of an embedding.

    Raises
    ------
    ValueError
        If ``data`` is not a 2D array.
    ValueError
        If ``max_delay < 2``.
    ValueError
        If ``theiler_window`` is negative.
    ValueError
        If ``data`` has an empty dimension.
    ValueError
        If ``N <= 2 * max_delay``.
    ValueError
        If ``data`` contains non-finite numbers.
    ValueError
        If fewer than ``k_max`` neighbors exist outside the Theiler window at some fiducial point.
    ValueError
        If ``V_x(t) = 0`` at some fiducial point of some embedding.
    """
    if data.ndim != 2:
        raise ValueError(f"data must be a 2D array, got data.ndim={data.ndim}")
    if max_delay < 2:
        raise ValueError(f"max_delay must be at least 2, got max_delay={max_delay}")
    if theiler_window < 0:
        raise ValueError(f"theiler_window must be non-negative, got theiler_window={theiler_window}")
    if 0 in data.shape:
        raise ValueError(f"data must have nonempty sample and series dimensions, got data.shape={data.shape}")
    if len(data) <= 2 * max_delay:
        raise ValueError(f"data must be longer than 2 * max_delay, got len(data)={len(data)} and max_delay={max_delay}")
    if not np.isfinite(data).all():
        raise ValueError("data must contain finite numbers.")

    singles = [evaluate(data, np.array([[0], [j]]), max_delay, theiler_window) for j in range(data.shape[1])]
    best = int(np.argmin([single.delta_L.min(initial=np.inf) for single in singles]))
    step = singles[best] = select(singles[best])
    yield from singles

    while step.selected >= 0:
        step = select(evaluate(data, np.column_stack((step.coordinates, step.candidates[:, step.selected])), max_delay, theiler_window))
        yield step


__all__ = ["pecuzal"]
