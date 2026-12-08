import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import numpy.typing as npt
from kdtree import KDTree
from numpy.lib.stride_tricks import sliding_window_view

from .continuity_statistic import k_max as continuity_k_max
from .continuity_statistic import ks as continuity_ks
from .distortion_statistic import buffer, k_max, ks
from .l_statistic import K


class Step[T: (np.float32, np.float64)](NamedTuple):
    """
    One evaluation of an embedding ``x(t) = data[t + delays, series]``, where ``delays, series = coordinates``.

    ``n = N - 2 * max_delay`` is the number of fiducial points ``t = 0, ..., n - 1``, shared by all steps.

    Attributes
    ----------
    coordinates : np.ndarray, shape (2, d)
        Delays (row 0) and time series (row 1) of the coordinates of ``x``. ``coordinates[0, 0] == 0``.
    epsilon : np.ndarray, shape (max_delay + 1, M, n)
        Continuity statistic ``epsilon[tau, j, t]`` of the mapping ``x(t) -> data[t + tau, j]``.
    candidates : np.ndarray, shape (2, P)
        Delays (row 0) and time series (row 1) of the candidates, sorted by delay and then by time series.
    cost : np.ndarray, shape (max_delay, 1 + P)
        Cost ``cost[T_M - 1, 0]`` of ``x`` and ``cost[T_M - 1, 1 + c]`` of ``x`` with the candidate ``c`` appended,
        given by the objective for the maximum horizons ``T_M = 1, ..., max_delay``.
    local_cost : np.ndarray, shape (max_delay, n)
        Local cost ``local_cost[T_M - 1, t]`` of ``x`` at each fiducial point ``t``, given by the objective.
    delta : np.ndarray, shape (P,)
        Change of the cost by appending each candidate, at the first negative local minimum over ``T_M = 2, ..., max_delay``.
    selected : int
        Column of ``candidates`` appended to ``x`` in the next step, or ``-1`` if no candidate of this step is selected.
    """

    coordinates: npt.NDArray[np.intp]
    epsilon: npt.NDArray[T]
    candidates: npt.NDArray[np.intp]
    cost: npt.NDArray[T]
    local_cost: npt.NDArray[T]
    delta: npt.NDArray[T]
    selected: int


def save_step(path: str | os.PathLike[str], step: Step) -> None:
    """
    Save a step as an uncompressed ``.npz`` file, one array per attribute.

    The file is written under a temporary name in the same directory and then renamed to ``path``,
    so that a reader never sees a partially written file.
    """
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        np.savez(file, **step._asdict())
    os.replace(temporary, path)


def load_step(path: str | os.PathLike[str]) -> Step:
    """Load a step saved by ``save_step``."""
    with np.load(path) as file:
        return Step(
            coordinates=file["coordinates"],
            epsilon=file["epsilon"],
            candidates=file["candidates"],
            cost=file["cost"],
            local_cost=file["local_cost"],
            delta=file["delta"],
            selected=int(file["selected"]),
        )


class Objective(Protocol):
    """
    Cost of ``f_T : x(t) -> x(t + T)``, ``t < n``, ``T = 1, ..., T_M``, for ``T_M = 1, ..., horizons``, and its local cost.

    ``x[t]`` is the embedding vector at consecutive times ``t < n + horizons``.
    Returns arrays of shape ``(horizons,)`` and ``(horizons, n)``.
    """

    def __call__[T: (np.float32, np.float64)](self, x: npt.NDArray[T], horizons: int, /, *, theiler_window: int) -> tuple[npt.NDArray[T], npt.NDArray[T]]: ...


def L[T: (np.float32, np.float64)](
    x: npt.NDArray[T],
    horizons: int,
    /,
    *,
    theiler_window: int = 0,
) -> tuple[npt.NDArray[T], npt.NDArray[T]]:
    """
    L statistic as an ``Objective``::

        c(i, T_M) = alpha^2 (1 / T_M) sum_{T = 1}^{T_M} V_y(i, k; f_T) / V_x(i, k)
        L(T_M) = (1 / 2) log10( (1 / n) sum_i c(i, T_M) )
    """
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"x must be a 2D array with a nonempty component dimension, got x.shape={x.shape}")
    if not 1 <= horizons < len(x):
        raise ValueError(f"horizons must be in the range [1, {len(x)}), got horizons={horizons}")
    if theiler_window < 0:
        raise ValueError("Theiler window must be non-negative.")
    if not np.isfinite(x).all():
        raise ValueError("x must contain finite numbers.")

    n = len(x) - horizons
    i = np.arange(n)

    # J[i]: i itself and its first K neighbors outside the Theiler window.
    # Most rows have them among the first 2 K neighbors, and the rest are queried again with the Theiler window.
    J = np.empty((n, K + 1), dtype=np.intp)
    J[:, 0] = i
    kdtree = KDTree(x[:n])
    rows = i
    for k in (2 * K, K + 2 * theiler_window + 1):
        _, neighbors = kdtree.query(x[rows], k=min(k, n), parallel=True)
        valid = np.abs(neighbors - rows[:, None]) > theiler_window
        count = np.cumsum(valid, axis=-1, dtype=np.int32)
        found = count[:, -1] >= K
        J[rows[found], 1:] = neighbors[found][valid[found] & (count[found] <= K)].reshape(-1, K)
        rows = rows[~found]
        if rows.size == 0:
            break
    else:
        raise ValueError(f"Not enough neighbors outside the Theiler window at some indices. Expected at least {K}, but got {count[:, -1].min()}.")

    # V[0] is V_x(i, k), and V[T] is V_y(i, k; f_T).
    # (n, k + 1, H + 1, d), so that the mean over the neighbors adds contiguous blocks; subtract the center first to reduce cancellation.
    T = np.arange(horizons + 1)
    V = np.empty((n, horizons + 1), dtype=x.dtype)

    def fill(start: int) -> None:
        r = slice(start, start + chunk)
        Z = x[J[r, :, None] + T] - x[i[r, None] + T][:, None]
        Z = Z - np.mean(Z, axis=1, keepdims=True)
        V[r] = np.mean(np.sum(Z**2, axis=-1), axis=1)

    with ThreadPoolExecutor() as executor:
        list(executor.map(fill, range(0, n, chunk)))
    V_x, V_y = V.T[0], V.T[1:]
    if (V_x == 0).any():
        raise ValueError("A selected neighborhood has zero variance in X; g^2 is undefined.")

    E_sq = np.cumsum(V_y, axis=0) / np.arange(1, horizons + 1, dtype=V_y.dtype)[:, None]
    alpha = float(1.0 / np.sqrt(np.mean(1.0 / V_x)))
    c = (E_sq / V_x).astype(V_x.dtype, copy=False)
    L = np.log10(alpha * np.sqrt(np.mean(c, axis=-1)))
    c *= alpha**2
    return L, c


# Number of points processed at once in ``L`` and ``distortion``, small enough for the intermediates to stay in cache.
# NumPy releases the GIL in its loops, and the free-threaded build has none, so the chunks run on all cores.
# The scans in ``distortion`` and ``continuity`` write into buffers allocated once per chunk, since a new array for each operation
# costs more than the operation itself when the threads contend for the allocator.
chunk = 64


def distortion[T: (np.float32, np.float64)](
    x: npt.NDArray[T],
    horizons: int,
    /,
    *,
    regularization: float,
    theiler_window: int = 0,
) -> tuple[npt.NDArray[T], npt.NDArray[T]]:
    """
    Distortion statistic as an ``Objective``::

        log10 c(i, T_M) = (1 / T_M) sum_{T = 1}^{T_M} log10( Lip_{f_T}(i) Lip_{f_T^(-1)}(i) )
        distortion(T_M) = log10( (1 / n) sum_i c(i, T_M) ) + regularization * d

    The neighbors are taken among ``x(H), ..., x(n - 1)``, the points present in every ``x(t + T)``, ``-H <= T <= H``.
    A ratio ``a / 0`` with ``a > 0`` is infinity, where ``f_T`` or ``f_T^(-1)`` is not injective, and ``0 / 0`` is zero.
    """
    if x.ndim != 2 or x.shape[1] == 0:
        raise ValueError(f"x must be a 2D array with a nonempty component dimension, got x.shape={x.shape}")
    if not 1 <= horizons < len(x) / 2:
        raise ValueError(f"horizons must be in the range [1, {len(x)} / 2), got horizons={horizons}")
    if theiler_window < 0:
        raise ValueError("Theiler window must be non-negative.")
    if not np.isfinite(regularization):
        raise ValueError(f"regularization must be finite, got regularization={regularization}")
    if not np.isfinite(x).all():
        raise ValueError("x must contain finite numbers.")

    (N, d), H = x.shape, horizons
    n = N - H

    # J[r], D_sq[r]: the first k_max neighbors of x(r) outside the Theiler window, and their squared distances.
    # Most rows have them among the first 2 k_max neighbors, and the rest are queried again with the Theiler window.
    J = np.empty((N, k_max), dtype=np.intp)
    D_sq = np.empty((N, k_max), dtype=x.dtype)
    kdtree = KDTree(x[H:n])
    rows = np.arange(N)
    for k in (2 * k_max + buffer, k_max + 2 * theiler_window + 1 + buffer):
        distances, neighbors = kdtree.query(x[rows], k=min(k, n - H), parallel=True)
        neighbors += H
        valid = np.abs(neighbors - rows[:, None]) > theiler_window
        count = np.cumsum(valid, axis=-1, dtype=np.int32)
        found = count[:, -1] >= k_max
        valid = valid[found] & (count[found] <= k_max)
        J[rows[found]] = neighbors[found][valid].reshape(-1, k_max)
        D_sq[rows[found]] = distances[found][valid].reshape(-1, k_max).astype(x.dtype) ** 2
        rows = rows[~found]
        if rows.size == 0:
            break
    else:
        raise ValueError(f"Not enough neighbors outside the Theiler window at some indices. Expected at least {k_max}.")

    # windows[j][r, H + s] is x(r + s) of the column j for -H <= s <= H, zero outside x.
    padded = np.concatenate((np.zeros((H, d), x.dtype), x, np.zeros((H, d), x.dtype)))
    windows = [sliding_window_view(np.ascontiguousarray(padded[:, j]), 2 * H + 1) for j in range(d)]

    # z_(c) of k values is their (k - c + 1)-th largest, so the largest few values are kept in descending order
    # while scanning the neighbors in order of distance, which is much faster than sorting for small k - c + 1.
    ranks = {k: k - c + 1 for k, c in ks}
    depth = max(ranks.values())

    # Lip_sq[r, H + s] = min_k Lip^2 of x(r) -> x(r + s) with the neighbors of x(r).
    # Lip_{f_T}(i)^2 is Lip_sq[i, H + T], and Lip_{f_T^(-1)}(i)^2 is Lip_sq[i + T, H - T].
    Lip_sq = np.empty((N, 2 * H + 1), dtype=x.dtype)

    def fill(start: int) -> None:
        r = slice(start, start + chunk)
        Z_sq = np.zeros((len(J[r]), k_max, 2 * H + 1), dtype=x.dtype)
        for window in windows:
            difference = window[J[r]] - window[r, None]
            difference *= difference
            Z_sq += difference
        with np.errstate(divide="ignore", invalid="ignore"):
            Z_sq /= D_sq[r, :, None]
        if (D_sq[r] == 0).any():
            Z_sq[np.isnan(Z_sq)] = 0

        largest = np.empty((depth, len(J[r]), 2 * H + 1), dtype=x.dtype)  # largest[q] is the (q + 1)-th largest so far
        smaller = np.empty((2, len(J[r]), 2 * H + 1), dtype=x.dtype)  # holds value, alternately
        result = Lip_sq[r]
        result.fill(np.inf)
        for m in range(k_max):
            value = Z_sq[:, m]
            for q in range(min(m, depth)):
                np.minimum(largest[q], value, out=smaller[q % 2])
                np.maximum(largest[q], value, out=largest[q])
                value = smaller[q % 2]
            if m < depth:
                largest[m] = value
            if (rank := ranks.get(m + 1)) is not None:
                np.minimum(result, largest[rank - 1], out=result)

    with ThreadPoolExecutor() as executor:
        list(executor.map(fill, range(0, N, chunk)))

    h = np.arange(1, H + 1)
    forward, inverse = Lip_sq[:n, H + h].T, Lip_sq[np.arange(n)[:, None] + h, H - h].T  # (H, n)
    if (forward == 0).any() or (inverse == 0).any():
        raise ValueError("Lip_{f_T}(i) = 0 or Lip_{f_T^(-1)}(i) = 0 at some index and horizon; its log10 is undefined.")

    log_dist = (np.log10(forward) + np.log10(inverse)) / 2
    log_c = np.cumsum(log_dist, axis=0) / np.arange(1, H + 1, dtype=log_dist.dtype)[:, None]
    c = 10.0**log_c
    return np.log10(np.mean(c, axis=-1)) + regularization * d, c


def continuity[T: (np.float32, np.float64)](
    x: npt.NDArray[T],
    data: npt.NDArray[T],
    max_delay: int,
    /,
    *,
    theiler_window: int = 0,
) -> npt.NDArray[T]:
    """
    Continuity statistic ``epsilon[tau, j, t]`` of the mapping ``x(t) -> data[t + tau, j]``, ``t < n = len(x)``, ``tau = 0, ..., max_delay``.

    Equal to ``continuity_statistic(x, data[t + tau, j], t)`` for every ``tau`` and ``j``, computed at once for all of them.
    """
    n, D = len(x), max_delay

    # J[t]: the first k_max neighbors of x(t) outside the Theiler window.
    # Most rows have them among the first 2 k_max neighbors, and the rest are queried again with the Theiler window.
    J = np.empty((n, continuity_k_max), dtype=np.intp)
    kdtree = KDTree(x)
    rows = np.arange(n)
    for k in (2 * continuity_k_max, continuity_k_max + 2 * theiler_window + 1):
        _, neighbors = kdtree.query(x[rows], k=min(k, n), parallel=True)
        valid = np.abs(neighbors - rows[:, None]) > theiler_window
        count = np.cumsum(valid, axis=-1, dtype=np.int32)
        found = count[:, -1] >= continuity_k_max
        J[rows[found]] = neighbors[found][valid[found] & (count[found] <= continuity_k_max)].reshape(-1, continuity_k_max)
        rows = rows[~found]
        if rows.size == 0:
            break
    else:
        raise ValueError(f"Not enough neighbors outside the Theiler window at some indices. Expected at least {continuity_k_max}, but got {count[:, -1].min()}.")

    # windows[j][t, tau] is data[t + tau, j].
    windows = [sliding_window_view(np.ascontiguousarray(data[: n + D, j]), D + 1) for j in range(data.shape[1])]

    # z_(c) of k values is their (k - c + 1)-th largest, so the largest few values are kept in descending order
    # while scanning the neighbors in order of distance, which is much faster than sorting for small k - c + 1.
    ranks = {k: k - c + 1 for k, c in continuity_ks}
    depth = max(ranks.values())

    # Points processed at once; 64 is as fast as 256 and uses a quarter of the buffer memory per thread.
    points = 64
    epsilon_sq = np.empty((D + 1, len(windows), n), dtype=data.dtype)

    def fill(start: int) -> None:
        r = slice(start, start + points)
        Z_sq = np.empty((len(J[r]), continuity_k_max, D + 1), dtype=data.dtype)
        largest = np.empty((depth, len(J[r]), D + 1), dtype=data.dtype)  # largest[q] is the (q + 1)-th largest so far
        smaller = np.empty((2, len(J[r]), D + 1), dtype=data.dtype)  # holds value, alternately
        result = np.empty((len(J[r]), D + 1), dtype=data.dtype)
        for j, window in enumerate(windows):
            # Z_sq[t, q, tau] is the squared distance from data[t + tau, j] to data[J[t, q] + tau, j].
            np.take(window, J[r], axis=0, out=Z_sq)
            Z_sq -= window[r, None]
            Z_sq *= Z_sq

            result.fill(np.inf)
            for m in range(continuity_k_max):
                value = Z_sq[:, m]
                for q in range(min(m, depth)):
                    np.minimum(largest[q], value, out=smaller[q % 2])
                    np.maximum(largest[q], value, out=largest[q])
                    value = smaller[q % 2]
                if m < depth:
                    largest[m] = value
                if (rank := ranks.get(m + 1)) is not None:
                    np.minimum(result, largest[rank - 1], out=result)
            epsilon_sq[:, j, r] = result.T

    with ThreadPoolExecutor() as executor:
        list(executor.map(fill, range(0, n, points)))

    return np.sqrt(epsilon_sq, out=epsilon_sq)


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


def evaluate[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    coordinates: npt.NDArray[np.intp],
    max_delay: int,
    theiler_window: int,
    objective: Objective,
    current: tuple[npt.NDArray[T], npt.NDArray[T]],
) -> tuple[Step[T], tuple[npt.NDArray[T], npt.NDArray[T]] | None]:
    """
    Step of the embedding by ``coordinates``, whose objective is ``current``, with no candidate selected,
    and the objective of the embedding with the candidate of the smallest ``delta`` appended (``None`` without candidates).

    The objective of each candidate is a ``(max_delay, n)`` array, so only the best one so far is kept, not all of them.
    """
    n = len(data) - 2 * max_delay

    x = apply(coordinates, data)[: n + max_delay]
    epsilon = continuity(x[:n], data, max_delay, theiler_window=theiler_window)

    candidates = np.stack(local_maxima(epsilon.mean(axis=-1)))
    candidates = candidates[:, ~(candidates[:, :, None] == coordinates[:, None, :]).all(axis=0).any(axis=-1)]

    current_cost, local_cost = current
    if np.isinf(current_cost).any():
        raise ValueError(f"The cost of the coordinates {coordinates.tolist()} is infinite; delta is undefined.")

    costs, deltas, best = [current_cost], [], None
    for c in candidates.T:
        appended = objective(apply(np.column_stack((coordinates, c)), data)[: n + max_delay], max_delay, theiler_window=theiler_window)
        costs.append(appended[0])

        # T_M = 1 is excluded because a single time step is too short to distinguish deterministic from stochastic time series.
        change = np.subtract(appended[0][1:], current_cost[1:])[:, None]
        deltas.append(change[first_negative_local_minimum(change)])

        # the first of the smallest deltas, as np.argmin picks
        if best is None or np.argmin((best[0], deltas[-1][0])):
            best = deltas[-1][0], appended
    cost = np.column_stack(costs)
    delta = np.concatenate(deltas) if deltas else np.empty(0, dtype=cost.dtype)

    return Step(coordinates, epsilon, candidates, cost, local_cost, delta, -1), best and best[1]


def select[T: (np.float32, np.float64)](step: Step[T]) -> Step[T]:
    """``step`` with its candidate of the smallest ``delta`` selected if it is negative, or ``step`` itself otherwise."""
    if step.delta.min(initial=np.inf) >= 0:
        return step
    return step._replace(selected=int(np.argmin(step.delta)))


def pecuzal[T: (np.float32, np.float64)](
    data: npt.NDArray[T],
    max_delay: int,
    *,
    objective: Objective = L,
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
    objective : Objective, optional
        Cost of an embedding to be minimized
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
        As raised by ``objective`` for some embedding.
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

    evaluated = [
        evaluate(data, np.array([[0], [j]]), max_delay, theiler_window, objective, objective(data[: len(data) - max_delay, [j]], max_delay, theiler_window=theiler_window))
        for j in range(data.shape[1])
    ]
    singles = [single for single, _ in evaluated]
    best = int(np.argmin([single.delta.min(initial=np.inf) for single in singles]))
    step = singles[best] = select(singles[best])
    appended = evaluated[best][1]
    evaluated.clear()
    yield from singles

    # the objective of the selected candidate is that of the embedding of the next step
    while step.selected >= 0:
        coordinates = np.column_stack((step.coordinates, step.candidates[:, step.selected]))
        step, appended = evaluate(data, coordinates, max_delay, theiler_window, objective, appended)
        step = select(step)
        yield step


__all__ = ["L", "Objective", "Step", "continuity", "distortion", "load_step", "pecuzal", "save_step"]
