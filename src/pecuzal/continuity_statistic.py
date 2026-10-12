"""
# Continuity Statistic
Continuity statistic quantifies "How continuous is the mapping ``f`` from ``X`` to ``Y``?".

## 1. Definition of continuity

A mapping ``f : X -> Y`` is continuous at ``a`` if

    for any ``epsilon > 0``, there exists ``delta > 0``
    such that ``|| x - a || < delta => || f(x) - f(a) || <= epsilon`` for any ``x in X``.

A mapping ``f`` is continuous on ``X`` if it is continuous at every point ``a in X``.

A mapping ``f`` is uniformly continuous on ``X`` if

    for any ``epsilon > 0``, there exists ``delta > 0``
    such that ``|| x - x' || < delta => || f(x) - f(x') || <= epsilon`` for any ``x, x' in X``.

## 2. (Local) modulus of continuity

For ``delta > 0``, the local modulus of continuity at ``a`` is defined as

    ``omega_f(a, delta) = sup { || f(x) - f(a) || : || x - a || < delta }``

Also, the modulus of continuity of ``f`` is defined as

    ``omega_f(delta) = sup { || f(x) - f(x') || : || x - x' || < delta }``

- ``f`` is continuous           at ``a`` if and only if ``omega_f(a, delta) -> 0`` as ``delta -> 0``.
- ``f`` is continuous           on ``X`` if and only if ``omega_f(a, delta) -> 0`` as ``delta -> 0`` for every ``a in X``.
- ``f`` is uniformly continuous on ``X`` if and only if ``omega_f(delta) -> 0`` as ``delta -> 0``.

So the (local) modulus of continuity is one natural way to quantify the continuity of a mapping.

However, in practice, we often work with finite samples, which raises two issues:

  1. ``delta`` cannot be arbitrarily small.
  2. The sample maximum is only a lower bound of the ``sup``,
     whereas we need an upper bound.

For a given ``delta``, a finite sample cannot give an upper bound of the ``sup``.

Instead, we relax ``omega_f(a, delta)`` to the local ``p0``-quantile ``Q_p0`` at ``a``,
which allows exceptions with probability at most ``1 - p0``:

    ``Q_p0(a, delta) = inf { t : P[ || f(x) - f(a) || <= t | || x - a || < delta ] >= p0 }``

In exchange for this relaxation, a finite sample can give an upper confidence limit of ``Q_p0(a, delta)``,
an upper bound that holds with confidence ``1 - alpha``.

## 3. Upper confidence limit of ``p0``-quantile

Consider the general case where ``Z`` is a random variable with an unknown distribution, and

    ``Q_p0 = inf { t : P[ Z <= t ] >= p0 }``

is its ``p0``-quantile.

By definition, a sample of ``Z`` falls strictly below ``Q_p0`` with probability at most ``p0``:

    ``P[ Z < Q_p0 ] <= p0`` (``P[ Z < Q_p0 ] = p0`` if ``Z`` has a continuous CDF.)

Let ``z_1, ..., z_n`` be i.i.d. samples of ``Z``,
and ``z_(1) <= ... <= z_(n)`` be the order statistics.

Then the number of samples strictly below ``Q_p0`` follows a binomial distribution
with ``n`` trials and success probability at most ``p0``:

    ``P[ z_(c) < Q_p0 ] <= P[ B >= c ], B ~ Binomial(n, p0)`` (``P[ z_(c) < Q_p0 ] = P[ B >= c ]`` if ``Z`` has a continuous CDF.)

``P[ B >= c ]`` does not depend on the unknown distribution of ``Z``.

For any ``c`` such that

    ``P[ B >= c ] <= alpha``

we have

    ``P[ Q_p0 <= z_(c) ] >= 1 - alpha``

that is, ``z_(c)`` is an upper confidence limit of ``Q_p0`` with confidence ``1 - alpha``.

The smallest such ``c``, which gives the tightest upper confidence limit of ``Q_p0``,
is the critical value ``c_alpha`` of a one-sided (upper-tail) binomial test
with ``n`` trials, success probability ``p0``, and significance level ``alpha``:

    ``c_alpha = min { c : P[ B >= c ] <= alpha, B ~ Binomial(n, p0) }``

Such ``c <= n`` exists if and only if ``P[ B >= n ] = p0^n <= alpha``, that is,

    ``n >= log(alpha) / log(p0)``

Otherwise, the sample is too small to give a finite upper confidence limit.
In particular, no finite ``n`` is enough for ``p0 = 1`` where ``Q_1 = sup Z``.

## 4. Continuity statistic

Let ``x_1, ..., x_T`` be a time series in ``X``, and ``y_t = f(x_t)``.

We estimate ``Q_p0(a, delta)`` at ``a = x_i``.

Let ``d_(1) <= d_(2) <= ...`` be the order statistics of ``{ || x_j - x_i || : | j - i | > w }``,
where ``w`` is the Theiler window, which excludes ``x_i`` and temporally correlated neighbors.

Given ``k``, let

    ``delta(i, k) = d_(k+1)``
    ``J(i, k) = { j : || x_j - x_i || < delta(i, k), | j - i | > w }``

be the distance from ``x_i`` to its ``(k+1)``-th nearest neighbor and the indices of its ``k`` nearest neighbors.

We assume that, for a sufficiently large ``w``, given ``delta(i, k)``, ``x_j, j in J(i, k)`` are
i.i.d. samples of ``X`` conditioned on ``|| x - x_i || < delta(i, k)``.

Then

    ``z_j = || y_j - y_i ||, j in J(i, k)``

are ``k`` i.i.d. samples of ``Z = || f(x) - f(x_i) ||``,
where ``x`` follows the distribution of ``X`` conditioned on ``|| x - x_i || < delta(i, k)``.

The continuity statistic is defined as the upper confidence limit of ``Q_p0(a, delta)`` with confidence ``1 - alpha``:

    ``epsilon(i, k) = z_(c_alpha)``

which satisfies ``Q_p0(a, delta) <= epsilon(i, k)`` with confidence ``1 - alpha``.
"""

import math

import numpy as np
import numpy.typing as npt
from kdtree import KDTree


def critical_value(n: int, p0: float = 0.5, alpha: float = 0.05) -> int:
    """
    Critical value of a one-sided (upper-tail) binomial test.

    For ``B ~ Binomial(n, p)``, tests ``H0: p = p0`` against ``H1: p > p0``
    at significance level ``alpha``. Returns the critical value::

        c_alpha = min { c : P[ B >= c ] <= alpha, B ~ Binomial(n, p0) }

    that is, the smallest integer ``c`` such that observing ``c`` or more
    successes in ``n`` trials has probability at most ``alpha`` under H0.
    H0 is rejected when ``B >= c_alpha``.

    Parameters
    ----------
    n : int
        Number of trials.
    p0 : float, optional
        Probability of success under the null hypothesis (default is 0.5).
    alpha : float, optional
        Significance level (default is 0.05).

    Returns
    -------
    int
        The critical value ``c_alpha``, an integer in ``1..n``.

    Raises
    ------
    ValueError
        If ``n <= 0``.
    ValueError
        If ``p0`` is not in ``(0, 1)``.
    ValueError
        If ``alpha`` is not in ``(0, 1)``.
    ValueError
        If ``p0^n > alpha`` (in which case no critical value exists).
    """
    if n <= 0:
        raise ValueError("Number of trials (n) must be a positive integer.")
    if not (0 < p0 < 1):
        raise ValueError("Null success probability (p0) must be between 0 and 1.")
    if not (0 < alpha < 1):
        raise ValueError("Significance level (alpha) must be between 0 and 1.")
    if p0**n > alpha:
        raise ValueError("No critical value exists: p0**n > alpha.")

    q0 = 1.0 - p0
    tail = 0.0  # P(B >= c) under H0
    c = n + 1
    while c > 0:
        pmf = math.comb(n, c - 1) * p0 ** (c - 1) * q0 ** (n - c + 1)  # P(B = c-1)
        if tail + pmf > alpha:  # P(B >= c-1) > alpha
            break
        tail += pmf
        c -= 1

    return c


# 1~4 is too small, 5~7 [n-critical_value(n) = 0] is too sensitive to noise
# 8~10 [n-critical_value(n) = 1], 11~12 [= 2], 13~14 [= 3]
# if k_1 <= k_2 and [k_1 - critical_value(k_1)] == [k_2 - critical_value(k_2)], then epsilon(k_1) <= epsilon(k_2),
# so the smallest k of each [k - critical_value(k)] is enough to cover all cases.
ks = [(k, c) for k in range(8, 14 + 1) if (c := critical_value(k)) == critical_value(k - 1)]
k_max = ks[-1][0]


def continuity_statistic[T: (np.float32, np.float64)](
    X: npt.NDArray[T],
    Y: npt.NDArray[T],
    indices: npt.NDArray[np.signedinteger],
    *,
    theiler_window: int = 0,
) -> npt.NDArray[T]:
    """
    Continuity statistic of a mapping ``f : X -> Y`` at ``x_i``, ``i in indices``.

    For batched ``Y``, each batch element is a mapping from the same ``X``,
    so all of them share the same neighborhoods.

    Parameters
    ----------
    X : np.ndarray, shape (T,) or (T, D_x)
        Time series in the domain.
    Y : np.ndarray, shape (T,) or (T, D_y) or (B, T, D_y)
        Time series in the codomain.
        A batch of scalar series must be given as ``(B, T, 1)``.
    indices : np.ndarray, shape (M,)
        Time indices ``i`` at which to compute the continuity statistic.
    theiler_window : int, optional
        For each index ``i``, ``| j - i | <= theiler_window`` are excluded (default is 0).

    Returns
    -------
    np.ndarray, shape (M,) or (B, M)
        ``min_k epsilon(i, k)`` for each ``i``.
        Taking the minimum over ``k`` is a heuristic to reduce the sensitivity to noise,
        and the confidence level ``1 - alpha`` holds for each ``k``, but not for the minimum.

    Raises
    ------
    ValueError
        If ``X`` is not a 1D or 2D array.
    ValueError
        If ``Y`` is not a 1D, 2D, or 3D array.
    ValueError
        If ``theiler_window`` is negative.
    ValueError
        If ``indices`` is not a 1D array.
    ValueError
        If ``X`` and ``Y`` do not have the same length.
    ValueError
        If ``X`` or ``Y`` has an empty dimension.
    ValueError
        If ``indices`` are out of the range ``[0, T)``.
    ValueError
        If ``X`` or ``Y`` contains non-finite numbers.
    ValueError
        If fewer than ``k_max`` neighbors exist outside the Theiler window at some index.
    """
    if X.ndim not in (1, 2):
        raise ValueError(f"X must be a 1D or 2D array, got X.ndim={X.ndim}")
    if Y.ndim not in (1, 2, 3):
        raise ValueError(f"Y must be a 1D, 2D, or 3D array, got Y.ndim={Y.ndim}")
    if theiler_window < 0:
        raise ValueError("Theiler window must be non-negative.")
    if indices.ndim != 1:
        raise ValueError("indices must be a 1D array.")

    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]

    if X.shape[0] != Y.shape[-2]:
        raise ValueError(f"X and Y must have the same length, got len(X)={X.shape[0]} and len(Y)={Y.shape[-2]}")
    if 0 in X.shape or 0 in Y.shape:
        raise ValueError("X and Y must have nonempty sample, component, and batch dimensions.")
    if ((indices < 0) | (indices >= X.shape[0])).any():
        raise ValueError(f"indices must be in the range [0, {X.shape[0]}), got min={indices.min()}, max={indices.max()}")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("X and Y must contain finite numbers.")

    kdtree = KDTree(X)

    k_query = min(k_max + theiler_window * 2 + 1, len(X))
    _, neighbors = kdtree.query(X[indices], k=k_query)

    mask = np.abs(neighbors - indices[:, None]) > theiler_window
    if (mask.sum(axis=1) < k_max).any():
        raise ValueError(
            f"Not enough neighbors outside the Theiler window at some indices. Expected at least {k_max}, but got {mask.sum(axis=1).min()}."
        )

    mask = mask & (np.cumsum(mask, axis=1) <= k_max)  # take first k_max neighbors for each row
    neighbors = neighbors[mask].reshape(-1, k_max)  # (M, k_max)

    # pairwise squared distances
    # (..., M, k_max, D_y) - (..., M, 1, D_y) -> (..., M, k_max)
    Z_sq = np.sum((Y[..., neighbors, :] - Y[..., indices, None, :]) ** 2, axis=-1)

    # Z_sq[..., i, :] is the squared distances in Y from y_i to its neighbors, ordered by distance in X from x_i.
    # For each k, we restrict to the k nearest neighbors in X and take the c-th nearest neighbor in Y, where c is the critical value for k.
    epsilon_sq = np.min([np.sort(Z_sq[..., :k], axis=-1)[..., c - 1] for k, c in ks], axis=0)

    return np.sqrt(epsilon_sq)


__all__ = ["continuity_statistic"]
