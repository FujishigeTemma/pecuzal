"""
# Distortion Statistic
Distortion statistic quantifies "How much does the mapping ``f`` from ``X`` to ``Y`` distort distances?".

## 1. Definition of bi-Lipschitz continuity

Throughout, ``|| . ||`` denotes the Euclidean norm.

A mapping ``f : X -> Y`` is locally bi-Lipschitz continuous at ``a`` if

    there exist ``r > 0``, ``s > 0``, and ``K >= 0``
    such that ``|| f(x) - f(x') || <= K || x - x' ||`` for any ``x, x' in X`` with ``|| x - a ||       < r, || x' - a ||       < r``,
    and       ``|| x - x' || <= K || f(x) - f(x') ||`` for any ``x, x' in X`` with ``|| f(x) - f(a) || < s, || f(x') - f(a) || < s``.

A mapping ``f`` is locally bi-Lipschitz continuous on ``X`` if it is locally bi-Lipschitz continuous at every ``a in X``.

A mapping ``f`` is bi-Lipschitz continuous on ``X`` if

    there exists ``K >= 0``
    such that ``|| f(x) - f(x') || <= K || x - x' ||`` and ``|| x - x' || <= K || f(x) - f(x') ||`` for any ``x, x' in X``.

that is, ``f`` is injective, and both ``f`` and ``f^(-1) : f(X) -> X`` are Lipschitz continuous.

## 2. (Local) Lipschitz constants

For ``r > 0`` and ``s > 0``, the local Lipschitz constants of ``f`` at ``a`` and of ``f^(-1)`` at ``f(a)`` are defined as

    ``Lip_f(a, r)        = sup { || f(x) - f(x') || / || x - x' || : x != x', || x - a ||       < r, || x' - a ||       < r }``
    ``Lip_{f^(-1)}(a, s) = sup { || x - x' || / || f(x) - f(x') || : x != x', || f(x) - f(a) || < s, || f(x') - f(a) || < s }``.

Also, the Lipschitz constants of ``f`` and ``f^(-1)`` are defined as

    ``Lip_f        = sup { || f(x) - f(x') || / || x - x' || : x != x' }``
    ``Lip_{f^(-1)} = sup { || x - x' || / || f(x) - f(x') || : x != x' }``.

- ``f`` is locally bi-Lipschitz continuous at ``a`` if and only if                        ``Lip_f(a, r)`` and ``Lip_{f^(-1)}(a, s)`` are finite for some ``r > 0`` and ``s > 0``.
- ``f`` is locally bi-Lipschitz continuous on ``X`` if and only if, for every ``a in X``, ``Lip_f(a, r)`` and ``Lip_{f^(-1)}(a, s)`` are finite for some ``r > 0`` and ``s > 0``.
- ``f`` is         bi-Lipschitz continuous on ``X`` if and only if                        ``Lip_f``       and ``Lip_{f^(-1)}``       are finite.

Intuitively, ``Lip_f(a, r)``        is how much the neighborhood of ``a``    on ``X`` is stretched when mapped to ``Y``,
and          ``Lip_{f^(-1)}(a, s)`` is how much the neighborhood of ``f(a)`` on ``Y`` is stretched when pulled back to ``X``.

The distortion of ``f`` at ``a`` and on ``X`` are defined as

    ``D_f(a, r, s) = Lip_f(a, r) Lip_{f^(-1)}(a, s)``
    ``D_f          = Lip_f Lip_{f^(-1)}``

However, in practice, we often work with finite samples, which raises three issues:

  1. ``r`` and ``s`` cannot be arbitrarily small.
  2. The sample maximum of the ratio is only a lower bound of the ``sup``,
     whereas we need an upper bound.
  3. The sample maximum of the ratio is unstable. It is dominated by the pairs with the smallest ``|| x - x' ||`` (or ``|| f(x) - f(x') ||``),
     which can amplify noise and computational errors in ``f``, making it unreliable.

For given ``r`` and ``s``, a finite sample cannot give an upper bound of the ``sup``.

Instead, we relax ``Lip_f(a, r)`` and ``Lip_{f^(-1)}(a, s)`` to the local ``p0``-quantiles ``Q_f`` and ``Q_{f^(-1)}``,
which allow exceptions with probability at most ``1 - p0`` [^1]:

    ``Q_f(a, r)        = inf { t : P[ || f(x) - f(a) || / || x - a || <= t | x != a, || x - a || < r ] >= p0 }``
    ``Q_{f^(-1)}(a, s) = inf { t : P[ || x - a || / || f(x) - f(a) || <= t | x != a, || f(x) - f(a) || < s ] >= p0 }``

where ``|| x - a || / || f(x) - f(a) ||`` is infinity for ``x != a`` and ``f(x) = f(a)``, that is, where ``f`` is not injective.

In exchange for this relaxation, a finite sample can give upper confidence limits of ``Q_f(a, r)`` and ``Q_{f^(-1)}(a, s)``,
upper bounds that hold with confidence ``1 - alpha``.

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

## 4. Estimation of ``Q_f`` and ``Q_{f^(-1)}``

Let ``x_1, ..., x_T`` be a time series in ``X``, and ``y_t = f(x_t)``.

We estimate ``Q_f(a, r)`` and ``Q_{f^(-1)}(a, s)`` at ``a = x_i``.

Let ``d_(1) <= d_(2) <= ...`` be the order statistics of ``{ || x_j - x_i || : | j - i | > w, (x_j, y_j) != (x_i, y_i) }``,
where ``w`` is the Theiler window, which excludes ``x_i`` and temporally correlated neighbors,
and ``(x_j, y_j) != (x_i, y_i)`` excludes the duplicates of ``(x_i, y_i)``, whose ratios are ``0 / 0``.

Given ``k``, let

    ``r(i, k) = d_(k+1)``
    ``J(i, k) = { j : || x_j - x_i || < r(i, k), | j - i | > w, (x_j, y_j) != (x_i, y_i) }``

be the distance from ``x_i`` to its ``(k+1)``-th nearest neighbor and the indices of its ``k`` nearest neighbors.

We assume that, for a sufficiently large ``w``, given ``r(i, k)``, ``x_j, j in J(i, k)`` are
i.i.d. samples of ``X`` conditioned on ``x != x_i, || x - x_i || < r(i, k)``.

Then

    ``z_j = || y_j - y_i || / || x_j - x_i ||, j in J(i, k)``

are ``k`` i.i.d. samples of ``Z = || f(x) - f(x_i) || / || x - x_i ||``,
where ``x`` follows the distribution of ``X`` conditioned on ``x != x_i, || x - x_i || < r(i, k)``.

The upper confidence limit of ``Q_f(x_i, r(i, k))`` with confidence ``1 - alpha`` is

    ``Lip_f(i, k) = z_(c_alpha)``

which satisfies ``Q_f(x_i, r(i, k)) <= Lip_f(i, k)`` with confidence ``1 - alpha``.

Similarly, swapping the roles of ``x`` and ``y``,
the upper confidence limit of ``Q_{f^(-1)}(x_i, s(i, k))`` with confidence ``1 - alpha`` is

    ``Lip_{f^(-1)}(i, k) = z'_(c_alpha)``

which satisfies ``Q_{f^(-1)}(x_i, s(i, k)) <= Lip_{f^(-1)}(i, k)`` with confidence ``1 - alpha``.

## 5. Distortion statistic

The distortion statistic is defined as

    ``dist(i, k) = Lip_f(i, k) Lip_{f^(-1)}(i, k)``

which satisfies

    ``Q_f(x_i, r(i, k)) Q_{f^(-1)}(x_i, s(i, k)) <= dist(i, k)``

with confidence ``1 - 2 alpha``.

[^1]: ``Q_f`` and ``Q_{f^(-1)}`` compare ``x`` with the center ``a`` only, not all pairs ``x, x'``.
      In order to calculate the upper confidence limit, each sample must be i.i.d.
      If the neighbors are i.i.d., the pairs of the center and each neighbor are i.i.d.,
      but all the pairs among the neighbors are not, as pairs sharing a neighbor are dependent.
      One could instead take ``2k`` neighbors and split them into ``k`` pairs to get ``k`` i.i.d. samples,
      but this doubles the cost and enlarges ``r(i, k)`` and ``s(i, k)``.
      Hence, strictly, they quantify calmness rather than local Lipschitz continuity.
      However, if ``f`` is uniformly calm with constant ``K`` on an open set (or a manifold),
      the mean value inequality makes ``f`` ``K``-Lipschitz continuous on it.
      Since the statistic is evaluated at every point, this is considered enough in most cases.
"""

import numpy as np
import numpy.typing as npt
from kdtree import KDTree

from .critical_value import critical_value

# 1~4 is too small, 5~7 [n-critical_value(n) = 0] is too sensitive to noise
# 8~10 [n-critical_value(n) = 1], 11~12 [= 2], 13~14 [= 3]
# if k_1 <= k_2 and [k_1 - critical_value(k_1)] == [k_2 - critical_value(k_2)], then Lip_f(i, k_1) <= Lip_f(i, k_2),
# so the smallest k of each [k - critical_value(k)] is enough to cover all cases.
ks = [(k, c) for k in range(8, 14 + 1) if (c := critical_value(k)) == critical_value(k - 1)]
k_max = ks[-1][0]


buffer = 5


def lipschitz_constant[T: (np.float32, np.float64)](
    X: npt.NDArray[T],
    Y: npt.NDArray[T],
    indices: npt.NDArray[np.signedinteger],
    *,
    theiler_window: int = 0,
) -> npt.NDArray[T]:
    """
    Lipschitz constant of a mapping ``f : X -> Y`` with the neighborhoods in ``X``, at ``x_i``, ``i in indices``.

    Parameters
    ----------
    X : np.ndarray, shape (T,) or (T, D_x)
        Time series in the domain.
    Y : np.ndarray, shape (T,) or (T, D_y) or (B, T, D_y)
        Time series in the codomain.
        A batch of scalar series must be given as ``(B, T, 1)``.
    indices : np.ndarray, shape (M,)
        Time indices ``i`` at which to compute the Lipschitz constant.
    theiler_window : int, optional
        For each index ``i``, ``| j - i | <= theiler_window`` are excluded (default is 0).

    Returns
    -------
    np.ndarray, shape (M,) or (B, M)
        ``min_k Lip_f(i, k)`` for each ``i``.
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
    ValueError
        If fewer than ``k_max`` neighbors remain after excluding ``(x_j, y_j) = (x_i, y_i)`` at some index.
        Up to ``buffer`` such neighbors can be replaced by the next nearest ones.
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

    k_query = min(k_max + 2 * theiler_window + 1 + buffer, len(X))
    distances, neighbors = kdtree.query(X[indices], k=k_query)

    mask = np.abs(neighbors - indices[:, None]) > theiler_window  # (M, k_query)
    if (mask.sum(axis=-1) < k_max).any():
        raise ValueError(f"Not enough neighbors outside the Theiler window at some indices. Expected at least {k_max}, but got {mask.sum(axis=-1).min()}.")

    D_x_sq = distances**2
    D_y_sq = np.sum((Y[..., neighbors, :] - Y[..., indices, None, :]) ** 2, axis=-1)

    # Exclude 0/0 pairs, but retain positive/0 as infinity.
    mask = mask & ((D_x_sq > 0) | (D_y_sq > 0))  # (..., M, k_query)
    if (mask.sum(axis=-1) < k_max).any():
        raise ValueError(f"Too many 0/0 pairs at some indices. Up to {buffer} can be replaced; expected at least {k_max} valid neighbors, but got {mask.sum(axis=-1).min()}.")

    Z_sq = np.full_like(D_y_sq, np.inf)
    np.divide(D_y_sq, D_x_sq, out=Z_sq, where=D_x_sq > 0)

    mask = mask & (np.cumsum(mask, axis=-1) <= k_max)  # take first k_max neighbors for each row
    Z_sq = Z_sq[mask].reshape(*Z_sq.shape[:-1], k_max)  # (..., M, k_max)

    return np.sqrt(np.min([np.sort(Z_sq[..., :k], axis=-1)[..., c - 1] for k, c in ks], axis=0))


__all__ = ["buffer", "k_max", "ks", "lipschitz_constant"]
