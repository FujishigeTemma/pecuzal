"""
# L Statistic
L statistic quantifies "How Lipschitz continuous is the mapping ``f`` from ``X`` to ``Y``?".

## 1. Definition of Lipschitz continuity

Throughout, ``|| . ||`` denotes the Euclidean norm.

A mapping ``f : X -> Y`` is locally Lipschitz continuous at ``a`` if

    there exist ``r > 0`` and ``K >= 0``
    such that ``|| f(x) - f(x') || <= K || x - x' ||`` for any ``x, x' in X`` with ``|| x - a || < r, || x' - a || < r``.

A mapping ``f`` is locally Lipschitz continuous on ``X`` if it is locally Lipschitz continuous at every point ``a in X``.

A mapping ``f`` is Lipschitz continuous on ``X`` if

    there exists ``K >= 0``
    such that ``|| f(x) - f(x') || <= K || x - x' ||`` for any ``x, x' in X``.

## 2. (Local) Lipschitz constant

For ``r > 0``, the local Lipschitz constant at ``a`` is defined as

    ``Lip_f(a, r) = sup { || f(x) - f(x') || / || x - x' || : x != x', || x - a || < r, || x' - a || < r }``

Also, the Lipschitz constant of ``f`` is defined as

    ``Lip_f = sup { || f(x) - f(x') || / || x - x' || : x != x' }``

- ``f`` is locally Lipschitz continuous at ``a`` if and only if ``Lip_f(a, r)`` is finite for some ``r > 0``.
- ``f`` is locally Lipschitz continuous on ``X`` if and only if, for every ``a in X``, ``Lip_f(a, r)`` is finite for some ``r > 0``.
- ``f`` is Lipschitz continuous         on ``X`` if and only if ``Lip_f`` is finite.

Intuitively, ``Lip_f(a, r)`` is how much the neighborhood of ``a`` on ``X`` is stretched when mapped to ``Y``.

However, in practice, we often work with finite samples, which raises three issues:

  1. ``r`` cannot be arbitrarily small.
  2. The sample maximum of the ratio is only a lower bound of the ``sup``,
     whereas we need an upper bound.
  3. The sample maximum of the ratio is unstable. It is dominated by the pairs with the smallest ``|| x - x' ||``,
     which can amplify noise and computational errors in ``f``, making it unreliable.

For a given ``r``, a finite sample cannot give an upper bound of the ``sup``.

Instead, we replace ``Lip_f(a, r)`` with ``g(a, r)`` defined by

    ``g^2(a, r) = Var[ f(x) ] / Var[ x ]``

where ``x`` follows the distribution of ``X`` conditioned on ``|| x - a || < r``,
and ``Var[ z ] = E[ || z - E[z] ||^2 ]``.

Unlike the sample maximum, ``g`` computed from samples
is not dominated by the pairs with the smallest ``|| x - x' ||``.

Indeed, for any ``z_1, ..., z_n`` with mean ``z_bar``,

    ``sum_j || z_j - z_bar ||^2 = (1 / n) sum_{j < j'} || z_j - z_j' ||^2``

so, for samples ``x_1, ..., x_n``, ``g^2`` computed from them can be rewritten as

    ``sum_j || f(x_j) - f_bar ||^2 / sum_j || x_j - x_bar ||^2``
    ``= sum_{j < j'} || f(x_j) - f(x_j') ||^2 / sum_{j < j'} || x_j - x_j' ||^2``

whose denominator is the sum over all pairs.

## 3. Estimation of ``g``

Let ``x_1, ..., x_T`` be a time series in ``X``, and ``y_t = f(x_t)``.

We estimate ``g(a, r)`` at ``a = x_i``.

Let ``d_(1) <= d_(2) <= ...`` be the order statistics of ``{ || x_j - x_i || : | j - i | > w }``,
where ``w`` is the Theiler window, which excludes ``x_i`` and temporally correlated neighbors.

Given ``k``, let

    ``r(i, k) = d_(k+1)``
    ``J(i, k) = { i } + { j : || x_j - x_i || < r(i, k), | j - i | > w }``

be the distance from ``x_i`` to its ``(k+1)``-th nearest neighbor,
and the set of indices of the ``k`` nearest neighbors of ``x_i`` outside the Theiler window, including ``i`` itself.

We assume that, for a sufficiently large ``w``, given ``r(i, k)``, the ``k`` nearest neighbors are
i.i.d. samples of ``X`` conditioned on ``|| x - x_i || < r(i, k)``, but the center ``x_i`` itself is not.

Define the variances of the ``n = k + 1`` points indexed by ``J(i, k)``, and their ratio, as

    ``V_x(i, k) = (1 / n) sum_{j in J(i, k)} || x_j - x_bar(i, k) ||^2``
    ``V_y(i, k) = (1 / n) sum_{j in J(i, k)} || y_j - y_bar(i, k) ||^2``
    ``g^2(i, k) = V_y(i, k) / V_x(i, k)``

``V_x(i, k)`` and ``V_y(i, k)`` include ``x_i`` and are divided by ``n``, so they are not unbiased estimators
of ``Var[ x ]`` and ``Var[ f(x) ]``, nor is ``g^2(i, k)`` an unbiased estimator of ``g^2(x_i, r(i, k))``.

## 4. L statistic

``g`` on ``X`` is defined, for a set ``I`` of indices, by

    ``g^2 = (1 / |I|) sum_{i in I} g^2(i, k)``

``g`` is a ratio of a distance in ``Y`` to a distance in ``X``, so its value depends on the units of both.
To compare mappings from different ``X``, ``g`` must be multiplied by a distance in ``X``,
and to compare mappings to different ``Y``, ``g`` must be divided by a distance in ``Y``.

Define the distance ``alpha`` in ``X`` by

    ``alpha^2 = ( (1 / |I|) sum_{i in I} (1 / V_x(i, k)) )^(-1)``

The L statistic is defined as

    ``L = log10(alpha g)``
"""

import numpy as np
import numpy.typing as npt
from kdtree import KDTree

# Choose the smallest k in the empirically stable range k >= 3
# reported by Kraemer et al. (2021), section 2.2.
# When distances tie, the K nearest neighbors are chosen arbitrarily among the ties.
K = 3


def variances[T: (np.float32, np.float64)](
    X: npt.NDArray[T],
    Y: npt.NDArray[T],
    indices: npt.NDArray[np.signedinteger],
    *,
    theiler_window: int = 0,
) -> tuple[npt.NDArray[T], npt.NDArray[T]]:
    """
    Variances ``V_x(i, k)`` and ``V_y(i, k)`` of a mapping ``f : X -> Y`` at ``x_i``, ``i in indices``.

    Uses ``k = 3`` nearest neighbors in ``X`` and includes the center ``x_i`` itself.
    ``g^2(i, k)``, ``g``, and ``L`` are formed from the returned variances::

        V_x, V_y = variances(X, Y, indices)
        g = np.sqrt((V_y / V_x).mean(axis=-1))
        L = np.log10(alpha(V_x) * g)

    For batched ``Y``, each batch element is a mapping from the same ``X``,
    so all of them share the same neighborhoods and ``V_x(i, k)``,
    and ``g`` and ``L`` above are computed for each batch element.

    Parameters
    ----------
    X : np.ndarray, shape (T,) or (T, D_x)
        Time series in the domain, used for the neighbor search.
    Y : np.ndarray, shape (T,) or (T, D_y) or (B, T, D_y)
        Time series in the codomain.
        A batch of scalar series must be given as ``(B, T, 1)``.
    indices : np.ndarray, shape (M,)
        Integer time indices ``i`` at which to compute the variances.
    theiler_window : int, optional
        For each index ``i``, indices ``j`` with ``| j - i | <= theiler_window`` are excluded from
        the neighbor search (default is 0). The center ``x_i`` itself is always included.

    Returns
    -------
    V_x : np.ndarray, shape (M,)
        ``V_x(i, k)`` for each ``i``, shared by all batch elements. Always positive.
    V_y : np.ndarray, shape (M,) or (B, M)
        ``V_y(i, k)`` for each ``i`` and batch element.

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
        If fewer than ``k`` neighbors exist outside the Theiler window at some index.
    ValueError
        If ``V_x(i, k) = 0`` at some index (in which case ``g^2(i, k)`` is undefined).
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

    k_query = min(K + int(theiler_window) * 2 + 1, len(X))
    _, neighbors = kdtree.query(X[indices], k=k_query)

    mask = np.abs(neighbors - indices[:, None]) > theiler_window
    if (mask.sum(axis=-1) < K).any():
        raise ValueError(f"Not enough neighbors outside the Theiler window at some indices. Expected at least {K}, but got {mask.sum(axis=-1).min()}.")

    mask = mask & (np.cumsum(mask, axis=-1) <= K)  # take first k neighbors for each row
    neighbors = neighbors[mask].reshape(-1, K)  # (M, k)
    neighbors = np.concatenate((indices[:, None], neighbors), axis=1)  # (M, k + 1)

    # (M, k + 1, D_x); subtract the center first to reduce cancellation in the mean.
    X_neighbors = X[neighbors] - X[indices, None, :]
    X_centered = X_neighbors - np.mean(X_neighbors, axis=-2, keepdims=True)
    V_x = np.mean(np.sum(X_centered**2, axis=-1), axis=-1)
    if (V_x == 0).any():
        raise ValueError("A selected neighborhood has zero variance in X; g^2 is undefined.")

    # (..., M, k + 1, D_y)
    Y_neighbors = Y[..., neighbors, :] - Y[..., indices, None, :]
    Y_centered = Y_neighbors - np.mean(Y_neighbors, axis=-2, keepdims=True)
    V_y = np.mean(np.sum(Y_centered**2, axis=-1), axis=-1)

    return V_x, V_y


def alpha(V_x: npt.NDArray[np.floating]) -> float:
    """
    Distance ``alpha`` in ``X`` by which ``g`` is multiplied in the L statistic.

    For the set ``I`` of indices at which ``V_x(i, k)`` is given, ``alpha`` is defined by::

        alpha^2 = ( (1 / |I|) sum_{i in I} (1 / V_x(i, k)) )^(-1)

    With this ``alpha``::

        alpha^2 g^2 = sum_{i in I} a_i V_y(i, k)
        a_i = (1 / V_x(i, k)) / sum_{s in I} (1 / V_x(s, k))

    The weights ``a_i`` sum to one, so ``alpha^2 g^2`` lies between the smallest and the largest ``V_y(i, k)``,
    whereas ``g^2`` alone can be arbitrarily large when some ``V_x(i, k)`` is small.

    Parameters
    ----------
    V_x : np.ndarray, shape (M,)
        ``V_x(i, k)`` for each ``i in I``, as returned by ``variances``.

    Returns
    -------
    float
        ``alpha``.

    Raises
    ------
    ValueError
        If ``V_x`` is not a nonempty 1D array.
    ValueError
        If ``V_x`` contains non-positive or non-finite numbers.
    """
    if V_x.ndim != 1 or V_x.size == 0:
        raise ValueError("V_x must be a nonempty 1D array.")
    if not np.isfinite(V_x).all() or (V_x <= 0).any():
        raise ValueError("V_x must contain positive finite numbers.")

    return float(1.0 / np.sqrt(np.mean(1.0 / V_x)))


__all__ = ["K", "alpha", "variances"]
