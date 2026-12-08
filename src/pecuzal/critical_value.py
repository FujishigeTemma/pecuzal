import math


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
