from collections.abc import Callable

import numpy as np

__all__ = ["lorenz96", "mackey_glass", "rk45", "rossler"]

# Dormand-Prince 5(4)
A = np.array(
    [
        [0, 0, 0, 0, 0, 0],
        [1 / 5, 0, 0, 0, 0, 0],
        [3 / 40, 9 / 40, 0, 0, 0, 0],
        [44 / 45, -56 / 15, 32 / 9, 0, 0, 0],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0, 0],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656, 0],
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
    ]
)
C = A.sum(axis=1)
E = np.array([71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40])


def rk45(
    f: Callable[[float, np.ndarray], np.ndarray],
    X0: np.ndarray,
    dt: float,
    t_max: int,
    rtol: float = 1e-6,
    atol: float = 1e-9,
):
    """Integrate ``dx/dt = f(t, x)`` via the adaptive Dormand-Prince RK45 method.

    The step size adapts between samples, while the output stays on the uniform grid of spacing ``dt``.

    Parameters
    ----------
    f : Callable[[float, np.ndarray], np.ndarray]
        Right-hand side of the system.
    X0 : np.ndarray
        Initial condition of shape ``(D,)``.
    dt : float
        Sampling time step.
    t_max : int
        Maximum time.
    rtol : float
        Relative tolerance of the local error.
    atol : float
        Absolute tolerance of the local error.

    Returns
    -------
    t : np.ndarray
        Time array.
    X : np.ndarray
        Trajectory of shape ``(N, D)``.
    """
    t = np.arange(0, t_max, dt)
    X = np.zeros((len(t), len(X0)))
    X[0] = X0

    K = np.zeros((7, len(X0)))
    h = dt

    for i in range(1, len(t)):
        s, x = t[i - 1], X[i - 1]

        while s < t[i]:
            last = h >= t[i] - s
            step = t[i] - s if last else h

            for j in range(7):
                K[j] = f(s + C[j] * step, x + step * (A[j, :j] @ K[:j]))

            x_new = x + step * (A[6] @ K[:6])
            error = np.max(np.abs(step * (E @ K)) / (atol + rtol * np.maximum(np.abs(x), np.abs(x_new))))
            accepted = error <= 1

            if accepted:
                s, x = t[i] if last else s + step, x_new
            if not (accepted and last):
                h = step * min(10, max(0.2, 0.9 * error**-0.2)) if error > 0 else step * 10

        X[i] = x

    return t, X


def rossler(a: float, b: float, c: float):
    """Vector field of the Rössler system.

    Parameters
    ----------
    a : float
        Spiral growth rate (typical: 0.2).
    b : float
        Constant injection into z (typical: 0.2).
    c : float
        Folding threshold (typical: 5.7).

    Returns
    -------
    f : Callable[[float, np.ndarray], np.ndarray]
        Right-hand side ``f(t, x)`` for a state ``(x, y, z)`` of shape ``(3,)``.
    """

    def f(t: float, x: np.ndarray):
        return np.array([-x[1] - x[2], x[0] + a * x[1], b + (x[0] - c) * x[2]])

    return f


def lorenz96(F: float):
    """Vector field of the Lorenz 96 system.

    Parameters
    ----------
    F : float
        Forcing constant (typical: 8 for chaos).

    Returns
    -------
    f : Callable[[float, np.ndarray], np.ndarray]
        Right-hand side ``f(t, x)`` for a state of shape ``(D,)`` with ``D >= 4``.
    """

    def f(t: float, x: np.ndarray):
        return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + F

    return f


def mackey_glass(tau: float, n: int, beta: float, gamma: float, x0: float, dt: float, t_max: int):
    """Generate a Mackey-Glass chaotic time series via forward Euler integration.

    Parameters
    ----------
    tau : float
        Delay parameter (typical: 17 for chaos).
    n : int
        Nonlinearity exponent (typical: 10).
    beta : float
        Feedback strength (typical: 0.2).
    gamma : float
        Decay rate (typical: 0.1).
    x0 : float
        Initial condition.
    dt : float
        Integration time step.
    t_max : int
        Maximum time.

    Returns
    -------
    t : np.ndarray
        Time array.
    x : np.ndarray
        1D time series.
    """

    def f(x, x_tau):
        return beta * x_tau / (1 + x_tau**n) - gamma * x

    t = np.arange(0, t_max, dt)
    x = np.zeros_like(t)

    tau_idx = int(tau / dt)
    x[:tau_idx] = x0

    for i in range(tau_idx, len(t)):
        x[i] = x[i - 1] + dt * f(x[i - 1], x[i - tau_idx])

    return t, x
