"""
Run PECUZAL on the Rössler, Mackey-Glass, and Lorenz 96 systems, and save the time series and the steps.
Parameters of the systems follow Kraemer et al. (2021), appendix E.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from generate import lorenz96, mackey_glass, rk45, rossler

from pecuzal import pecuzal, save_step


def rossler_y() -> np.ndarray:
    """y component of the Rössler system, 10000 samples with a sampling time of 0.02."""
    _, states = rk45(rossler(a=0.2, b=0.2, c=5.7), np.random.default_rng(0).uniform(0.0, 2.0, size=3), dt=0.02, t_max=240)
    return states[2000:, [1]]


def mackey_glass_x() -> np.ndarray:
    """Mackey-Glass equation, 10000 samples with a sampling time of 0.5."""
    _, x = mackey_glass(tau=44, n=10, beta=0.2, gamma=0.1, x0=1.2, dt=0.05, t_max=6000)
    return x[::10][2000:, None]


def lorenz96_nodes() -> np.ndarray:
    """First three of the eight nodes of the Lorenz 96 system, 5000 samples with a sampling time of 0.1."""
    _, states = rk45(lorenz96(F=4.472), np.array([0.590, 0.766, 0.566, 0.460, 0.794, 0.854, 0.200, 0.298]), dt=0.1, t_max=750)
    return states[2500:, :3]


def first_zero_of_autocorrelation(x: np.ndarray) -> int:
    """The smallest lag at which the autocorrelation function of ``x`` is not positive."""
    x = x - x.mean()
    return next(lag for lag in range(1, len(x)) if x[:-lag] @ x[lag:] <= 0)


SYSTEMS = {
    "rossler": (rossler_y, 100),
    "mackey_glass": (mackey_glass_x, 100),
    "lorenz96": (lorenz96_nodes, 30),
}

if __name__ == "__main__":
    for name, (generate, max_delay) in SYSTEMS.items():
        directory = Path(__file__).parent / name
        directory.mkdir(exist_ok=True)
        for file in directory.glob("*.npz"):
            file.unlink()

        data = generate()
        data = (data - data.mean(axis=0)) / data.std(axis=0)
        np.save(directory / "data.npy", data)

        theiler_window = max(first_zero_of_autocorrelation(s) for s in data.T)

        with ThreadPoolExecutor(max_workers=1) as writer:
            for i, step in enumerate(pecuzal(data, max_delay, theiler_window=theiler_window)):
                writer.submit(save_step, directory / f"{i:04d}.npz", step)
                print(name, i, step.coordinates.T.tolist(), "->", step.candidates[:, step.selected].tolist() if step.selected >= 0 else None)
