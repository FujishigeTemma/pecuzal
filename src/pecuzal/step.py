import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt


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
    V_x : np.ndarray, shape (n,)
        Variance ``V_x[t]`` of the mapping ``x(t) -> x(t + T)``, shared by all horizons ``T``.
    V_y : np.ndarray, shape (max_delay, n)
        Variance ``V_y[T - 1, t]`` of the mapping ``x(t) -> x(t + T)`` for horizons ``T = 1, ..., max_delay``.
    candidates : np.ndarray, shape (2, P)
        Delays (row 0) and time series (row 1) of the candidates, sorted by delay and then by time series.
    delta_L : np.ndarray, shape (P,)
        ``Delta L_c`` of each candidate.
    selected : int
        Column of ``candidates`` appended to ``x`` in the next step, or ``-1`` if no candidate of this step is selected.
    """

    coordinates: npt.NDArray[np.intp]
    epsilon: npt.NDArray[T]
    V_x: npt.NDArray[T]
    V_y: npt.NDArray[T]
    candidates: npt.NDArray[np.intp]
    delta_L: npt.NDArray[T]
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
            V_x=file["V_x"],
            V_y=file["V_y"],
            candidates=file["candidates"],
            delta_L=file["delta_L"],
            selected=int(file["selected"]),
        )


__all__ = ["Step", "load_step", "save_step"]
