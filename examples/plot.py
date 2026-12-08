from pathlib import Path

import numpy as np
from compute import OBJECTIVES, SYSTEMS
from matplotlib import rc_context

from pecuzal import load_step
from pecuzal.plot import STYLE, plot_continuity, plot_cost, plot_steps


def plot_directory(data: np.ndarray, directory: Path, output: Path) -> None:
    """Save ``{directory.name}_{cost,continuity,steps}.png`` in ``output`` from ``data`` and the steps saved in ``directory``."""
    steps = [load_step(file) for file in sorted(directory.glob("*.npz"))]
    steps = [step for step in steps if step.selected >= 0] + [steps[-1]]

    coordinates = steps[-1].coordinates
    series = coordinates[1, 0]
    projection = coordinates[:, :2] if coordinates.shape[1] >= 2 else np.array([[0, 1], [series, series]])

    figures = {
        "cost": plot_cost(data, steps, projection),
        "continuity": plot_continuity(steps),
        "steps": plot_steps(data, steps, projection),
    }
    for name, figure in figures.items():
        figure.savefig(output / f"{directory.name}_{name}.png")


if __name__ == "__main__":
    examples = Path(__file__).parent

    with rc_context(STYLE):
        for name, (generate, _) in SYSTEMS.items():
            data = generate()
            data = (data - data.mean(axis=0)) / data.std(axis=0)
            for objective in OBJECTIVES:
                plot_directory(data, examples / objective / name, examples / objective)
