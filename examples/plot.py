from pathlib import Path

import numpy as np
from matplotlib import rc_context

from pecuzal import load_step
from pecuzal.plot import STYLE, plot_continuity, plot_L, plot_steps


def plot_directory(directory: Path, output: Path) -> None:
    """Save ``{directory.name}_{L,continuity,steps}.png`` in ``output`` from the ``data.npy`` and the steps saved in ``directory``."""
    data = np.load(directory / "data.npy")
    steps = [load_step(file) for file in sorted(directory.glob("*.npz"))]
    steps = [step for step in steps if step.selected >= 0] + [steps[-1]]

    coordinates = steps[-1].coordinates
    series = coordinates[1, 0]
    projection = coordinates[:, :2] if coordinates.shape[1] >= 2 else np.array([[0, 1], [series, series]])

    figures = {
        "L": plot_L(data, steps, projection),
        "continuity": plot_continuity(steps),
        "steps": plot_steps(data, steps, projection),
    }
    for name, figure in figures.items():
        figure.savefig(output / f"{directory.name}_{name}.png")


if __name__ == "__main__":
    examples = Path(__file__).parent

    with rc_context(STYLE):
        for directory in sorted(path for path in examples.iterdir() if (path / "data.npy").exists()):
            plot_directory(directory, examples)
