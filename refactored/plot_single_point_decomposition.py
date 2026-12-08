"""2x2 decomposition of the target-band IL for the single-drive-point greedy designs (reward_landscape_single_point.py).

For each drive point (rows) and tuning (columns): greedy designs with 10 / 50 / 90 resonators, evaluated at the drive point
the design was made for ("at point") and averaged over the other valid drive points ("elsewhere"). Four bars per design:
mass effect on input power, mass effect on radiation, resonance effect on input power, resonance effect on radiation;
the black tick is IL_T (the sum of the four bars).
Usage: python plot_single_point_decomposition.py [results folder, default results/reward_landscape_low_eta]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COMPONENTS = (("il_mass_in", "mass, input", "#9ab8de"), ("il_mass_rad", "mass, radiated", "#2a78d6"),
              ("dil_res_in", "resonance, input", "#f2b27e"), ("dil_res_rad", "resonance, radiated", "#eb6834"))


def plot_single_point_decomposition(results_folder):
    summary = json.load(open(results_folder / "single_point" / "summary.json"))
    points = summary["results"]
    tunings = list(next(iter(points.values())).keys())
    figure, axes = plt.subplots(len(points), len(tunings), figsize=(9.5, 3.4 * len(points)), layout="constrained",
                                sharey=True)
    for row, (point_name, per_tuning) in enumerate(points.items()):
        column_index = summary["points"][point_name]["column"]
        for column, tuning in enumerate(tunings):
            axis = axes[row, column]
            entries = []
            for occupancy, values in per_tuning[tuning]["occupancies"].items():
                entries.append((f"{occupancy} at point", values["greedy"]["decomposition_at_point"]["T"]))
                entries.append((f"{occupancy} elsewhere", values["greedy"]["decomposition_elsewhere"]["T"]))
            positions = np.arange(len(entries))
            for offset, (key, label, color) in enumerate(COMPONENTS):
                axis.bar(positions + (offset - 1.5) * 0.2, [entry[1][key] for entry in entries], width=0.2,
                         color=color, label=label)
            axis.plot(positions, [entry[1]["il"] for entry in entries], "k_", ms=12, mew=2, label="IL_T")
            axis.set_xticks(positions, [entry[0] for entry in entries], rotation=60, fontsize=7)
            axis.axhline(0, color="#6b6b6b", lw=0.8)
            axis.grid(True, alpha=0.3)
            axis.set_title(f"{point_name} (column {column_index}), f_r = {float(tuning) / 1000:.1f} kHz", fontsize=9)
        axes[row, 0].set_ylabel("band T IL of the greedy design (dB)")
    axes[0, 0].legend(fontsize=7)
    path = results_folder / "figures" / "decomposition_single_point_greedy.pdf"
    figure.savefig(path)
    plt.close(figure)
    return path


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results" / "reward_landscape_low_eta"
    print(plot_single_point_decomposition(folder))
