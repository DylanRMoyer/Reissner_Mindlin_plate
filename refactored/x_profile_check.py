"""x-profile of the vibration, averaged over y, for the bare plate and the full lattice (f_r 1.2 kHz, mu 0.25), point
shaker and line force on x = 0. Tests the picture of radiation_efficiency_check.py: in the Bloch gap the line-load
wave is reflected by the lattice and the energy piles up in the strip between the loaded edge and the first resonator
column (x = 0.05 m), while the rest of the plate decays.

Profile: |v(x, y)|^2 at the radiation points (cell centers, 100 x 100), mean over y for each of the 100 x values,
given in dB relative to the bare plate's plate-mean <|v|^2> (same band or frequency), so 0 dB = the bare mean.
Rows: gap-band integral (1031.4-1195.3 Hz); single frequencies in the gap. Cached FE sweeps only (as in
radiation_efficiency_check.py). Output: results/line_load_excitation/x_profile_check.{pdf,txt}

Run in fenicsx-env-complex:  MPLBACKEND=Agg python -u x_profile_check.py   (~1 min)"""
import numpy as np

from insertion_loss import band_integral
from line_load import LineLoadParameters
from probe import mobility_at_probes
from radiation import build_radiation_points
from radiation_efficiency_check import cached_point_sweep, cached_line_sweep, GAP_HZ, SITES_PER_SIDE, CELL_LENGTH
from validate_compliance_reward import (build_setup, build_fine_grid, resonator_parameters, vamm_list_from_parameters,
                                        BAND_HZ, RESONATOR_GAMMA, FINE_POINTS_PER_WIDTH, STRIDES, REWARD_STRIDE)
from validate_line_load import OUTPUT_DIR, VALIDATION_BAND_HZ
from vamm_grid import cell_center_positions

SINGLE_FREQUENCIES_HZ = (1056.0, 1113.0, 1170.0)   # nearest points of each grid are used


def y_averaged_profile(sweep, probes):
    """(x values, |v|^2 averaged over y: shape (n_x, n_freq)) for a total force of 1 N."""
    velocity = mobility_at_probes(sweep, probes, 1.0)
    x_values = np.round([probe.x for probe in probes], 9)
    unique_x = np.unique(x_values)
    squared = np.abs(velocity) ** 2
    profile = np.array([squared[x_values == x].mean(axis=0) for x in unique_x])
    return unique_x, profile


def main():
    reward_grid = build_fine_grid(BAND_HZ, RESONATOR_GAMMA, FINE_POINTS_PER_WIDTH, max(STRIDES))[::REWARD_STRIDE]
    line_grid = np.linspace(*VALIDATION_BAND_HZ, 17)
    setup = build_setup(100, reward_grid)
    plate_config = setup.plate_config
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    SITES_PER_SIDE, SITES_PER_SIDE))
    stiffness, mass = resonator_parameters(plate_config, CELL_LENGTH, 1200.0, 0.25)
    full_lattice = vamm_list_from_parameters(np.ones(len(site_positions), dtype=int), site_positions, stiffness,
                                             mass, RESONATOR_GAMMA)
    probes = build_radiation_points(setup.domain, setup.function_space, plate_config)[0]
    line_load = LineLoadParameters(edge="x=0", total_force=1.0)

    cases = {}
    for name, grid, get_sweep in (
            ("point shaker (0.33, 0.33) m", reward_grid, lambda vamms: cached_point_sweep(setup, reward_grid, vamms)),
            ("line force x = 0", line_grid, lambda vamms: cached_line_sweep(setup, line_grid, vamms, line_load))):
        x_values, profile_bare = y_averaged_profile(get_sweep(None), probes)
        _, profile_lattice = y_averaged_profile(get_sweep(full_lattice), probes)
        cases[name] = dict(f_values=np.asarray(grid), x=x_values, bare=profile_bare, lattice=profile_lattice)

    lines = ["y-averaged |v|^2 vs x, dB re the bare plate-mean <|v|^2> (gap-band integral 1031.4-1195.3 Hz)", ""]
    for name, case in cases.items():
        f_values, x_values = case["f_values"], case["x"]
        gap_bare = np.array([band_integral(f_values, row, *GAP_HZ) for row in case["bare"]])
        gap_lattice = np.array([band_integral(f_values, row, *GAP_HZ) for row in case["lattice"]])
        reference = gap_bare.mean()
        case["gap_bare_db"] = 10 * np.log10(gap_bare / reference)
        case["gap_lattice_db"] = 10 * np.log10(gap_lattice / reference)
        case["single"] = []
        for target in SINGLE_FREQUENCIES_HZ:
            index = int(np.argmin(np.abs(f_values - target)))
            single_reference = case["bare"][:, index].mean()
            case["single"].append((f_values[index], 10 * np.log10(case["bare"][:, index] / single_reference),
                                   10 * np.log10(case["lattice"][:, index] / single_reference)))
        # decay inside the lattice: straight-line fit of the lattice profile (dB) over 0.1 <= x <= 0.6 m
        inside = (x_values >= 0.1) & (x_values <= 0.6)
        slope_db_per_m = np.polyfit(x_values[inside], case["gap_lattice_db"][inside], 1)[0]
        lines.append(f"{name}")
        for x_from, x_to in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.30), (0.30, 0.60), (0.60, 1.0)):
            in_range = (x_values >= x_from) & (x_values < x_to)
            bare_db = 10 * np.log10(gap_bare[in_range].mean() / reference)
            lattice_db = 10 * np.log10(gap_lattice[in_range].mean() / reference)
            lines.append(f"  {x_from:.2f} <= x < {x_to:.2f} m: bare {bare_db:+6.1f} dB, lattice {lattice_db:+6.1f} dB, "
                         f"change {lattice_db - bare_db:+6.1f} dB")
        lines.append(f"  lattice, linear fit 0.1-0.6 m: {slope_db_per_m * CELL_LENGTH:+.1f} dB per cell (0.1 m)")
        lines.append(f"  single frequencies used: {[round(float(f), 1) for f, _, _ in case['single']]} Hz")
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    (OUTPUT_DIR / "x_profile_check.txt").write_text(text + "\n")

    import matplotlib.pyplot as plt
    rows = 1 + len(SINGLE_FREQUENCIES_HZ)
    figure, axes = plt.subplots(rows, 2, figsize=(9.5, 2.4 * rows + 0.6), layout="constrained", sharex=True,
                                squeeze=False)
    resonator_columns = (np.arange(SITES_PER_SIDE) + 0.5) * CELL_LENGTH
    for column, (name, case) in enumerate(cases.items()):
        panels = [("gap-band integral", case["gap_bare_db"], case["gap_lattice_db"])] + [
            (f"{f:.0f} Hz", bare, lattice) for f, bare, lattice in case["single"]]
        for row, (label, bare, lattice) in enumerate(panels):
            axis = axes[row, column]
            for x in resonator_columns:
                axis.axvline(x, color="#eb6834", lw=0.6, alpha=0.5)
            axis.axvspan(0, 0.05, color="#000000", alpha=0.06, lw=0)
            axis.plot(case["x"], bare, color="#6b6b6b", lw=1.5, label="bare plate")
            axis.plot(case["x"], lattice, color="#2a78d6", lw=1.5, label="full lattice")
            axis.axhline(0, color="#6b6b6b", lw=0.8, ls=":")
            axis.grid(True, alpha=0.3)
            axis.set_title(f"{name}: {label}", fontsize=9)
            if column == 0:
                axis.set_ylabel("dB re bare mean")
            if row == 0:
                axis.plot([], [], color="#eb6834", lw=0.6, alpha=0.5, label="resonator columns")
                axis.legend(fontsize=8)
        axes[-1, column].set_xlabel("x (m)  (loaded edge of the line force at x = 0; shaded: 0-0.05 m)")
    figure.suptitle("Vibration profile across the plate: |v|^2 averaged over y, bare plate vs full lattice "
                    "(f_r = 1.2 kHz)", fontsize=10)
    figure.savefig(OUTPUT_DIR / "x_profile_check.pdf")
    plt.close(figure)
    print(f"Saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
