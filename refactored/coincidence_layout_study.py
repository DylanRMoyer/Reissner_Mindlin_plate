"""Layout study of the AP2 reward at three resonator tunings: f_r = 1.2 kHz (reference), 2.0 kHz (below the
coincidence frequency, ~2.45 kHz for 5 mm steel) and 3.0 kHz (above it); mass ratio 0.25, gamma_r 0.02.

Per tuning:
  1 Bloch gap of the 0.1 m cell with one centered resonator (FE, cached).
  2 Compliance precompute over 0.75-1.30 f_r (cached; run with --phase precompute and default threads).
  3 Reward band: one-third octave centered at f_r, widened to contain the Bloch gap, then widened again while a
    strong feature lies just outside an edge (within 1/12 octave): an extremum of the full-lattice IL with
    |IL| >= 6 dB, or a peak of the bare radiated power of at least half the band's bare maximum. Each such feature is
    included with a margin of two resonance widths (2 gamma_r f). "When in doubt, include."
  4 2000 random layouts each at 10 / 50 / 90 % occupation: band IL on the wide band and on the gap band, gain and
    harm (as in penalized_power_reduction), depth of the IL dip above the gap.
  5 Best / worst sparse layouts: frequency of their largest power reduction (dominant gain frequency f*), the bare
    plate's eigenmodes near f*, the forced bare field at f* and its amplitude at the occupied sites, the forced
    field with the best layout (FE single-frequency solves).
Plots per tuning and one side-by-side comparison go to results/layout_study_coincidence/.

Run in fenicsx-env-complex:
  MPLBACKEND=Agg python -u coincidence_layout_study.py --phase precompute
  OMP_NUM_THREADS=1 MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true python -u coincidence_layout_study.py --phase analysis
"""
import argparse
import dataclasses
import json
import time

import numpy as np

from sweep_cache import CACHE_DIR, make_cache_key, get_or_compute_compliance_precompute, get_or_compute_dispersion
from parameter_study import radiation_cache_settings
from validate_compliance_reward import build_setup, resonator_parameters
from vamm_grid import cell_center_positions
from frequency_sweep import build_frequency_grid, frequency_sweep_plate
from compliance_reward import precompute_compliance, radiated_power_of_layout, build_point_load_matrix
from insertion_loss import band_insertion_loss_radiated_db, band_integral
from point_coupling import create_vamm_list_and_assign_indices, compute_phi_and_dofs_for_vamm_list

OUTPUT_DIR = CACHE_DIR / "layout_study_coincidence"
TUNINGS_HZ = (1200.0, 2000.0, 3000.0)
MASS_RATIO = 0.25
RESONATOR_GAMMA = 0.02
POINTS_PER_WIDTH = 5
PRECOMPUTE_RANGE = (0.75, 1.30)          # times f_r
GUARD_FACTOR = 2 ** (1 / 12)             # "just outside an edge": within 1/12 octave
FEATURE_IL_DB = 6.0
FEATURE_BARE_SHARE = 0.5
OCCUPATIONS = (0.1, 0.5, 0.9)
LAYOUTS_PER_OCCUPATION = 2000
SITES_PER_SIDE = 10
CELL_LENGTH = 0.1
COLORS = dict(bare="#6b6b6b", full="#2a78d6", sparse="#eb6834", dense="#1baf7a", worst="#e34948")


# --- helpers ---

def coincidence_frequency_hz(plate_config, speed_of_sound=343.0):
    """f_c = c^2 / (2 pi) sqrt(rho h / D), D = E h^3 / (12 (1 - nu^2)), E and nu from the Lame constants."""
    lame_mu, lame_lambda = plate_config.mu, plate_config.lambda_
    youngs_modulus = lame_mu * (3 * lame_lambda + 2 * lame_mu) / (lame_lambda + lame_mu)
    poisson_ratio = lame_lambda / (2 * (lame_lambda + lame_mu))
    bending_stiffness = youngs_modulus * plate_config.thickness ** 3 / (12 * (1 - poisson_ratio ** 2))
    return speed_of_sound ** 2 / (2 * np.pi) * np.sqrt(plate_config.rho * plate_config.thickness / bending_stiffness)


def precompute_for_tuning(setup, site_positions, resonator_frequency_hz):
    frequency_grid = build_frequency_grid(PRECOMPUTE_RANGE[0] * resonator_frequency_hz,
                                          PRECOMPUTE_RANGE[1] * resonator_frequency_hz,
                                          gamma=RESONATOR_GAMMA, points_per_fwhm=POINTS_PER_WIDTH)
    settings = dict(plate_config=setup.plate_config, shaker_config=setup.shaker_config,
                    grid=np.asarray(frequency_grid), gamma_plate=setup.gamma_plate, free_plate=True,
                    excitation="force", deg=2, el_type="Lagrange",
                    shear_quadrature_degree=setup.shear_quadrature_degree, site_positions=site_positions,
                    **radiation_cache_settings(setup), compliance_code_version="v1")
    key, blob = make_cache_key(**settings)
    precompute, timings = get_or_compute_compliance_precompute(
        CACHE_DIR / f"compliance_precompute_{key}.npz",
        compute=lambda: precompute_compliance(setup, frequency_grid, site_positions), settings_blob=blob)
    if timings is not None:
        print(f"  precompute {resonator_frequency_hz:.0f} Hz: {timings['total_s'] / 60:.1f} min for "
              f"{timings['number_of_frequencies']} frequencies", flush=True)
    return precompute


def bloch_gap_near(plate_config, resonator_frequency_hz):
    """Complete Bloch gap of the 0.1 m cell (centered resonator, same mass ratio) closest to f_r, or None."""
    from dispersion import unit_cell_element_counts, build_wavevector_path, dispersion_sweep, find_complete_gaps
    from problem_setup import build_plate_problem
    elements_x, elements_y = unit_cell_element_counts(CELL_LENGTH, CELL_LENGTH)
    cell_config = dataclasses.replace(plate_config, length=CELL_LENGTH, width=CELL_LENGTH, nx=elements_x, ny=elements_y)
    _, cell_space, _, cell_problem = build_plate_problem(cell_config, deg=2, el_type="Lagrange")
    path = build_wavevector_path(CELL_LENGTH, CELL_LENGTH, points_per_segment=40)
    stiffness, mass = resonator_parameters(plate_config, CELL_LENGTH, resonator_frequency_hz, MASS_RATIO)
    cell_resonators = create_vamm_list_and_assign_indices([(CELL_LENGTH / 2, CELL_LENGTH / 2, stiffness, mass)])
    limit_hz = 1.5 * resonator_frequency_hz
    settings = dict(cell_config=cell_config, deg=2, el_type="Lagrange", wavevectors=path.wavevectors,
                    maximum_frequency_hz=limit_hz, vamm_list=cell_resonators, track_bands=False,
                    minimum_match_quality=0.5, code_version="v1")
    key, blob = make_cache_key(**settings)
    result = get_or_compute_dispersion(
        CACHE_DIR / f"dispersion_vamm_{key}.npz",
        compute=lambda: dispersion_sweep(function_space=cell_space, problem=cell_problem, plate_config=cell_config,
                                         wavevector_path=path, maximum_frequency_hz=limit_hz,
                                         vamm_list=cell_resonators),
        settings_blob=blob)
    gaps = find_complete_gaps(result.frequencies, result.path)
    if not gaps:
        return None
    nearest = min(gaps, key=lambda gap: abs(np.log(gap.centre_hz / resonator_frequency_hz)))
    return (nearest.lower_edge_hz, nearest.upper_edge_hz)


def local_extrema(values):
    """Indices of interior local maxima and minima."""
    interior = np.arange(1, len(values) - 1)
    maxima = interior[(values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])]
    minima = interior[(values[1:-1] < values[:-2]) & (values[1:-1] <= values[2:])]
    return maxima, minima


def choose_band(f_values, power_bare, power_full, gap, resonator_frequency_hz):
    """Rule of the module docstring. Returns (lower, upper, list of reasons, clipped flag)."""
    lower, upper = resonator_frequency_hz * 2 ** (-1 / 6), resonator_frequency_hz * 2 ** (1 / 6)
    reasons = [f"one-third octave at f_r: {lower:.0f}-{upper:.0f} Hz"]
    if gap is not None:
        new_lower = min(lower, gap[0] * (1 - 2 * RESONATOR_GAMMA))
        new_upper = max(upper, gap[1] * (1 + 2 * RESONATOR_GAMMA))
        if (new_lower, new_upper) != (lower, upper):
            reasons.append(f"widened to contain the Bloch gap {gap[0]:.0f}-{gap[1]:.0f} Hz")
        lower, upper = new_lower, new_upper
    insertion_loss = 10 * np.log10(power_bare / power_full)
    il_max, il_min = local_extrema(insertion_loss)
    bare_max, _ = local_extrema(power_bare)
    for _ in range(20):
        inside = (f_values >= lower) & (f_values <= upper)
        bare_threshold = FEATURE_BARE_SHARE * power_bare[inside].max()
        features = [(f_values[i], f"full-lattice IL {insertion_loss[i]:+.1f} dB")
                    for i in np.concatenate([il_max, il_min]) if abs(insertion_loss[i]) >= FEATURE_IL_DB]
        features += [(f_values[i], f"bare power peak ({power_bare[i] / power_bare[inside].max():.2f} of band max)")
                     for i in bare_max if power_bare[i] >= bare_threshold]
        changed = False
        for frequency, reason in features:
            if lower / GUARD_FACTOR <= frequency < lower:
                lower = frequency * (1 - 2 * RESONATOR_GAMMA)
                reasons.append(f"lower edge to {lower:.0f} Hz: {reason} at {frequency:.0f} Hz")
                changed = True
            elif upper < frequency <= upper * GUARD_FACTOR:
                upper = frequency * (1 + 2 * RESONATOR_GAMMA)
                reasons.append(f"upper edge to {upper:.0f} Hz: {reason} at {frequency:.0f} Hz")
                changed = True
        if not changed:
            break
    clipped = lower < f_values[0] or upper > f_values[-1]
    lower, upper = max(lower, f_values[0]), min(upper, f_values[-1])
    if clipped:
        reasons.append("CLIPPED to the precompute range")
    return lower, upper, reasons, clipped


def layout_metrics(f_values, power_bare, power, band, gap):
    insertion_loss = 10 * np.log10(power_bare / power)
    difference = power_bare - power
    bare_integral = band_integral(f_values, power_bare, *band)
    metrics = dict(
        il_band=band_insertion_loss_radiated_db(f_values, power_bare, power, *band),
        gain=band_integral(f_values, np.maximum(difference, 0), *band) / bare_integral,
        harm=band_integral(f_values, np.maximum(-difference, 0), *band) / bare_integral,
        frequency_of_largest_gain=f_values[np.argmax(np.where((f_values >= band[0]) & (f_values <= band[1]),
                                                              difference, -np.inf))])
    metrics["il_gap"] = (band_insertion_loss_radiated_db(f_values, power_bare, power, *gap) if gap is not None
                         else np.nan)
    above = (f_values > (gap[1] if gap is not None else band[0])) & (f_values <= band[1])
    metrics["dip_above_gap_db"] = insertion_loss[above].min()
    return metrics


def site_grid(state):
    """Bit string (index i * n_y + j) -> (n_x, n_y) array, x index first."""
    return np.asarray(state).reshape(SITES_PER_SIDE, SITES_PER_SIDE)


def field_on_grid(setup, w_values):
    """Collapsed-w DOF values -> (x grid, y grid, values on the regular Q2 node grid)."""
    from weak_form import collapse_w_subspace
    function_space_w, _ = collapse_w_subspace(setup.function_space)
    coordinates = np.round(function_space_w.tabulate_dof_coordinates()[:, :2], 9)   # float noise breaks the sort
    order = np.lexsort((coordinates[:, 0], coordinates[:, 1]))
    nodes_per_side = int(round(np.sqrt(len(coordinates))))
    values = np.asarray(w_values)[order].reshape(nodes_per_side, nodes_per_side)
    x = coordinates[order, 0].reshape(nodes_per_side, nodes_per_side)
    y = coordinates[order, 1].reshape(nodes_per_side, nodes_per_side)
    return x, y, values


def forced_w_field(setup, frequency_hz, state=None, stiffness=None, mass=None, site_positions=None):
    vamm_list = phi_list = dofs_list = None
    if state is not None and np.any(state):
        vamm_list = create_vamm_list_and_assign_indices(
            [(x, y, stiffness, mass, RESONATOR_GAMMA) for (x, y), bit in zip(site_positions, state) if bit])
        phi_list, dofs_list, _ = compute_phi_and_dofs_for_vamm_list(setup.domain, setup.function_space, vamm_list)
    sweep = frequency_sweep_plate(
        domain=setup.domain, function_space=setup.function_space, problem=setup.problem,
        plate_config=setup.plate_config, f_start=frequency_hz, f_end=frequency_hz, vamm_list=vamm_list,
        phi_list=phi_list, global_dofs_parent_list=dofs_list, frequency_grid=[frequency_hz], gamma=setup.gamma_plate,
        free_plate=True, excitation="force", shaker_config=setup.shaker_config, factorization_package="mumps",
        shear_quadrature_degree=setup.shear_quadrature_degree)
    return sweep.w_field[0]


def eigenmodes_near(setup, frequency_hz, number_of_modes=8):
    from solve import solve_evp
    from weak_form import collapse_w_subspace
    frequencies, modes = solve_evp(domain=setup.domain, function_space=setup.function_space, problem=setup.problem,
                                   bcs=[], eigenmode_number=number_of_modes, target_hz=frequency_hz, ncv_factor=4,
                                   shear_quadrature_degree=setup.shear_quadrature_degree, shift_at_target=True)
    _, w_to_parent = collapse_w_subspace(setup.function_space)
    order = np.argsort(np.abs(np.asarray(frequencies) - frequency_hz))
    return [(frequencies[i], modes[i][0].x.array.real.copy(), np.asarray(w_to_parent)) for i in order]


# --- plotting (Bode style of the project: 9.5 in wide, constrained layout, grid alpha 0.3, legend size 8) ---

def shade_bands(axis, band, gap):
    axis.axvspan(*band, color="#000000", alpha=0.05, lw=0, label="reward band")
    if gap is not None:
        axis.axvspan(*gap, color=COLORS["full"], alpha=0.10, lw=0, label="Bloch gap")


def plot_spectra(path, f_values, curves, band, gap, title):
    import matplotlib.pyplot as plt
    figure, (axis_power, axis_il) = plt.subplots(2, 1, figsize=(9.5, 6.5), sharex=True, layout="constrained")
    for label, (power, color) in curves.items():
        axis_power.plot(f_values, 10 * np.log10(power / 1e-12), color=color, lw=1.5, label=label)
        if label != "bare plate":
            axis_il.plot(f_values, 10 * np.log10(curves["bare plate"][0] / power), color=color, lw=1.5, label=label)
    for axis in (axis_power, axis_il):
        shade_bands(axis, band, gap)
        axis.grid(True, alpha=0.3)
    axis_il.axhline(0, color="#6b6b6b", lw=0.8)
    axis_power.set_ylabel("radiated power level (dB re 1e-12 W)")
    axis_il.set_ylabel("IL = 10 log10(P_bare / P) (dB)")
    axis_il.set_xlabel("frequency (Hz)")
    axis_power.set_title(title, fontsize=10)
    axis_power.legend(fontsize=8, loc="best")
    figure.savefig(path)
    plt.close(figure)


def plot_distributions(path, records, full_metrics, gap, title):
    import matplotlib.pyplot as plt
    keys = [("il_band", "band IL, reward band (dB)")] + ([("il_gap", "band IL, Bloch gap (dB)")] if gap else [])
    figure, axes = plt.subplots(1, len(keys), figsize=(9.5, 3.6), layout="constrained", squeeze=False)
    occupation_colors = ["#eb6834", "#1baf7a", "#6250d6"]
    for axis, (key, label) in zip(axes[0], keys):
        values = [records[occupation][key] for occupation in OCCUPATIONS]
        bins = np.linspace(min(v.min() for v in values), max(max(v.max() for v in values), full_metrics[key]), 50)
        for occupation, value, color in zip(OCCUPATIONS, values, occupation_colors):
            axis.hist(value, bins=bins, histtype="step", lw=1.5, color=color, label=f"{occupation:.0%} occupied")
        axis.axvline(full_metrics[key], color=COLORS["full"], lw=1.5, ls="--", label="full lattice")
        axis.axvline(0, color="#6b6b6b", lw=0.8)
        axis.set_xlabel(label)
        axis.set_ylabel("layouts")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle(title, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def draw_sites(axis, state, color, marker="o", size=28):
    grid = site_grid(state)
    centers = (np.arange(SITES_PER_SIDE) + 0.5) * CELL_LENGTH
    occupied_x, occupied_y = np.nonzero(grid)
    axis.scatter(centers[occupied_x], centers[occupied_y], s=size, color=color, marker=marker,
                 edgecolors="white", linewidths=1.0, zorder=3)


def plot_layouts_on_field(path, field_grid, layouts, shaker, title, field_label):
    import matplotlib.pyplot as plt
    x, y, values = field_grid
    columns = 4
    rows = int(np.ceil(len(layouts) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(9.5, 2.5 * rows + 0.6), layout="constrained", squeeze=False)
    magnitude = np.abs(values) / np.abs(values).max()
    for axis in axes.ravel():
        axis.set_axis_off()
    for axis, (label, state, color) in zip(axes.ravel(), layouts):
        image = axis.pcolormesh(x, y, magnitude, cmap="Blues", vmin=0, vmax=1, shading="auto")
        draw_sites(axis, state, color)
        axis.plot(*shaker, marker="*", color="#0b0b0b", ms=9)
        axis.set_aspect("equal")
        axis.set_title(label, fontsize=8)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label=field_label)
    figure.suptitle(title, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def plot_eigenmodes(path, setup, modes, best_layouts, title):
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(modes) / 3))
    figure, axes = plt.subplots(rows, 3, figsize=(9.5, 3.0 * rows + 0.5), layout="constrained", squeeze=False)
    for axis in axes.ravel():
        axis.set_axis_off()
    union = np.clip(sum(np.asarray(state) for state in best_layouts), 0, 1)
    for axis, (frequency, mode_parent, w_to_parent) in zip(axes.ravel(), modes):
        x, y, values = field_on_grid(setup, mode_parent[w_to_parent])
        limit = np.abs(values).max()
        image = axis.pcolormesh(x, y, values / limit, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
        draw_sites(axis, union, COLORS["sparse"], size=20)
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(f"{frequency:.1f} Hz", fontsize=8)
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="w / max|w|")
    figure.suptitle(title, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def plot_comparison(path, summaries):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(3, len(summaries), figsize=(9.5, 9.0), layout="constrained", squeeze=False)
    for column, summary in enumerate(summaries):
        f_values, band, gap = summary["f_values"], summary["band"], summary["gap"]
        axis = axes[0, column]
        for label, (power, color) in summary["curves"].items():
            if label != "bare plate":
                axis.plot(f_values, 10 * np.log10(summary["curves"]["bare plate"][0] / power), color=color, lw=1.2,
                          label=label)
        shade_bands(axis, band, gap)
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.grid(True, alpha=0.3)
        axis.set_title(f"f_r = {summary['f_r']:.0f} Hz ({summary['regime']})", fontsize=9)
        axis.set_xlabel("frequency (Hz)")
        if column == 0:
            axis.set_ylabel("IL (dB)")
            axis.legend(fontsize=7, loc="lower left")
        axis = axes[1, column]
        positions = np.arange(len(OCCUPATIONS))
        for offset, key, color, name in ((-0.18, "il_band", "#6b6b6b", "reward band"),
                                         (0.18, "il_gap", COLORS["full"], "Bloch gap")):
            data = [summary["records"][occupation][key] for occupation in OCCUPATIONS]
            if np.all(np.isnan(data[0])):
                continue
            parts = axis.boxplot(data, positions=positions + offset, widths=0.3, showfliers=False, patch_artist=True)
            for box in parts["boxes"]:
                box.set(facecolor=color, alpha=0.35, edgecolor=color)
            axis.plot([], [], color=color, lw=6, alpha=0.35, label=name)
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.set_xticks(positions, [f"{occupation:.0%}" for occupation in OCCUPATIONS])
        axis.set_xlabel("occupation (2000 random layouts each)")
        axis.grid(True, alpha=0.3)
        if column == 0:
            axis.set_ylabel("band IL (dB)")
            axis.legend(fontsize=7)
        axis = axes[2, column]
        x, y, values = summary["bare_field_grid"]
        axis.pcolormesh(x, y, np.abs(values) / np.abs(values).max(), cmap="Blues", vmin=0, vmax=1, shading="auto")
        draw_sites(axis, summary["best_sparse_state"], COLORS["sparse"])
        axis.plot(*summary["shaker"], marker="*", color="#0b0b0b", ms=9)
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(f"best sparse layout ({summary['best_sparse_il']:+.1f} dB) on |w_bare| at "
                       f"{summary['dominant_hz']:.0f} Hz", fontsize=8)
    figure.suptitle("Reward-band study at three tunings (mass ratio 0.25): IL, band-IL distributions, best sparse "
                    "layout", fontsize=10)
    figure.savefig(path)
    plt.close(figure)


# --- main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("precompute", "analysis"), required=True)
    phase = parser.parse_args().phase

    setup = build_setup(100, np.array([1200.0]))
    plate_config = setup.plate_config
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    SITES_PER_SIDE, SITES_PER_SIDE))
    coincidence_hz = coincidence_frequency_hz(plate_config)
    print(f"Coincidence frequency: {coincidence_hz:.0f} Hz", flush=True)

    if phase == "precompute":
        for resonator_frequency_hz in TUNINGS_HZ:
            precompute_for_tuning(setup, site_positions, resonator_frequency_hz)
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shaker = (setup.shaker_config.x, setup.shaker_config.y)
    random_generator = np.random.default_rng(20261120)
    summaries, report = [], {"coincidence_hz": coincidence_hz, "tunings": []}
    point_loads = build_point_load_matrix(setup.domain, setup.function_space, site_positions)

    for resonator_frequency_hz in TUNINGS_HZ:
        start = time.perf_counter()
        regime = "reference" if resonator_frequency_hz == 1200.0 else (
            "below coincidence" if resonator_frequency_hz < coincidence_hz else "above coincidence")
        tag = f"fr{resonator_frequency_hz:.0f}"
        print(f"\n=== f_r = {resonator_frequency_hz:.0f} Hz ({regime}) ===", flush=True)
        precompute = precompute_for_tuning(setup, site_positions, resonator_frequency_hz)
        f_values, power_bare = precompute.f_values, precompute.radiated_power_bare
        stiffness, mass = resonator_parameters(plate_config, CELL_LENGTH, resonator_frequency_hz, MASS_RATIO)
        gap = bloch_gap_near(plate_config, resonator_frequency_hz)
        print(f"Bloch gap: {'none' if gap is None else f'{gap[0]:.1f}-{gap[1]:.1f} Hz'}", flush=True)

        full_state = np.ones(len(site_positions), dtype=int)
        power_full = radiated_power_of_layout(precompute, full_state, stiffness, mass, RESONATOR_GAMMA)
        band_lower, band_upper, reasons, clipped = choose_band(f_values, power_bare, power_full, gap,
                                                               resonator_frequency_hz)
        band = (band_lower, band_upper)
        print(f"Reward band: {band_lower:.0f}-{band_upper:.0f} Hz" + "".join(f"\n  - {r}" for r in reasons), flush=True)
        full_metrics = layout_metrics(f_values, power_bare, power_full, band, gap)

        records, states, powers = {}, {}, {}
        for occupation in OCCUPATIONS:
            layouts = (random_generator.random((LAYOUTS_PER_OCCUPATION, len(site_positions))) < occupation).astype(int)
            metric_rows, layout_powers = [], []
            for state in layouts:
                power = radiated_power_of_layout(precompute, state, stiffness, mass, RESONATOR_GAMMA)
                metric_rows.append(layout_metrics(f_values, power_bare, power, band, gap))
                layout_powers.append(power)
            records[occupation] = {key: np.array([row[key] for row in metric_rows]) for key in metric_rows[0]}
            states[occupation], powers[occupation] = layouts, np.array(layout_powers)
            r = records[occupation]
            print(f"  {occupation:.0%}: band IL median {np.median(r['il_band']):+.2f}, max {r['il_band'].max():+.2f}, "
                  f"share > 0 {np.mean(r['il_band'] > 0):.1%}"
                  + (f" | gap IL median {np.median(r['il_gap']):+.2f}, max {r['il_gap'].max():+.2f}, "
                     f"share > 0 {np.mean(r['il_gap'] > 0):.1%}" if gap else ""), flush=True)

        sparse = records[OCCUPATIONS[0]]
        order = np.argsort(sparse["il_band"])
        best_indices, worst_indices = order[-5:][::-1], order[:3]
        dense_best = int(np.argmax(records[OCCUPATIONS[-1]]["il_gap" if gap else "il_band"]))
        correlation = np.corrcoef(sparse["il_band"], sparse["dip_above_gap_db"])[0, 1]
        dominant_frequencies = [float(sparse["frequency_of_largest_gain"][i]) for i in best_indices]
        values, counts = np.unique(np.round(dominant_frequencies, 1), return_counts=True)
        dominant_hz = float(values[np.argmax(counts)])
        print(f"  sparse: corr(band IL, dip above gap) {correlation:+.2f}; best five: band IL "
              f"{[round(float(sparse['il_band'][i]), 2) for i in best_indices]}, harm "
              f"{[round(float(sparse['harm'][i]), 3) for i in best_indices]}, dip "
              f"{[round(float(sparse['dip_above_gap_db'][i]), 1) for i in best_indices]} dB, gain at "
              f"{dominant_frequencies} Hz -> f* = {dominant_hz:.1f} Hz", flush=True)

        # bare field at f*: amplitude at the occupied sites (w0_k from the precompute, normalized by the plate max)
        dominant_index = int(np.argmin(np.abs(f_values - dominant_hz)))
        bare_field = forced_w_field(setup, dominant_hz)
        bare_field_grid = field_on_grid(setup, bare_field)
        plate_max = np.abs(bare_field).max()
        site_amplitude = np.abs(precompute.bare_deflection_at_sites[dominant_index]) / plate_max

        def mean_site_amplitude(state):
            return float(site_amplitude[np.flatnonzero(state)].mean())
        best_amplitude = [mean_site_amplitude(states[OCCUPATIONS[0]][i]) for i in best_indices]
        worst_amplitude = [mean_site_amplitude(states[OCCUPATIONS[0]][i]) for i in worst_indices]
        print(f"  |w_bare(f*)| at occupied sites / plate max: best {np.round(best_amplitude, 2).tolist()}, worst "
              f"{np.round(worst_amplitude, 2).tolist()}, all sites mean {site_amplitude.mean():.2f}, "
              f"site max {site_amplitude.max():.2f}", flush=True)

        best_state = states[OCCUPATIONS[0]][best_indices[0]]
        best_field = forced_w_field(setup, dominant_hz, best_state, stiffness, mass, site_positions)
        reduction_db = 20 * np.log10(np.abs(bare_field).max() / np.abs(best_field).max())
        print(f"  forced field at f*: max |w| bare / best layout = {reduction_db:+.1f} dB", flush=True)

        modes = [mode for mode in eigenmodes_near(setup, dominant_hz) if abs(mode[0] / dominant_hz - 1) < 0.03][:6]
        mode_report = []
        for frequency, mode_parent, w_to_parent in modes:
            mode_at_sites = np.abs(point_loads.T @ mode_parent) / np.abs(mode_parent[w_to_parent]).max()
            mode_report.append(dict(frequency_hz=float(frequency),
                                    best=[float(mode_at_sites[np.flatnonzero(states[OCCUPATIONS[0]][i])].mean())
                                          for i in best_indices],
                                    worst=[float(mode_at_sites[np.flatnonzero(states[OCCUPATIONS[0]][i])].mean())
                                           for i in worst_indices],
                                    all_sites=float(mode_at_sites.mean())))
            print(f"  eigenmode {frequency:.1f} Hz: mean |phi| at sites / max, best "
                  f"{np.round(mode_report[-1]['best'], 2).tolist()}, worst {np.round(mode_report[-1]['worst'], 2).tolist()},"
                  f" all {mode_report[-1]['all_sites']:.2f}", flush=True)

        # --- plots ---
        curves = {"bare plate": (power_bare, COLORS["bare"]),
                  f"full lattice ({full_metrics['il_band']:+.1f} dB)": (power_full, COLORS["full"]),
                  f"best 10 % layout ({sparse['il_band'][best_indices[0]]:+.1f} dB)":
                      (powers[OCCUPATIONS[0]][best_indices[0]], COLORS["sparse"]),
                  f"best 90 % layout ({records[OCCUPATIONS[-1]]['il_band'][dense_best]:+.1f} dB)":
                      (powers[OCCUPATIONS[-1]][dense_best], COLORS["dense"])}
        title = f"f_r = {resonator_frequency_hz:.0f} Hz ({regime}), reward band {band_lower:.0f}-{band_upper:.0f} Hz"
        plot_spectra(OUTPUT_DIR / f"spectra_{tag}.pdf", f_values, curves, band, gap, title)
        plot_distributions(OUTPUT_DIR / f"band_il_distributions_{tag}.pdf", records, full_metrics, gap,
                           f"Band IL of 2000 random layouts per occupation, f_r = {resonator_frequency_hz:.0f} Hz")
        layout_panels = ([(f"best #{n + 1}: {sparse['il_band'][i]:+.1f} dB", states[OCCUPATIONS[0]][i], COLORS["sparse"])
                          for n, i in enumerate(best_indices)]
                         + [(f"worst #{n + 1}: {sparse['il_band'][i]:+.1f} dB", states[OCCUPATIONS[0]][i], COLORS["worst"])
                            for n, i in enumerate(worst_indices)])
        plot_layouts_on_field(OUTPUT_DIR / f"sparse_layouts_on_bare_field_{tag}.pdf", bare_field_grid, layout_panels,
                              shaker, f"Best and worst 10 % layouts on the bare forced field |w| at f* = "
                                      f"{dominant_hz:.0f} Hz (f_r = {resonator_frequency_hz:.0f} Hz; star = shaker)",
                              "|w_bare| / max")
        # bare vs best on one color scale
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
        for axis, (label, field, state) in zip(axes, [("bare plate", bare_field, None),
                                                      ("best 10 % layout", best_field, best_state)]):
            x, y, values = field_on_grid(setup, field)
            image = axis.pcolormesh(x, y, np.abs(values) / plate_max, cmap="Blues", vmin=0, vmax=1, shading="auto")
            if state is not None:
                draw_sites(axis, state, COLORS["sparse"])
            axis.plot(*shaker, marker="*", color="#0b0b0b", ms=9)
            axis.set_aspect("equal")
            axis.set_axis_off()
            axis.set_title(label, fontsize=9)
        figure.colorbar(image, ax=axes.tolist(), shrink=0.8, label="|w| / max |w_bare|")
        figure.suptitle(f"Forced deflection at f* = {dominant_hz:.0f} Hz (f_r = {resonator_frequency_hz:.0f} Hz): "
                        f"peak |w| reduced by {reduction_db:.1f} dB", fontsize=10)
        figure.savefig(OUTPUT_DIR / f"forced_field_bare_vs_best_{tag}.pdf")
        plt.close(figure)
        if modes:
            plot_eigenmodes(OUTPUT_DIR / f"eigenmodes_near_fstar_{tag}.pdf", setup, modes,
                            [states[OCCUPATIONS[0]][i] for i in best_indices],
                            f"Bare-plate eigenmodes within 3 % of f* = {dominant_hz:.0f} Hz (degenerate pairs: basis arbitrary), sites of "
                            f"the five best 10 % layouts (f_r = {resonator_frequency_hz:.0f} Hz)")

        summaries.append(dict(f_r=resonator_frequency_hz, regime=regime, f_values=f_values, band=band, gap=gap,
                              curves=curves, records=records, bare_field_grid=bare_field_grid,
                              best_sparse_state=best_state, best_sparse_il=float(sparse["il_band"][best_indices[0]]),
                              dominant_hz=dominant_hz, shaker=shaker))
        report["tunings"].append(dict(
            f_r_hz=resonator_frequency_hz, regime=regime, gap_hz=gap, band_hz=band, band_reasons=reasons,
            band_clipped=clipped, full_lattice={k: float(v) for k, v in full_metrics.items()},
            occupations={f"{o:.0%}": dict(median_band=float(np.median(records[o]["il_band"])),
                                          max_band=float(records[o]["il_band"].max()),
                                          share_positive_band=float(np.mean(records[o]["il_band"] > 0)),
                                          median_gap=float(np.nanmedian(records[o]["il_gap"])) if gap else None,
                                          max_gap=float(np.nanmax(records[o]["il_gap"])) if gap else None,
                                          share_positive_gap=float(np.mean(records[o]["il_gap"] > 0)) if gap else None)
                         for o in OCCUPATIONS},
            sparse_best=dict(band_il=[float(sparse["il_band"][i]) for i in best_indices],
                             harm=[float(sparse["harm"][i]) for i in best_indices],
                             gain=[float(sparse["gain"][i]) for i in best_indices],
                             dip_above_gap_db=[float(sparse["dip_above_gap_db"][i]) for i in best_indices],
                             resonators=[int(states[OCCUPATIONS[0]][i].sum()) for i in best_indices],
                             gain_frequency_hz=dominant_frequencies, site_amplitude=best_amplitude),
            sparse_worst=dict(band_il=[float(sparse["il_band"][i]) for i in worst_indices],
                              dip_above_gap_db=[float(sparse["dip_above_gap_db"][i]) for i in worst_indices],
                              resonators=[int(states[OCCUPATIONS[0]][i].sum()) for i in worst_indices],
                              site_amplitude=worst_amplitude),
            correlation_band_il_vs_dip=float(correlation), dominant_gain_hz=dominant_hz,
            site_amplitude_all_mean=float(site_amplitude.mean()), forced_peak_reduction_db=float(reduction_db),
            eigenmodes=mode_report, seconds=time.perf_counter() - start))

    plot_comparison(OUTPUT_DIR / "comparison_three_tunings.pdf", summaries)
    with open(OUTPUT_DIR / "summary.json", "w") as handle:
        json.dump(report, handle, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    print(f"\nPlots and summary.json in {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
