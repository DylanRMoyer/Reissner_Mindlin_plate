"""Layout study of the AP2 reward with a line-load excitation, side by side with the point shaker.
f_r = 1.2 kHz, mass ratio 0.25, gamma_r 0.02, reward band 1000-1300 Hz (the frequency points of the cached 1.2 kHz
point-shaker precompute of coincidence_layout_study.py that lie in the band; the line-load precompute uses the same
points). Line load: uniform, in phase, transverse, total force 1 N on one edge (line_load.py, default x = 0).

Per excitation: full lattice; the same 2000 random layouts at 10 / 50 / 90 % occupation (band IL on the reward band
and on the Bloch gap 1031.4-1195.3 Hz); best and worst sparse layouts; band IL of every single-resonator layout (map
over the 100 sites, to see where the drive-point effect moves); bare forced field at the dominant gain frequency.
Outputs in results/line_load_excitation/: comparison_point_vs_line.pdf (style of comparison_three_tunings.pdf),
spectra_*.pdf, band_il_distributions_*.pdf, single_resonator_il_map.pdf, summary.json.

Run in fenicsx-env-complex:
  MPLBACKEND=Agg python -u line_load_layout_study.py --phase precompute [--edge x=0]
  OMP_NUM_THREADS=1 MPLBACKEND=Agg python -u line_load_layout_study.py --phase analysis [--edge x=0]
"""
import argparse
import json
import time

import numpy as np

from coincidence_layout_study import (precompute_for_tuning, bloch_gap_near, layout_metrics, field_on_grid,
                                      forced_w_field, draw_sites, shade_bands, plot_spectra, plot_distributions,
                                      COLORS, OCCUPATIONS, LAYOUTS_PER_OCCUPATION, SITES_PER_SIDE, CELL_LENGTH,
                                      MASS_RATIO, RESONATOR_GAMMA)
from compliance_reward import radiated_power_of_layout, restrict_to_frequencies
from frequency_sweep import frequency_sweep_plate
from insertion_loss import band_insertion_loss_radiated_db
from line_load import LineLoadParameters, EDGES, build_line_load_vector, make_line_load_rhs_builder, edge_segment
from validate_compliance_reward import build_setup, resonator_parameters
from validate_line_load import OUTPUT_DIR, get_or_compute_line_load_precompute
from vamm_grid import cell_center_positions

RESONATOR_FREQUENCY_HZ = 1200.0
BAND_HZ = (1000.0, 1300.0)


def point_and_line_precomputes(setup, site_positions, line_load, load_vector=None):
    """Point-shaker precompute restricted to the band (cached, from coincidence_layout_study) and the line-load
    precompute on the same frequency points (cached after the first run)."""
    point_full = precompute_for_tuning(setup, site_positions, RESONATOR_FREQUENCY_HZ)
    in_band = np.flatnonzero((point_full.f_values >= BAND_HZ[0]) & (point_full.f_values <= BAND_HZ[1]))
    point = restrict_to_frequencies(point_full, in_band)
    line = get_or_compute_line_load_precompute(setup, point.f_values, site_positions, line_load, load_vector)
    return point, line


def forced_bare_field_line_load(setup, frequency_hz, load_vector):
    sweep = frequency_sweep_plate(
        domain=setup.domain, function_space=setup.function_space, problem=setup.problem,
        plate_config=setup.plate_config, f_start=frequency_hz, f_end=frequency_hz, frequency_grid=[frequency_hz],
        gamma=setup.gamma_plate, free_plate=True, excitation="force", shaker_config=None,
        factorization_package="mumps", shear_quadrature_degree=setup.shear_quadrature_degree,
        rhs_builder=make_line_load_rhs_builder(load_vector))
    return sweep.w_field[0]


def draw_excitation(axis, excitation):
    if excitation["kind"] == "point":
        axis.plot(*excitation["position"], marker="*", color="#0b0b0b", ms=9)
    else:
        (x0, y0), (x1, y1) = excitation["segment"]
        axis.plot([x0, x1], [y0, y1], color="#0b0b0b", lw=4, solid_capstyle="butt")


def plot_comparison(path, summaries, title):
    """Same layout as coincidence_layout_study.plot_comparison: IL spectra, band-IL boxes, best sparse layout on
    the bare field; one column per excitation."""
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
        axis.set_title(summary["name"], fontsize=9)
        axis.set_xlabel("frequency (Hz)")
        axis.legend(fontsize=7, loc="lower left")
        if column == 0:
            axis.set_ylabel("IL (dB)")
        axis = axes[1, column]
        positions = np.arange(len(OCCUPATIONS))
        for offset, key, color, name in ((-0.18, "il_band", "#6b6b6b", "reward band"),
                                         (0.18, "il_gap", COLORS["full"], "Bloch gap")):
            data = [summary["records"][occupation][key] for occupation in OCCUPATIONS]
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
        draw_excitation(axis, summary["excitation"])
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(f"best sparse layout ({summary['best_sparse_il']:+.1f} dB) on |w_bare| at "
                       f"{summary['dominant_hz']:.0f} Hz", fontsize=8)
    figure.suptitle(title, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def plot_single_resonator_maps(path, maps, excitations, title):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(maps), figsize=(9.5, 4.3), layout="constrained", squeeze=False)
    limit = max(np.abs(values).max() for values in maps.values())
    edges = np.arange(SITES_PER_SIDE + 1) * CELL_LENGTH
    for axis, (name, values), excitation in zip(axes[0], maps.items(), excitations):
        image = axis.pcolormesh(edges, edges, np.asarray(values).reshape(SITES_PER_SIDE, SITES_PER_SIDE).T,
                                cmap="RdBu_r", vmin=-limit, vmax=limit)
        draw_excitation(axis, excitation)
        best = int(np.argmax(values))
        axis.set_title(f"{name}: best site {best} ({values[best]:+.2f} dB)", fontsize=9)
        axis.set_aspect("equal")
        axis.set_xlabel("x (m)")
        axis.set_ylabel("y (m)")
    figure.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="band IL of one resonator (dB)")
    figure.suptitle(title, fontsize=10)
    figure.savefig(path)
    plt.close(figure)


def analyse_excitation(name, tag, precompute, layouts_by_occupation, stiffness, mass, gap, bare_field_function,
                       excitation):
    start = time.perf_counter()
    f_values, power_bare = precompute.f_values, precompute.radiated_power_bare
    band = (float(f_values[0]), float(f_values[-1]))
    number_of_sites = precompute.site_positions.shape[0]
    print(f"\n=== {name} ===", flush=True)
    power_full = radiated_power_of_layout(precompute, np.ones(number_of_sites, dtype=int), stiffness, mass,
                                          RESONATOR_GAMMA)
    full_metrics = layout_metrics(f_values, power_bare, power_full, band, gap)
    print(f"  full lattice: band IL {full_metrics['il_band']:+.2f} dB, gap IL {full_metrics['il_gap']:+.2f} dB",
          flush=True)

    records, powers = {}, {}
    for occupation in OCCUPATIONS:
        rows, layout_powers = [], []
        for state in layouts_by_occupation[occupation]:
            power = radiated_power_of_layout(precompute, state, stiffness, mass, RESONATOR_GAMMA)
            rows.append(layout_metrics(f_values, power_bare, power, band, gap))
            layout_powers.append(power)
        records[occupation] = {key: np.array([row[key] for row in rows]) for key in rows[0]}
        powers[occupation] = np.array(layout_powers)
        r = records[occupation]
        print(f"  {occupation:.0%}: band IL median {np.median(r['il_band']):+.2f}, max {r['il_band'].max():+.2f}, "
              f"share > 0 {np.mean(r['il_band'] > 0):.1%} | gap IL median {np.median(r['il_gap']):+.2f}, max "
              f"{r['il_gap'].max():+.2f}, share > 0 {np.mean(r['il_gap'] > 0):.1%}", flush=True)

    single_site_il = np.array([band_insertion_loss_radiated_db(
        f_values, power_bare, radiated_power_of_layout(precompute, np.eye(number_of_sites, dtype=int)[site],
                                                       stiffness, mass, RESONATOR_GAMMA), *band)
        for site in range(number_of_sites)])

    sparse_layouts = layouts_by_occupation[OCCUPATIONS[0]]
    sparse = records[OCCUPATIONS[0]]
    order = np.argsort(sparse["il_band"])
    best_indices, worst_indices = order[-5:][::-1], order[:3]
    top_share = order[-len(order) // 100:]          # best 1 % of the sparse layouts
    site_counts = sparse_layouts[top_share].sum(axis=0)
    expected_count = OCCUPATIONS[0] * len(top_share)
    frequent_sites = [(int(site), int(site_counts[site])) for site in np.argsort(site_counts)[::-1][:5]]
    dense_best = int(np.argmax(records[OCCUPATIONS[-1]]["il_gap"]))
    dominant_frequencies = [float(sparse["frequency_of_largest_gain"][i]) for i in best_indices]
    values, counts = np.unique(np.round(dominant_frequencies, 1), return_counts=True)
    dominant_hz = float(values[np.argmax(counts)])
    print(f"  sparse best five: band IL {[round(float(sparse['il_band'][i]), 2) for i in best_indices]}, "
          f"gain at {dominant_frequencies} Hz; worst three {[round(float(sparse['il_band'][i]), 2) for i in worst_indices]}",
          flush=True)
    print(f"  sites most often in the best 1 % ({len(top_share)}) of sparse layouts (site, count; "
          f"{expected_count:.0f} expected by chance): {frequent_sites}", flush=True)
    best_site = int(np.argmax(single_site_il))
    print(f"  single resonator: best site {best_site} {tuple(np.round(precompute.site_positions[best_site], 2))} "
          f"{single_site_il[best_site]:+.2f} dB, worst {single_site_il.min():+.2f} dB, median "
          f"{np.median(single_site_il):+.2f} dB", flush=True)

    bare_field_grid = field_on_grid_cached(bare_field_function(dominant_hz))
    curves = {"bare plate": (power_bare, COLORS["bare"]),
              f"full lattice ({full_metrics['il_band']:+.1f} dB)": (power_full, COLORS["full"]),
              f"best 10 % layout ({sparse['il_band'][best_indices[0]]:+.1f} dB)":
                  (powers[OCCUPATIONS[0]][best_indices[0]], COLORS["sparse"]),
              f"best 90 % layout ({records[OCCUPATIONS[-1]]['il_band'][dense_best]:+.1f} dB)":
                  (powers[OCCUPATIONS[-1]][dense_best], COLORS["dense"])}
    plot_spectra(OUTPUT_DIR / f"spectra_{tag}.pdf", f_values, curves, band, gap,
                 f"{name}, f_r = {RESONATOR_FREQUENCY_HZ:.0f} Hz, reward band {band[0]:.0f}-{band[1]:.0f} Hz")
    plot_distributions(OUTPUT_DIR / f"band_il_distributions_{tag}.pdf", records, full_metrics, gap,
                       f"Band IL of 2000 random layouts per occupation, {name}")

    summary = dict(name=name, f_values=f_values, band=band, gap=gap, curves=curves, records=records,
                   bare_field_grid=bare_field_grid, best_sparse_state=sparse_layouts[best_indices[0]],
                   best_sparse_il=float(sparse["il_band"][best_indices[0]]), dominant_hz=dominant_hz,
                   excitation=excitation)
    report = dict(
        name=name, band_hz=band, gap_hz=gap, number_of_frequencies=len(f_values),
        full_lattice={k: float(v) for k, v in full_metrics.items()},
        occupations={f"{o:.0%}": dict(median_band=float(np.median(records[o]["il_band"])),
                                      max_band=float(records[o]["il_band"].max()),
                                      share_positive_band=float(np.mean(records[o]["il_band"] > 0)),
                                      median_gap=float(np.median(records[o]["il_gap"])),
                                      max_gap=float(records[o]["il_gap"].max()),
                                      share_positive_gap=float(np.mean(records[o]["il_gap"] > 0)))
                     for o in OCCUPATIONS},
        sparse_best=dict(band_il=[float(sparse["il_band"][i]) for i in best_indices],
                         resonators=[int(sparse_layouts[i].sum()) for i in best_indices],
                         gain_frequency_hz=dominant_frequencies),
        sparse_worst=dict(band_il=[float(sparse["il_band"][i]) for i in worst_indices]),
        sites_in_best_percent=dict(counts=frequent_sites, expected_by_chance=expected_count),
        single_resonator_band_il=single_site_il.tolist(), dominant_gain_hz=dominant_hz,
        seconds=time.perf_counter() - start)
    return summary, report, records, single_site_il


_FIELD_SETUP = {}


def field_on_grid_cached(w_values):
    return field_on_grid(_FIELD_SETUP["setup"], w_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("precompute", "analysis"), required=True)
    parser.add_argument("--edge", default="x=0", choices=EDGES)
    arguments = parser.parse_args()
    line_load = LineLoadParameters(edge=arguments.edge, total_force=1.0)
    edge_tag = line_load.edge.replace("=", "")

    setup = build_setup(100, np.array([RESONATOR_FREQUENCY_HZ]))
    _FIELD_SETUP["setup"] = setup
    plate_config = setup.plate_config
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    SITES_PER_SIDE, SITES_PER_SIDE))
    load_vector = build_line_load_vector(setup.domain, setup.function_space, plate_config, line_load)
    start = time.perf_counter()
    point, line = point_and_line_precomputes(setup, site_positions, line_load, load_vector)
    print(f"Band grid: {len(point.f_values)} points, {point.f_values[0]:.1f}-{point.f_values[-1]:.1f} Hz; "
          f"precomputes ready after {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    if arguments.phase == "precompute":
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stiffness, mass = resonator_parameters(plate_config, CELL_LENGTH, RESONATOR_FREQUENCY_HZ, MASS_RATIO)
    gap = bloch_gap_near(plate_config, RESONATOR_FREQUENCY_HZ)
    print(f"Bloch gap: {gap[0]:.1f}-{gap[1]:.1f} Hz", flush=True)
    random_generator = np.random.default_rng(20261124)
    layouts_by_occupation = {occupation: (random_generator.random((LAYOUTS_PER_OCCUPATION, len(site_positions)))
                                          < occupation).astype(int) for occupation in OCCUPATIONS}

    start_edge, end_edge, _ = edge_segment(plate_config, line_load.edge)
    point_excitation = dict(kind="point", position=(setup.shaker_config.x, setup.shaker_config.y))
    line_excitation = dict(kind="line", segment=(start_edge, end_edge))
    point_name = (f"point shaker at ({setup.shaker_config.x:.2f}, {setup.shaker_config.y:.2f}) m")
    line_name = f"line force on edge {line_load.edge} (uniform, in phase)"
    point_summary, point_report, point_records, point_map = analyse_excitation(
        point_name, "point", point, layouts_by_occupation, stiffness, mass, gap,
        lambda frequency: forced_w_field(setup, frequency), point_excitation)
    line_summary, line_report, line_records, line_map = analyse_excitation(
        line_name, f"line_{edge_tag}", line, layouts_by_occupation, stiffness, mass, gap,
        lambda frequency: forced_bare_field_line_load(setup, frequency, load_vector), line_excitation)

    correlations = {f"{o:.0%}": dict(band=float(np.corrcoef(point_records[o]["il_band"], line_records[o]["il_band"])[0, 1]),
                                     gap=float(np.corrcoef(point_records[o]["il_gap"], line_records[o]["il_gap"])[0, 1]))
                    for o in OCCUPATIONS}
    print(f"\nCorrelation of the band IL, point vs line, same layouts: {correlations}", flush=True)

    plot_comparison(OUTPUT_DIR / f"comparison_point_vs_line_{edge_tag}.pdf", [point_summary, line_summary],
                    f"Point shaker vs line force (f_r = {RESONATOR_FREQUENCY_HZ:.0f} Hz, mass ratio {MASS_RATIO}): IL, "
                    f"band-IL distributions, best sparse layout")
    plot_single_resonator_maps(OUTPUT_DIR / f"single_resonator_il_map_{edge_tag}.pdf",
                               {"point shaker": point_map, f"line force {line_load.edge}": line_map},
                               [point_excitation, line_excitation],
                               f"Band IL ({point.f_values[0]:.0f}-{point.f_values[-1]:.0f} Hz) of a single resonator "
                               f"per site, f_r = {RESONATOR_FREQUENCY_HZ:.0f} Hz")
    with open(OUTPUT_DIR / f"summary_{edge_tag}.json", "w") as handle:
        json.dump(dict(point=point_report, line=line_report, correlation_point_vs_line=correlations,
                       line_load=dict(edge=line_load.edge, total_force=line_load.total_force)), handle, indent=2,
                  default=lambda value: value.item() if hasattr(value, "item") else str(value))
    print(f"\nPlots and summary in {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
