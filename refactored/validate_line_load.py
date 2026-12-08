"""Validation of the line-load excitation (line_load.py) in the compliance reward and the full FE pipeline, on the
1 x 1 m plate of main.py (free, 5 mm steel, gamma_plate 0.04, Lagrange 2, 3x3 shear, 100 x 100 elements) with the
10 x 10 resonator sites. Line load: uniform, in phase, transverse, total force 1 N (same resultant as the shaker).

Checks:
  1 total force and moment: f . (rigid translation w = 1) = F, f . (w = s along the edge) = F * edge length / 2
  2 limit: N equally spaced point forces F / N on the edge converge to the line load (deflection at the sites and
    bare radiated power, 3 frequencies, N = 10, 20, 40, 80)
  3 point shaker through the new excitation_load_vector path = cached point-shaker precompute (3 frequencies)
  4 fast path vs full FE with the line load (17 frequencies, 1000-1300 Hz): bare plate, all 100, single resonator
    near the loaded edge, two random layouts, mirror of random layout A (symmetry y -> W - y for an x edge)
Results: results/line_load_excitation/validation_<edge>.txt (also printed).

Run in fenicsx-env-complex:
  OMP_NUM_THREADS=1 MPLBACKEND=Agg python -u validate_line_load.py [--edge x=0] [--quick]
--quick: 20 x 20 mesh, 2 x 2 sites, 5 frequencies (smoke test)."""
import argparse
import time

import numpy as np
from petsc4py import PETSc

from compliance_reward import (precompute_compliance, radiated_power_of_layout, build_point_load_matrix,
                               build_radiation_interpolation, solve_many_right_hand_sides, real_times_complex)
from frequency_sweep import assemble_dynamic_operators, frequency_sweep_plate
from insertion_loss import band_insertion_loss_radiated_db
from line_load import LineLoadParameters, EDGES, build_line_load_vector, make_line_load_rhs_builder, edge_segment
from parameter_study import radiation_cache_settings
from point_coupling import compute_phi_and_dofs_for_vamm_list
from probe import mobility_at_probes
from radiation import build_radiation_points, radiated_power, radiation_resistance_matrix
from sweep_cache import CACHE_DIR, make_cache_key, get_or_compute_sweep, get_or_compute_compliance_precompute
from validate_compliance_reward import build_setup, resonator_parameters, vamm_list_from_parameters
from vamm_grid import cell_center_positions
from weak_form import define_weak_form, collapse_w_subspace

OUTPUT_DIR = CACHE_DIR / "line_load_excitation"
MASS_RATIO = 0.25
RESONATOR_FREQUENCY_HZ = 1200.0
RESONATOR_GAMMA = 0.02
VALIDATION_BAND_HZ = (1000.0, 1300.0)
LIMIT_CHECK_FREQUENCIES_HZ = (1050.0, 1150.0, 1250.0)
POINT_COUNTS = (10, 20, 40, 80)


def line_load_precompute_settings(setup, frequency_grid, site_positions, line_load):
    """Cache settings of a line-load precompute: as the point-shaker key of coincidence_layout_study, with the
    shaker replaced by the line load."""
    return dict(plate_config=setup.plate_config, excitation="line_force", line_load=line_load,
                grid=np.asarray(frequency_grid), gamma_plate=setup.gamma_plate, free_plate=True, deg=2,
                el_type="Lagrange", shear_quadrature_degree=setup.shear_quadrature_degree,
                site_positions=site_positions, **radiation_cache_settings(setup), compliance_code_version="v1")


def get_or_compute_line_load_precompute(setup, frequency_grid, site_positions, line_load, load_vector=None):
    key, blob = make_cache_key(**line_load_precompute_settings(setup, frequency_grid, site_positions, line_load))
    if load_vector is None:
        load_vector = build_line_load_vector(setup.domain, setup.function_space, setup.plate_config, line_load)
    precompute, timings = get_or_compute_compliance_precompute(
        CACHE_DIR / f"compliance_precompute_{key}.npz",
        compute=lambda: precompute_compliance(setup, frequency_grid, site_positions,
                                              excitation_load_vector=load_vector),
        settings_blob=blob)
    if timings is not None:
        print(f"  line-load precompute: {timings['total_s'] / 60:.2f} min for {timings['number_of_frequencies']} "
              f"frequencies ({timings['per_frequency_s']:.2f} s per frequency)", flush=True)
    return precompute


def fe_radiated_power_line_load(setup, frequency_grid, vamm_list, line_load, load_vector, radiation_points):
    """Full FE pipeline (frequency_sweep_plate + mobility_at_probes + radiated_power) with the line load; sweeps
    cached under their own key. Returns (P, wall time or None)."""
    settings = dict(plate_config=setup.plate_config, excitation="line_force", line_load=line_load,
                    grid=np.asarray(frequency_grid), gamma_plate=setup.gamma_plate, free_plate=True, deg=2,
                    el_type="Lagrange", shear_quadrature_degree=setup.shear_quadrature_degree, code_version="v2")
    key, blob = make_cache_key(vamm_list=vamm_list, **settings)
    kind = "bare" if vamm_list is None else "vamm"
    start = time.perf_counter()
    computed = []

    def run_sweep():
        computed.append(True)
        phi_list = dofs_list = None
        if vamm_list is not None:
            phi_list, dofs_list, _ = compute_phi_and_dofs_for_vamm_list(setup.domain, setup.function_space, vamm_list)
        return frequency_sweep_plate(
            domain=setup.domain, function_space=setup.function_space, problem=setup.problem,
            plate_config=setup.plate_config, f_start=frequency_grid[0], f_end=frequency_grid[-1],
            vamm_list=vamm_list, phi_list=phi_list, global_dofs_parent_list=dofs_list,
            frequency_grid=frequency_grid, gamma=setup.gamma_plate, free_plate=True, excitation="force",
            shaker_config=None, factorization_package="mumps",
            shear_quadrature_degree=setup.shear_quadrature_degree,
            rhs_builder=make_line_load_rhs_builder(load_vector))

    sweep = get_or_compute_sweep(CACHE_DIR / f"sweep_lineload_{kind}_{key}.npz", compute=run_sweep,
                                 settings_blob=blob)
    probes, piston_area, distances = radiation_points
    # the sweep is the response to the total force F; mobility per newton times F = velocity
    mobility = mobility_at_probes(sweep, probes, line_load.total_force)
    power = radiated_power(mobility, distances, piston_area, sweep.f_values, force_amplitude=line_load.total_force)
    return power, (time.perf_counter() - start) if computed else None


def mirror_layout(state, sites_per_side, edge):
    """Mirror of a layout across the symmetry line of the loaded edge (y -> W - y for an x edge, x -> L - x for a
    y edge); bit index i * n_y + j."""
    grid = np.asarray(state).reshape(sites_per_side, sites_per_side)
    return (grid[:, ::-1] if edge.startswith("x") else grid[::-1, :]).ravel()


def responses_at_frequencies(setup, frequencies_hz, load_columns, site_positions):
    """Per frequency: deflection at the sites (n_s, n_loads) and bare radiated power (n_loads,) for each load
    column, from one factorization of the bare K_d."""
    mass_form, _, stiffness_form = define_weak_form(setup.function_space, setup.problem,
                                                    shear_quadrature_degree=setup.shear_quadrature_degree)
    stiffness_plate, mass_plate = assemble_dynamic_operators(a=stiffness_form, m=mass_form, bcs=[],
                                                             domain=setup.domain, gamma=setup.gamma_plate)
    site_loads = build_point_load_matrix(setup.domain, setup.function_space, site_positions)
    interpolation, piston_area, distances = build_radiation_interpolation(setup.domain, setup.function_space,
                                                                          setup.plate_config)
    results = []
    for frequency in frequencies_hz:
        omega = 2 * np.pi * frequency
        dynamic_stiffness = stiffness_plate.copy()
        dynamic_stiffness.axpy(-omega ** 2, mass_plate, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        solutions = solve_many_right_hand_sides(dynamic_stiffness, load_columns)
        dynamic_stiffness.destroy()
        velocities = 1j * omega * (interpolation @ solutions)
        resistance = radiation_resistance_matrix(distances, piston_area, omega)
        power = np.real(np.sum(velocities.conj() * real_times_complex(resistance, velocities), axis=0))
        results.append((site_loads.T @ solutions, power))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--edge", default="x=0", choices=EDGES)
    parser.add_argument("--quick", action="store_true")
    arguments = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = []

    def report(text):
        print(text, flush=True)
        lines.append(text)

    elements_per_side, sites_per_side = (20, 2) if arguments.quick else (100, 10)
    number_of_frequencies = 5 if arguments.quick else 17
    validation_grid = np.linspace(*VALIDATION_BAND_HZ, number_of_frequencies)
    line_load = LineLoadParameters(edge=arguments.edge, total_force=1.0)

    # --- 0 setup ---
    start = time.perf_counter()
    setup = build_setup(elements_per_side, validation_grid)
    plate_config = setup.plate_config
    cell_length = plate_config.length / sites_per_side
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    sites_per_side, sites_per_side))
    number_of_sites = len(site_positions)
    load_vector = build_line_load_vector(setup.domain, setup.function_space, plate_config, line_load)
    report(f"Line load on edge {line_load.edge}, total force {line_load.total_force} N, mesh {elements_per_side}^2, "
           f"{number_of_sites} sites; setup {time.perf_counter() - start:.1f} s")

    # --- 1 total force and moment ---
    function_space_w, w_to_parent = collapse_w_subspace(setup.function_space)
    w_to_parent = np.asarray(w_to_parent)
    w_coordinates = function_space_w.tabulate_dof_coordinates()[:, :2]
    (x0, y0), (x1, y1), edge_length = edge_segment(plate_config, line_load.edge)
    # coordinate along the edge direction (y for an x edge, x for a y edge), extended to the whole plate
    arc_length = w_coordinates[:, 1] - y0 if line_load.edge.startswith("x") else w_coordinates[:, 0] - x0
    rigid_translation = np.zeros(len(load_vector))
    rigid_translation[w_to_parent] = 1.0
    linear_along_edge = np.zeros(len(load_vector))
    linear_along_edge[w_to_parent] = arc_length
    total_force = (load_vector @ rigid_translation).real
    first_moment = (load_vector @ linear_along_edge).real
    theta_share = np.abs(np.delete(load_vector, w_to_parent)).max() if len(load_vector) > len(w_to_parent) else 0.0
    report(f"[1] total force {total_force:.15f} N (error {abs(total_force - line_load.total_force):.1e}); first moment "
           f"{first_moment:.15f} N m, expected {line_load.total_force * edge_length / 2:.15f} "
           f"(error {abs(first_moment - line_load.total_force * edge_length / 2):.1e}); largest theta entry "
           f"{theta_share:.1e}; imaginary part {np.abs(load_vector.imag).max():.1e}")
    check_1 = (abs(total_force - line_load.total_force) < 1e-12
               and abs(first_moment - line_load.total_force * edge_length / 2) < 1e-12 and theta_share == 0.0)

    # --- 2 limit: N point forces -> line load ---
    start = time.perf_counter()
    columns = [load_vector.reshape(-1, 1)]
    for count in POINT_COUNTS:
        fractions = (np.arange(count) + 0.5) / count
        positions = [(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s) for s in fractions]
        point_loads = build_point_load_matrix(setup.domain, setup.function_space, positions,
                                              amplitudes=[line_load.total_force / count] * count)
        columns.append(np.asarray(point_loads.sum(axis=1)).reshape(-1, 1))
    load_columns = np.hstack(columns).astype(complex)
    limit_results = responses_at_frequencies(setup, LIMIT_CHECK_FREQUENCIES_HZ, load_columns, site_positions)
    report(f"[2] N point forces vs line load ({time.perf_counter() - start:.1f} s): relative error of the "
           f"deflection at the sites | bare radiated power difference (dB)")
    errors_by_count = np.zeros((len(LIMIT_CHECK_FREQUENCIES_HZ), len(POINT_COUNTS)))
    for row, (frequency, (at_sites, power)) in enumerate(zip(LIMIT_CHECK_FREQUENCIES_HZ, limit_results)):
        reference = at_sites[:, 0]
        parts = []
        for column, count in enumerate(POINT_COUNTS):
            error = np.linalg.norm(at_sites[:, column + 1] - reference) / np.linalg.norm(reference)
            errors_by_count[row, column] = error
            parts.append(f"N={count}: {error:.2e} | {10 * np.log10(power[column + 1] / power[0]):+.4f}")
        report(f"    {frequency:.0f} Hz: " + ";  ".join(parts))
    orders = np.log(errors_by_count[:, :-1] / errors_by_count[:, 1:]) / np.log(2)
    report(f"    observed order per halving of the spacing: {np.round(orders, 2).tolist()}")
    check_2 = bool(np.all(np.diff(errors_by_count, axis=1) < 0)) and errors_by_count[:, -1].max() < 1e-2

    # --- 3 point shaker through the new path = cached precompute ---
    check_3 = True
    if not arguments.quick:
        from coincidence_layout_study import precompute_for_tuning
        start = time.perf_counter()
        cached = precompute_for_tuning(setup, site_positions, RESONATOR_FREQUENCY_HZ)
        indices = [int(np.argmin(np.abs(cached.f_values - f))) for f in LIMIT_CHECK_FREQUENCIES_HZ]
        shaker_vector = build_point_load_matrix(setup.domain, setup.function_space,
                                                [(setup.shaker_config.x, setup.shaker_config.y)],
                                                amplitudes=[setup.shaker_config.force_amplitude]).toarray().ravel()
        new_path, _ = precompute_compliance(setup, cached.f_values[indices], site_positions, verbose=False,
                                            excitation_load_vector=shaker_vector)
        differences = {}
        for name in ("radiated_power_bare", "bare_deflection_at_sites", "radiation_cross_term", "compliance_matrix",
                     "radiation_coupling_matrix"):
            old, new = np.asarray(getattr(cached, name))[indices], np.asarray(getattr(new_path, name))
            differences[name] = float(np.max(np.abs(new - old)) / np.max(np.abs(old)))
        report(f"[3] point shaker via excitation_load_vector vs cached precompute at "
               f"{np.round(cached.f_values[indices], 1).tolist()} Hz ({time.perf_counter() - start:.1f} s): max rel. "
               f"differences " + ", ".join(f"{k} {v:.1e}" for k, v in differences.items()))
        check_3 = max(differences.values()) < 1e-10

    # --- 4 fast path vs full FE with the line load ---
    start = time.perf_counter()
    precompute = get_or_compute_line_load_precompute(setup, validation_grid, site_positions, line_load, load_vector)
    report(f"[4] line-load precompute ready ({time.perf_counter() - start:.1f} s incl. cache)")
    stiffness, mass = resonator_parameters(plate_config, cell_length, RESONATOR_FREQUENCY_HZ, MASS_RATIO)
    random_generator = np.random.default_rng(20261124)
    random_a = random_generator.integers(0, 2, number_of_sites)
    random_b = random_generator.integers(0, 2, number_of_sites)
    single = np.zeros(number_of_sites, dtype=int)
    near_edge_site = int(np.argmin(np.hypot(site_positions[:, 0] - (x0 + x1) / 2,
                                            site_positions[:, 1] - (y0 + y1) / 2)))   # next to the edge midpoint
    single[near_edge_site] = 1
    cases = [("all 100", np.ones(number_of_sites, dtype=int)),
             (f"single site {near_edge_site} ({site_positions[near_edge_site][0]:.2f}, {site_positions[near_edge_site][1]:.2f}) m", single),
             ("random A", random_a), ("random B", random_b),
             ("mirror of A", mirror_layout(random_a, sites_per_side, line_load.edge))]

    radiation_points = build_radiation_points(setup.domain, setup.function_space, plate_config)
    power_bare_fe, wall_time = fe_radiated_power_line_load(setup, validation_grid, None, line_load, load_vector,
                                                           radiation_points)
    bare_error = np.max(np.abs(precompute.radiated_power_bare / power_bare_fe - 1))
    empty_power = radiated_power_of_layout(precompute, np.zeros(number_of_sites, dtype=int), stiffness, mass,
                                           RESONATOR_GAMMA)
    empty_il = band_insertion_loss_radiated_db(validation_grid, precompute.radiated_power_bare, empty_power,
                                               *VALIDATION_BAND_HZ)
    report(f"    bare: precompute P_bare vs FE max rel. error {bare_error:.1e}; empty layout band IL {empty_il:.1e} dB"
           + (f"; FE {wall_time / 60:.1f} min" if wall_time else " (FE cached)"))
    worst_relative, worst_il = bare_error, abs(empty_il)
    fast_band_il = {}
    for label, state in cases:
        power_fast = radiated_power_of_layout(precompute, state, stiffness, mass, RESONATOR_GAMMA)
        vamm_list = vamm_list_from_parameters(state, site_positions, stiffness, mass, RESONATOR_GAMMA)
        power_fe, wall_time = fe_radiated_power_line_load(setup, validation_grid, vamm_list, line_load, load_vector,
                                                          radiation_points)
        relative = np.max(np.abs(power_fast / power_fe - 1))
        il_fast = band_insertion_loss_radiated_db(validation_grid, precompute.radiated_power_bare, power_fast,
                                                  *VALIDATION_BAND_HZ)
        il_fe = band_insertion_loss_radiated_db(validation_grid, power_bare_fe, power_fe, *VALIDATION_BAND_HZ)
        fast_band_il[label] = il_fast
        worst_relative, worst_il = max(worst_relative, relative), max(worst_il, abs(il_fast - il_fe))
        report(f"    {label} ({int(state.sum())} resonators): max rel. error of P {relative:.1e}, band IL fast "
               f"{il_fast:+.4f} dB, FE {il_fe:+.4f} dB, difference {il_fast - il_fe:.1e} dB"
               + (f"; FE {wall_time / 60:.1f} min" if wall_time else " (FE cached)"))
    mirror_difference = abs(fast_band_il["random A"] - fast_band_il["mirror of A"])
    report(f"    mirror symmetry: band IL of A vs its mirror differs by {mirror_difference:.1e} dB; step 4 took "
           f"{(time.perf_counter() - start) / 60:.1f} min")
    check_4 = worst_relative < 1e-9 and worst_il < 1e-9 and mirror_difference < 1e-8

    verdicts = dict(total_force=check_1, limit=check_2, point_path=check_3, fast_vs_fe=check_4)
    report("VERDICT: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in verdicts.items()))
    if not arguments.quick:
        edge_tag = line_load.edge.replace("=", "")
        (OUTPUT_DIR / f"validation_{edge_tag}.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
