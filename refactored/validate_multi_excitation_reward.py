"""Validation of multi_excitation_reward.py and band_reward.py (AP2 steps 1 + 2) before the landscape study.

Gates (each prints PASS/FAIL; exit code 1 if any fails):
  V1 single-shaker consistency: the shaker column of the multi-excitation precompute equals the old
     compliance_reward precompute (P_bare, w0, r, C, Q) and the old fast path, <= 1e-10 relative
  V2 fast path vs full FE (shaker and one random drive point; bare + 4 layouts incl. per-resonator tuning):
     radiated power and drive-point input power, max relative error <= 1e-8
  V3 energy balance P_in = plate + resonator dissipation, all layouts, 3 drive points, resonator and rigid
     variants, <= 1e-8 relative
  V4 rigid-mass limit: resonators tuned to 1e5 / 1e6 Hz approach the rigid twin, deviation ~ f_r^-2
     (ratio of the two deviations 50 ... 200) and <= 1e-3 relative at 1e6 Hz
  V5 2 x 2 identities <= 1e-10 dB on coarse bands; empty layout gives IL = 0 and J = 0 exactly
  V6 mesh check at the top of the grid (5000 Hz band, 100 vs 140 elements per side): bare band energy and full-
     lattice band IL (f_r 3 kHz) differ by <= 0.5 dB
Validation grid: 24 geometric points 446.7-5623.4 Hz (cheap; the band rules need the production grid).

Run in fenicsx-env-complex:
  OMP_NUM_THREADS=1 MPLBACKEND=Agg python -u validate_multi_excitation_reward.py [--skip-mesh-check]"""
import argparse
import dataclasses
import json
import sys
import time

import numpy as np

from band_conventions import band_edges_hz, band_weight_matrix, geometric_grid, band_weight_vector
from band_reward import insertion_loss_decomposition, summarize_layout, band_energies
from compliance_reward import precompute_compliance, radiated_power_of_layout, CompliancePrecompute
from frequency_sweep import frequency_sweep_plate
from multi_excitation_reward import precompute_multi_excitation, evaluate_layout
from parameter_study import sweep_cache_settings
from point_coupling import compute_phi_and_dofs_for_vamm_list
from probe import make_probe, mobility_at_probes
from radiation import build_radiation_points, radiated_power
from shaker_force import ShakerParameters
from sweep_cache import CACHE_DIR, make_cache_key, get_or_compute_sweep
from validate_compliance_reward import build_setup, resonator_parameters, vamm_list_from_parameters
from vamm_grid import cell_center_positions

OUTPUT_DIR = CACHE_DIR / "reward_landscape" / "validation"
CELL_LENGTH = 0.1
MASS_RATIO = 0.25
RESONATOR_GAMMA = 0.02
RANDOM_DRIVE_POINTS = [(0.6183, 0.2741), (0.4527, 0.8531)]


def fe_powers(setup, frequency_grid, drive_point, vamm_list, radiation_points, cache_tag):
    """Full FE sweep with a unit force at drive_point: radiated power and input power 1/2 Re(i omega w_e)."""
    shaker = ShakerParameters(x=float(drive_point[0]), y=float(drive_point[1]), force_amplitude=1.0)
    setup_here = dataclasses.replace(setup, shaker_config=shaker)
    key, blob = make_cache_key(vamm_list=vamm_list, purpose="validate_multi_excitation",
                               **sweep_cache_settings(setup_here, frequency_grid))

    def run_sweep():
        phi_list = dofs_list = None
        if vamm_list is not None:
            phi_list, dofs_list, _ = compute_phi_and_dofs_for_vamm_list(setup.domain, setup.function_space, vamm_list)
        return frequency_sweep_plate(
            domain=setup.domain, function_space=setup.function_space, problem=setup.problem,
            plate_config=setup.plate_config, f_start=frequency_grid[0], f_end=frequency_grid[-1],
            vamm_list=vamm_list, phi_list=phi_list, global_dofs_parent_list=dofs_list,
            frequency_grid=frequency_grid, gamma=setup.gamma_plate, free_plate=True, excitation="force",
            shaker_config=shaker, factorization_package="mumps",
            shear_quadrature_degree=setup.shear_quadrature_degree)

    sweep = get_or_compute_sweep(OUTPUT_DIR / f"sweep_{cache_tag}_{key}.npz", compute=run_sweep, settings_blob=blob)
    probes, piston_area, distances = radiation_points
    power = radiated_power(mobility_at_probes(sweep, probes, 1.0), distances, piston_area, sweep.f_values, 1.0)
    drive_probe = make_probe(setup.domain, setup.function_space, float(drive_point[0]), float(drive_point[1]))
    drive_deflection = sweep.w_field[:, drive_probe.local_to_global_w] @ drive_probe.phi
    input_power = -0.5 * 2 * np.pi * sweep.f_values * drive_deflection.imag
    return power, input_power


def relative_error(approximate, reference):
    return float(np.max(np.abs(approximate - reference) / np.abs(reference)))


def mesh_check(report, gates):
    """V6: bare band energy and full-lattice band IL in the 5000 Hz band on 100 and 140 elements per side."""
    low, high = band_edges_hz(7)
    grid = geometric_grid(low / 1.008, high * 1.008, ratio=1.008)
    weights = band_weight_vector(grid, low, high)
    values = {}
    for elements in (100, 140):
        setup = build_setup(elements, grid)
        sites = np.array(cell_center_positions(1.0, 1.0, 10, 10))
        stiffness, mass = resonator_parameters(setup.plate_config, CELL_LENGTH, 3000.0, MASS_RATIO)
        vamm_list = vamm_list_from_parameters(np.ones(100, dtype=int), sites, stiffness, mass, RESONATOR_GAMMA)
        radiation_points = build_radiation_points(setup.domain, setup.function_space, setup.plate_config)
        shaker = (setup.shaker_config.x, setup.shaker_config.y)
        start = time.perf_counter()
        bare, _ = fe_powers(setup, grid, shaker, None, radiation_points, f"mesh{elements}_bare")
        full, _ = fe_powers(setup, grid, shaker, vamm_list, radiation_points, f"mesh{elements}_full3k")
        values[elements] = (weights @ bare, weights @ full)
        print(f"  mesh {elements}: {time.perf_counter() - start:.0f} s", flush=True)
    bare_difference = 10 * np.log10(values[140][0] / values[100][0])
    il = {elements: 10 * np.log10(values[elements][0] / values[elements][1]) for elements in values}
    il_difference = il[140] - il[100]
    passed = abs(bare_difference) <= 0.5 and abs(il_difference) <= 0.5
    report["V6"] = dict(bare_band_energy_difference_db=float(bare_difference), il_100=float(il[100]),
                        il_140=float(il[140]), il_difference_db=float(il_difference), passed=passed)
    gates["V6 mesh check 5000 Hz band"] = passed
    print(f"[V6] 5000 Hz band: bare E 140 vs 100 elements {bare_difference:+.3f} dB; full lattice (3 kHz) IL "
          f"{il[100]:+.3f} / {il[140]:+.3f} dB (diff {il_difference:+.3f}) -> {'PASS' if passed else 'FAIL'}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-mesh-check", action="store_true")
    parser.add_argument("--gamma-plate", type=float, default=None,
                        help="plate loss factor (default: build_setup's 0.04); e.g. 0.005 for the low-eta study")
    parser.add_argument("--output-dir", default=None, help="results folder (default: reward_landscape/validation)")
    arguments = parser.parse_args()
    global OUTPUT_DIR
    if arguments.output_dir is not None:
        from pathlib import Path
        OUTPUT_DIR = Path(arguments.output_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report, gates = {}, {}

    grid = np.geomspace(band_edges_hz(-3)[0], band_edges_hz(7)[1], 24)
    setup = build_setup(100, grid)
    if arguments.gamma_plate is not None:
        setup = dataclasses.replace(setup, gamma_plate=arguments.gamma_plate)
    print(f"plate loss factor {setup.gamma_plate}", flush=True)
    plate = setup.plate_config
    sites = np.array(cell_center_positions(plate.length, plate.width, 10, 10))
    shaker = (setup.shaker_config.x, setup.shaker_config.y)
    drive_points = np.array([shaker] + RANDOM_DRIVE_POINTS)
    print(f"Validation grid: {len(grid)} points {grid[0]:.1f}-{grid[-1]:.1f} Hz; drive points {drive_points.tolist()}",
          flush=True)

    start = time.perf_counter()
    multi, timings = precompute_multi_excitation(setup, grid, sites, drive_points, include_dissipation=True,
                                                 verbose=False)
    print(f"Multi-excitation precompute: {timings['per_frequency_s']:.2f} s per frequency (solves "
          f"{timings['solve_total_s'] / len(grid):.2f}, radiation {timings['radiation_total_s'] / len(grid):.2f}, "
          f"dissipation {timings['dissipation_total_s'] / len(grid):.2f}); reciprocity {timings['worst_reciprocity']:.1e}",
          flush=True)
    report["timings_multi"] = timings

    # --- V1 ---
    single, timings_single = precompute_compliance(setup, grid, sites, verbose=False)
    report["timings_single_per_frequency_s"] = timings_single["per_frequency_s"]
    errors = dict(
        radiated_power_bare=relative_error(multi.radiated_power_bare[:, 0], single.radiated_power_bare),
        bare_deflection_at_sites=float(np.max(np.abs(multi.bare_deflection_at_sites[:, 0] - single.bare_deflection_at_sites))
                                       / np.max(np.abs(single.bare_deflection_at_sites))),
        radiation_cross_term=float(np.max(np.abs(multi.radiation_cross_term[:, 0] - single.radiation_cross_term))
                                   / np.max(np.abs(single.radiation_cross_term))),
        compliance_matrix=float(np.max(np.abs(multi.compliance_matrix - single.compliance_matrix))
                                / np.max(np.abs(single.compliance_matrix))),
        radiation_coupling_matrix=float(np.max(np.abs(multi.radiation_coupling_matrix - single.radiation_coupling_matrix))
                                        / np.max(np.abs(single.radiation_coupling_matrix))))
    stiffness_1200, mass = resonator_parameters(plate, CELL_LENGTH, 1200.0, MASS_RATIO)
    random_generator = np.random.default_rng(20261204)
    random_half = (random_generator.random(100) < 0.5).astype(int)
    old_fast = radiated_power_of_layout(single, random_half, stiffness_1200, mass, RESONATOR_GAMMA)
    new_fast = evaluate_layout(multi, random_half, stiffness_1200, mass, RESONATOR_GAMMA,
                               variants=("resonator",))["resonator"]["radiated_power"][:, 0]
    errors["fast_path_random_half"] = relative_error(new_fast, old_fast)
    passed = max(errors.values()) <= 1e-10
    report["V1"] = dict(errors=errors, passed=passed)
    gates["V1 single-shaker consistency"] = passed
    print(f"[V1] shaker column vs old precompute: max {max(errors.values()):.1e} ({errors}) -> "
          f"{'PASS' if passed else 'FAIL'}", flush=True)

    # --- layouts ---
    stiffness_2000, _ = resonator_parameters(plate, CELL_LENGTH, 2000.0, MASS_RATIO)
    stiffness_3000, _ = resonator_parameters(plate, CELL_LENGTH, 3000.0, MASS_RATIO)
    nearest_to_random = int(np.argmin(np.linalg.norm(sites - drive_points[1], axis=1)))
    single_site = np.zeros(100, dtype=int); single_site[nearest_to_random] = 1
    sparse = (random_generator.random(100) < 0.1).astype(int)
    per_site_frequency = random_generator.uniform(500, 5000, 100)
    per_site_stiffness, per_site_mass = resonator_parameters(plate, CELL_LENGTH, per_site_frequency,
                                                             random_generator.uniform(0.1, 0.4, 100))
    per_site_gamma = random_generator.uniform(0.01, 0.05, 100)
    layouts = [  # label, state, stiffness, mass, gamma
        ("all 100, 1.2 kHz", np.ones(100, dtype=int), stiffness_1200, mass, RESONATOR_GAMMA),
        (f"random half ({random_half.sum()}), 3.0 kHz", random_half, stiffness_3000, mass, RESONATOR_GAMMA),
        (f"single site {nearest_to_random}, 2.0 kHz", single_site, stiffness_2000, mass, RESONATOR_GAMMA),
        (f"sparse ({sparse.sum()}), per-resonator f_r, m, gamma", sparse, per_site_stiffness, per_site_mass,
         per_site_gamma),
    ]

    # --- V2 ---
    radiation_points = build_radiation_points(setup.domain, setup.function_space, plate)
    v2 = {}
    for drive_index in (0, 1):
        drive_point = drive_points[drive_index]
        power_fe, input_fe = fe_powers(setup, grid, drive_point, None, radiation_points, f"e{drive_index}_bare")
        fast = evaluate_layout(multi, np.zeros(100, dtype=int), stiffness_1200, mass, variants=("resonator",))
        v2[f"e{drive_index} bare"] = (relative_error(fast["resonator"]["radiated_power"][:, drive_index], power_fe),
                                      relative_error(fast["resonator"]["input_power"][:, drive_index], input_fe))
        for layout_index, (label, state, stiffness, layout_mass, gamma) in enumerate(layouts):
            vamm_list = vamm_list_from_parameters(state, sites, stiffness, layout_mass, gamma)
            power_fe, input_fe = fe_powers(setup, grid, drive_point, vamm_list, radiation_points,
                                           f"e{drive_index}_layout{layout_index}")
            fast = evaluate_layout(multi, state, stiffness, layout_mass, gamma, variants=("resonator",))["resonator"]
            v2[f"e{drive_index} {label}"] = (relative_error(fast["radiated_power"][:, drive_index], power_fe),
                                             relative_error(fast["input_power"][:, drive_index], input_fe))
            print(f"  [V2] e{drive_index} {label:42s}: P rel {v2[f'e{drive_index} {label}'][0]:.1e}, P_in rel "
                  f"{v2[f'e{drive_index} {label}'][1]:.1e}", flush=True)
    worst = max(max(pair) for pair in v2.values())
    passed = worst <= 1e-8
    report["V2"] = dict(errors=v2, worst=worst, passed=passed)
    gates["V2 fast path vs full FE (P, P_in)"] = passed
    print(f"[V2] fast path vs full FE: worst relative error {worst:.1e} -> {'PASS' if passed else 'FAIL'}", flush=True)

    # --- V3 ---
    worst_balance = 0.0
    for label, state, stiffness, layout_mass, gamma in layouts + [("empty", np.zeros(100, dtype=int), stiffness_1200,
                                                                    mass, RESONATOR_GAMMA)]:
        result = evaluate_layout(multi, state, stiffness, layout_mass, gamma, include_dissipation=True)
        for variant, values in result.items():
            dissipated = values["plate_dissipation"] + values["resonator_dissipation"]
            worst_balance = max(worst_balance, relative_error(dissipated, values["input_power"]))
    positive = all(np.all(evaluate_layout(multi, state, stiffness, layout_mass, gamma)[variant]["input_power"] > 0)
                   for _, state, stiffness, layout_mass, gamma in layouts for variant in ("resonator", "rigid"))
    passed = worst_balance <= 1e-8 and positive
    report["V3"] = dict(worst_relative=worst_balance, input_power_positive=positive, passed=passed)
    gates["V3 energy balance"] = passed
    print(f"[V3] energy balance: worst relative {worst_balance:.1e}, P_in > 0 everywhere: {positive} -> "
          f"{'PASS' if passed else 'FAIL'}", flush=True)

    # --- V4 ---
    rigid = evaluate_layout(multi, random_half, stiffness_1200, mass, RESONATOR_GAMMA, variants=("rigid",))["rigid"]
    deviations = []
    for tuning_hz in (1e5, 1e6):
        stiffness_high, _ = resonator_parameters(plate, CELL_LENGTH, tuning_hz, MASS_RATIO)
        high = evaluate_layout(multi, random_half, stiffness_high, mass, RESONATOR_GAMMA,
                               variants=("resonator",))["resonator"]
        deviations.append(max(relative_error(high["radiated_power"], rigid["radiated_power"]),
                              relative_error(high["input_power"], rigid["input_power"])))
    ratio = deviations[0] / deviations[1]
    passed = deviations[1] <= 1e-3 and 50 <= ratio <= 200
    report["V4"] = dict(deviation_1e5=deviations[0], deviation_1e6=deviations[1], ratio=ratio, passed=passed)
    gates["V4 rigid-mass limit"] = passed
    print(f"[V4] rigid limit: deviation {deviations[0]:.2e} (1e5 Hz), {deviations[1]:.2e} (1e6 Hz), ratio "
          f"{ratio:.1f} -> {'PASS' if passed else 'FAIL'}", flush=True)

    # --- V5 ---
    coarse_edges = [(500.0, 1000.0), (1000.0, 2000.0), (2000.0, 5000.0)]
    weights = band_weight_matrix(grid, coarse_edges, minimum_points=2)
    bare = evaluate_layout(multi, np.zeros(100, dtype=int), stiffness_1200, mass)["resonator"]
    worst_identity = 0.0
    for label, state, stiffness, layout_mass, gamma in layouts:
        result = evaluate_layout(multi, state, stiffness, layout_mass, gamma)
        summary = summarize_layout(weights, [1], bare, result["resonator"], result["rigid"])
        worst_identity = max(worst_identity, summary["per_band"]["identity_residual_db"],
                             summary["target"]["identity_residual_db"], summary["union"]["identity_residual_db"])
    empty = evaluate_layout(multi, np.zeros(100, dtype=int), stiffness_1200, mass)
    empty_summary = summarize_layout(weights, [1], bare, empty["resonator"], empty["rigid"])
    empty_exact = (np.all(empty_summary["reward"] == 0.0) and np.all(empty_summary["per_band"]["il"] == 0.0)
                   and np.all(empty_summary["per_band"]["dil_res"] == 0.0))
    passed = worst_identity <= 1e-10 and empty_exact
    report["V5"] = dict(worst_identity_db=worst_identity, empty_exact=bool(empty_exact), passed=passed)
    gates["V5 identities and empty layout"] = passed
    print(f"[V5] 2x2 identities: worst {worst_identity:.1e} dB; empty layout exact zeros: {empty_exact} -> "
          f"{'PASS' if passed else 'FAIL'}", flush=True)

    if not arguments.skip_mesh_check:
        mesh_check(report, gates)

    report["gates"] = gates
    report["all_passed"] = all(gates.values())
    with open(OUTPUT_DIR / "validation_summary.json", "w") as handle:
        json.dump(report, handle, indent=2, default=float)
    print(f"\nTotal {(time.perf_counter() - start) / 60:.1f} min. Gates: {gates}")
    print("ALL GATES PASSED" if report["all_passed"] else "SOME GATES FAILED")
    sys.exit(0 if report["all_passed"] else 1)


if __name__ == "__main__":
    main()
