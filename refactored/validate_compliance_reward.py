"""Validation of compliance_reward.py (AP2 fast reward) against the full FE forced-response pipeline
(frequency_sweep_plate + mobility_at_probes + radiated_power), on the 1 x 1 m plate of main.py with the 10 x 10
resonator sites of the 0.1 m lattice. Also measures the timings of both paths and the band-IL convergence versus
points per resonance width.

Checks (layouts are bit strings over the sites, index i * n_y + j as in vamm_grid):
  0 structure: C complex symmetric, Q Hermitian
  1 empty layout: IL = 0 exactly; precompute P_bare vs FE bare sweep
  2 all 100, 3 single resonator, 4/5 two random layouts, 6 transpose of layout 4 (x <-> y symmetry),
  7 layout 4 tuned to 600 Hz, 8 layout 5 with random per-resonator f_r, mass and gamma
  9 penalized reward (penalized_power_reduction) on the fast path vs FE, lam = 1 and 2
Errors: max relative error of P(f) on the grid and the band-IL difference in dB.

Run in fenicsx-env-complex:  MPLBACKEND=Agg python -u validate_compliance_reward.py [--quick]
--quick: 20 x 20 mesh, 6 frequencies, 2 x 2 sites (smoke test, ~1 min). Full run: see the printed timings."""
import argparse
import time

import numpy as np

from config import PlateConfig
from problem_setup import build_plate_problem
from shaker_force import ShakerParameters
from parameter_study import FinitePlateSetup, sweep_cache_settings, radiation_cache_settings
from vamm_grid import GridConfig, cell_center_positions, state_to_vamm_list
from point_coupling import create_vamm_list_and_assign_indices, compute_phi_and_dofs_for_vamm_list
from frequency_sweep import frequency_sweep_plate
from probe import mobility_at_probes
from radiation import build_radiation_points, radiated_power
from insertion_loss import band_insertion_loss_radiated_db, penalized_power_reduction
from sweep_cache import (CACHE_DIR, make_cache_key, get_or_compute_sweep, get_or_compute_radiated_power,
                         get_or_compute_compliance_precompute)
from compliance_reward import (precompute_compliance, restrict_to_frequencies, radiated_power_of_layout,
                               band_insertion_loss_of_layout, penalized_reduction_of_layout)

BAND_HZ = (1000.0, 1300.0)
RESONATOR_GAMMA = 0.02          # smallest gamma in the problem: sets the resonance width gamma * f
FINE_POINTS_PER_WIDTH = 20      # fine grid; the reward grid takes every REWARD_STRIDE-th point
REWARD_STRIDE = 4               # -> about 5 points per resonance width, as main.py's build_frequency_grid
STRIDES = (1, 2, 4, 8, 16)      # convergence study: 20, 10, 5, 2.5, 1.25 points per width


def build_setup(elements_per_side, frequency_grid):
    """main.py's forced-response configuration (free 1 x 1 m steel plate, 5 mm, shaker at (L/3, W/3), 1 N,
    gamma_plate 0.04, Lagrange 2, full 3x3 shear)."""
    plate_config = PlateConfig(length=1.0, width=1.0, thickness=0.005, nx=elements_per_side, ny=elements_per_side,
                               rho=7850, mu=77e9, lambda_=115e9)
    domain, function_space, _, problem = build_plate_problem(plate_config, deg=2, el_type="Lagrange")
    shaker_config = ShakerParameters(x=plate_config.length / 3, y=plate_config.width / 3, force_amplitude=1.0)
    return FinitePlateSetup(domain=domain, function_space=function_space, problem=problem, plate_config=plate_config,
                            shaker_config=shaker_config, frequency_grid=np.asarray(frequency_grid), gamma_plate=0.04,
                            free_plate=True, excitation="force", deg=2, el_type="Lagrange", shear_quadrature_degree=4)


def build_fine_grid(band_hz, gamma, points_per_width, stride_multiple):
    """Geometric grid f_n = f_lo (1 + gamma / points_per_width)^n from f_lo to at least f_hi, with a point count
    of stride_multiple * N + 1, so every strided subgrid (stride dividing stride_multiple) also covers the band."""
    ratio = 1 + gamma / points_per_width
    steps_needed = int(np.ceil(np.log(band_hz[1] / band_hz[0]) / np.log(ratio)))
    steps = stride_multiple * int(np.ceil(steps_needed / stride_multiple))
    return band_hz[0] * ratio ** np.arange(steps + 1)


def resonator_parameters(plate_config, cell_length, frequency_hz, mass_ratio):
    mass = mass_ratio * plate_config.rho * plate_config.thickness * cell_length ** 2
    return mass * (2 * np.pi * frequency_hz) ** 2, mass


def fe_radiated_power(setup, frequency_grid, vamm_list, radiation_points):
    """Full FE pipeline as in main.py (sweep cached with main.py's key scheme). Returns (P, wall time or None)."""
    settings = sweep_cache_settings(setup, frequency_grid)
    key_sweep, blob_sweep = make_cache_key(vamm_list=vamm_list, **settings)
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
            shaker_config=setup.shaker_config, factorization_package="mumps",
            shear_quadrature_degree=setup.shear_quadrature_degree)

    sweep = get_or_compute_sweep(CACHE_DIR / f"sweep_{kind}_{key_sweep}.npz", compute=run_sweep,
                                 settings_blob=blob_sweep)
    probes, piston_area, distances = radiation_points
    key_radiation, blob_radiation = make_cache_key(sweep_key=key_sweep, **radiation_cache_settings(setup))
    power = get_or_compute_radiated_power(
        CACHE_DIR / f"radiation_{kind}_{key_radiation}.npz", f_values=sweep.f_values,
        compute=lambda: radiated_power(mobility_at_probes(sweep, probes, setup.shaker_config.force_amplitude),
                                       distances, piston_area, sweep.f_values,
                                       force_amplitude=setup.shaker_config.force_amplitude),
        settings_blob=blob_radiation)
    return power, (time.perf_counter() - start) if computed else None


def vamm_list_from_parameters(state, site_positions, stiffness, mass, gamma):
    stiffness, mass, gamma = (np.broadcast_to(np.asarray(v, dtype=float), (len(state),)) for v in (stiffness, mass, gamma))
    return create_vamm_list_and_assign_indices(
        [(x, y, stiffness[k], mass[k], gamma[k]) for k, ((x, y), bit) in enumerate(zip(site_positions, state)) if bit])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    arguments = parser.parse_args()

    elements_per_side, sites_per_side = (20, 2) if arguments.quick else (100, 10)
    fine_grid = build_fine_grid(BAND_HZ, RESONATOR_GAMMA, FINE_POINTS_PER_WIDTH, max(STRIDES))
    if arguments.quick:
        fine_grid = np.linspace(BAND_HZ[0], BAND_HZ[1], 2 * max(STRIDES) + 1)
    reward_indices = np.arange(0, len(fine_grid), REWARD_STRIDE)
    reward_grid = fine_grid[reward_indices]
    print(f"Fine grid: {len(fine_grid)} points ({FINE_POINTS_PER_WIDTH} per width), reward grid {len(reward_grid)} "
          f"points, {reward_grid[0]:.1f}-{reward_grid[-1]:.1f} Hz", flush=True)

    setup = build_setup(elements_per_side, reward_grid)
    plate_config = setup.plate_config
    cell_length = plate_config.length / sites_per_side
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    sites_per_side, sites_per_side))
    number_of_sites = len(site_positions)
    stiffness_1200, mass_025 = resonator_parameters(plate_config, cell_length, 1200.0, 0.25)

    # --- precompute on the fine grid (cached) ---
    precompute_settings = dict(plate_config=plate_config, shaker_config=setup.shaker_config,
                               grid=np.asarray(fine_grid), gamma_plate=setup.gamma_plate, free_plate=True,
                               excitation="force", deg=2, el_type="Lagrange",
                               shear_quadrature_degree=setup.shear_quadrature_degree,
                               site_positions=site_positions, **radiation_cache_settings(setup),
                               compliance_code_version="v1")
    key_precompute, blob_precompute = make_cache_key(**precompute_settings)
    precompute_fine, timings = get_or_compute_compliance_precompute(
        CACHE_DIR / f"compliance_precompute_{key_precompute}.npz",
        compute=lambda: precompute_compliance(setup, fine_grid, site_positions), settings_blob=blob_precompute)
    if timings is not None:
        print(f"Precompute: total {timings['total_s'] / 60:.2f} min for {timings['number_of_frequencies']} "
              f"frequencies (setup {timings['setup_s']:.1f} s, solves {timings['solve_total_s']:.1f} s, radiation "
              f"{timings['radiation_total_s']:.1f} s, {timings['per_frequency_s']:.2f} s per frequency)", flush=True)
    precompute = restrict_to_frequencies(precompute_fine, reward_indices)
    memory_mb = sum(np.asarray(value).nbytes for value in vars(precompute_fine).values()) / 1e6
    print(f"Precompute memory: {memory_mb:.1f} MB on the fine grid, "
          f"{memory_mb * len(reward_grid) / len(fine_grid):.1f} MB on the reward grid")

    # --- 0 structure ---
    compliance, coupling = precompute.compliance_matrix, precompute.radiation_coupling_matrix
    symmetry_error = np.max(np.abs(compliance - compliance.transpose(0, 2, 1))) / np.max(np.abs(compliance))
    hermitian_error = np.max(np.abs(coupling - coupling.conj().transpose(0, 2, 1))) / np.max(np.abs(coupling))
    print(f"[0] C symmetric to {symmetry_error:.1e}, Q Hermitian to {hermitian_error:.1e}")

    # --- layouts ---
    random_generator = np.random.default_rng(2026)
    random_a = random_generator.integers(0, 2, number_of_sites)
    random_b = random_generator.integers(0, 2, number_of_sites)
    transpose_a = random_a.reshape(sites_per_side, sites_per_side).T.ravel()
    single = np.zeros(number_of_sites, dtype=int); single[min(37, number_of_sites - 1)] = 1
    stiffness_600, _ = resonator_parameters(plate_config, cell_length, 600.0, 0.25)
    per_site_frequency = random_generator.uniform(900, 1500, number_of_sites)
    per_site_mass_ratio = random_generator.uniform(0.1, 0.4, number_of_sites)
    per_site_gamma = random_generator.uniform(0.01, 0.05, number_of_sites)
    per_site_stiffness, per_site_mass = resonator_parameters(plate_config, cell_length, per_site_frequency,
                                                             per_site_mass_ratio)
    cases = [  # (label, state, stiffness, mass, gamma)
        ("all sites", np.ones(number_of_sites, dtype=int), stiffness_1200, mass_025, RESONATOR_GAMMA),
        ("single resonator", single, stiffness_1200, mass_025, RESONATOR_GAMMA),
        (f"random A ({random_a.sum()})", random_a, stiffness_1200, mass_025, RESONATOR_GAMMA),
        (f"random B ({random_b.sum()})", random_b, stiffness_1200, mass_025, RESONATOR_GAMMA),
        ("transpose of A", transpose_a, stiffness_1200, mass_025, RESONATOR_GAMMA),
        ("A tuned to 600 Hz", random_a, stiffness_600, mass_025, RESONATOR_GAMMA),
        ("B, per-resonator f_r, m, gamma", random_b, per_site_stiffness, per_site_mass, per_site_gamma),
    ]

    radiation_points = build_radiation_points(setup.domain, setup.function_space, plate_config)
    power_bare_fe, time_bare = fe_radiated_power(setup, reward_grid, None, radiation_points)
    bare_error = np.max(np.abs(precompute.radiated_power_bare - power_bare_fe) / power_bare_fe)
    empty_il, empty_power = band_insertion_loss_of_layout(precompute, np.zeros(number_of_sites, dtype=int),
                                                          stiffness_1200, mass_025, RESONATOR_GAMMA, BAND_HZ)
    print(f"[1] empty layout: IL = {empty_il!r} dB (exact zero: {empty_il == 0.0}); P_bare vs FE bare sweep: "
          f"max rel. error {bare_error:.2e}", flush=True)

    results = {}
    powers = {}
    for label, state, stiffness, mass, gamma in cases:
        vamm_list = vamm_list_from_parameters(state, site_positions, stiffness, mass, gamma)
        power_fe, wall_time = fe_radiated_power(setup, reward_grid, vamm_list, radiation_points)
        il_fast, power_fast = band_insertion_loss_of_layout(precompute, state, stiffness, mass, gamma, BAND_HZ)
        il_fe = band_insertion_loss_radiated_db(reward_grid, power_bare_fe, power_fe, *BAND_HZ)
        power_error = np.max(np.abs(power_fast - power_fe) / power_fe)
        results[label] = (il_fast, il_fe)
        powers[label] = power_fe
        timing_note = f", FE sweep + radiation {wall_time / 60:.1f} min" if wall_time is not None else " (FE cached)"
        print(f"[2-8] {label:32s}: IL fast {il_fast:+.8f} dB, FE {il_fe:+.8f} dB, |dIL| {abs(il_fast - il_fe):.1e} dB,"
              f" max rel. P error {power_error:.1e}{timing_note}", flush=True)

    il_a, il_a_fe = results[cases[2][0]]
    il_t, il_t_fe = results["transpose of A"]
    print(f"[6] symmetry: fast IL(A) - IL(A^T) = {il_a - il_t:.1e} dB, FE {il_a_fe - il_t_fe:.1e} dB")

    # --- 9 penalized reward (insertion_loss.penalized_power_reduction) on the fast path ---
    print("[9] penalized reward R: fast path vs FE P(f), and R(harm_weight=1) vs 1 - 10^(-IL/10):")
    for label, state, stiffness, mass, gamma in cases:
        il_fast, _ = results[label]
        row = []
        for harm_weight in (1.0, 2.0):
            reward_fast, _ = penalized_reduction_of_layout(precompute, state, stiffness, mass, gamma, BAND_HZ,
                                                           harm_weight=harm_weight)
            reward_fe = penalized_power_reduction(reward_grid, power_bare_fe, powers[label], *BAND_HZ,
                                                  lam=harm_weight)
            row.append(f"lam {harm_weight:g}: R {reward_fast:+.6f} (|fast - FE| {abs(reward_fast - reward_fe):.1e})")
            if harm_weight == 1.0:
                row.append(f"linear-IL check {abs(reward_fast - (1 - 10 ** (-il_fast / 10))):.1e}")
        print(f"    {label:32s}: " + ", ".join(row))
    empty_reward, _ = penalized_reduction_of_layout(precompute, np.zeros(number_of_sites, dtype=int),
                                                    stiffness_1200, mass_025, RESONATOR_GAMMA, BAND_HZ)
    print(f"    empty layout: R = {empty_reward!r} (exact zero: {empty_reward == 0.0})")

    # --- time per layout (fast path) ---
    for density in (0.1, 0.5, 1.0):
        layouts = (random_generator.random((50, number_of_sites)) < density).astype(int)
        start = time.perf_counter()
        for state in layouts:
            band_insertion_loss_of_layout(precompute, state, stiffness_1200, mass_025, RESONATOR_GAMMA, BAND_HZ)
        print(f"Fast path: {1e3 * (time.perf_counter() - start) / len(layouts):.2f} ms per layout "
              f"(occupation {density:.0%}, {len(reward_grid)} frequencies)")

    # --- band-IL convergence vs points per resonance width (fast path; reference = fine grid) ---
    print("Band-IL convergence (fast path, IL in dB; reference = stride 1):")
    convergence_layouts = [(label, state, stiffness, mass, gamma) for label, state, stiffness, mass, gamma in cases
                           if label.startswith(("all", "random A", "single", "A tuned"))]
    for label, state, stiffness, mass, gamma in convergence_layouts:
        reference, _ = band_insertion_loss_of_layout(precompute_fine, state, stiffness, mass, gamma, BAND_HZ)
        row = []
        for stride in STRIDES:
            coarse = restrict_to_frequencies(precompute_fine, np.arange(0, len(fine_grid), stride))
            value, _ = band_insertion_loss_of_layout(coarse, state, stiffness, mass, gamma, BAND_HZ)
            row.append(f"{FINE_POINTS_PER_WIDTH / stride:5.2f}/width ({len(coarse.f_values):3d} pts): "
                       f"{value:+.4f} ({value - reference:+.1e})")
        print(f"  {label}:\n    " + "\n    ".join(row))


if __name__ == "__main__":
    main()
