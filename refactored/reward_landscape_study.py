"""Landscape study of the settled AP2 reward (Gap_Mechanisms.pdf, Section 5.3): per-excitation band reward averaged
over random drive points, tunings 1.2 / 2.0 / 3.0 kHz, mass ratio 0.25 per occupied cell, gamma_r 0.02.

Phases (results in results/reward_landscape/):
  precompute  multi-excitation compliance precompute on the band grid (ratio 1.004, 425.4-5904.6 Hz: the
              500-5000 Hz bands with room for the +-5 % edge check), 96 candidate drive points (uniform, fixed seed,
              5 cm edge margin) + the old shaker (L/3, W/3); chunks of 60 frequencies, resumable.
  preflight   drive-point selection (nodal-line guard), reproduction of the old shaker numbers, energy balance on the
              production precompute, timing per layout. Writes preflight.json; exit code 1 if a gate fails.
  study       10 000 random layouts per occupancy (10 / 50 / 90 %), full lattice, single-site layouts, greedy
              (nested, drive points 1-16), leave-one-out importance of the top-5 random and greedy layouts.
  analysis    checks (N_e convergence, overfitting, drive-point effect, penalty, robustness, identities), figures,
              summary.json.

Drive-point columns after selection: 0-15 reward set, 16-31 second set (N_e = 32 check), 32-63 held out,
64 = old shaker (reported only).

Run in fenicsx-env-complex (see run_reward_landscape.sh):
  MPLBACKEND=Agg python -u reward_landscape_study.py --phase precompute
  OMP_NUM_THREADS=1 MPLBACKEND=Agg python -u reward_landscape_study.py --phase preflight | study | analysis"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np

from band_conventions import (band_edges_hz, band_center_hz, band_weight_matrix, geometric_grid, target_band_indices,
                              guard_band_indices, third_octave_edges, half_band_edges, band_weight_vector)
from band_reward import decibel_ratio, summarize_layout
from multi_excitation_reward import (precompute_multi_excitation, evaluate_layout, save_precompute, load_precompute,
                                     concatenate_frequency_chunks, select_excitations)
from sweep_cache import CACHE_DIR, make_cache_key

DRY_RUN = os.environ.get("LANDSCAPE_DRY_RUN") == "1"     # synthetic modal precompute, small counts (pipeline test)
# LANDSCAPE_VARIANT selects the plate damping, grid and output folder (default: the study of 2026-12-04).
# low_eta (2026-12-07): eta_plate = 0.005 (undamped steel plate, modal overlap < 1 below ~3 kHz), grid ratio
# 1 + eta / 3 (>= 3 points per half-power width eta f, 1580 frequencies), 2000 random layouts per block.
VARIANTS = {"default": dict(directory="reward_landscape", gamma_plate=0.04, grid_ratio=None, layouts=10000),
            "low_eta": dict(directory="reward_landscape_low_eta", gamma_plate=0.005, grid_ratio=1 + 0.005 / 3,
                            layouts=2000)}
VARIANT = os.environ.get("LANDSCAPE_VARIANT", "default")
OUTPUT_DIR = CACHE_DIR / ("reward_landscape_dry_run" if DRY_RUN else VARIANTS[VARIANT]["directory"])
PRECOMPUTE_DIR = OUTPUT_DIR / "precompute"
DATA_DIR = OUTPUT_DIR / "data"
FIGURE_DIR = OUTPUT_DIR / "figures"
TUNINGS_HZ = (1200.0, 2000.0, 3000.0)
OCCUPANCIES = (10, 50, 90)                 # resonators per layout (of 100); 100 = the full lattice
LAYOUTS_PER_OCCUPANCY = 200 if DRY_RUN else VARIANTS[VARIANT]["layouts"]
MASS_RATIO = 0.25
RESONATOR_GAMMA = 0.02
CELL_LENGTH = 0.1
SITES_PER_SIDE = 10
BAND_RANGE = (-3, 7)
EDGE_MARGIN_FACTOR = 1.05
CANDIDATE_COUNT = 96
SELECTED_COUNT = 64
CANDIDATE_SEED = 20261204
LAYOUT_SEED = 20261205
EDGE_CLEARANCE_M = 0.05
NODAL_GUARD_FRACTION = 0.1
CHUNK_SIZE = 60
REWARD_SET = np.arange(0, 16)
SECOND_SET = np.arange(16, 32)
HELD_OUT_SET = np.arange(32, 64)
SHAKER_COLUMN = 64
PENALTY_WEIGHTS = (0.5, 1.0, 2.0, 4.0)
TOLERANCE_DB = 1.0
WORKERS = max(1, min(14, (os.cpu_count() or 2) - 2))


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


# --- setup ---

def production_grid():
    ratio = VARIANTS[VARIANT]["grid_ratio"]
    extra = {} if ratio is None else dict(ratio=ratio)
    return geometric_grid(band_edges_hz(BAND_RANGE[0])[0] / EDGE_MARGIN_FACTOR,
                          band_edges_hz(BAND_RANGE[1])[1] * EDGE_MARGIN_FACTOR, **extra)


def candidate_drive_points(plate_config):
    generator = np.random.default_rng(CANDIDATE_SEED)
    low = np.array([EDGE_CLEARANCE_M, EDGE_CLEARANCE_M])
    high = np.array([plate_config.length - EDGE_CLEARANCE_M, plate_config.width - EDGE_CLEARANCE_M])
    return low + (high - low) * generator.random((CANDIDATE_COUNT, 2))


def build_production_setup(grid):
    import dataclasses
    from validate_compliance_reward import build_setup
    setup = build_setup(100, grid)
    if VARIANTS[VARIANT]["gamma_plate"] != setup.gamma_plate:
        setup = dataclasses.replace(setup, gamma_plate=VARIANTS[VARIANT]["gamma_plate"])
    return setup


def site_positions_of(plate_config):
    from vamm_grid import cell_center_positions
    return np.array(cell_center_positions(plate_config.length, plate_config.width, SITES_PER_SIDE, SITES_PER_SIDE))


def resonator_values(plate_config, tuning_hz):
    from validate_compliance_reward import resonator_parameters
    return resonator_parameters(plate_config, CELL_LENGTH, tuning_hz, MASS_RATIO)


def chunk_paths(grid, key):
    count = int(np.ceil(len(grid) / CHUNK_SIZE))
    return [PRECOMPUTE_DIR / f"chunk_{index:02d}_of_{count:02d}_{key}.npz" for index in range(count)]


def precompute_key(setup, grid, sites, drive_points):
    from parameter_study import radiation_cache_settings
    key, blob = make_cache_key(plate_config=setup.plate_config, grid=np.asarray(grid), gamma_plate=setup.gamma_plate,
                               shear_quadrature_degree=setup.shear_quadrature_degree, site_positions=sites,
                               drive_points=drive_points, **radiation_cache_settings(setup),
                               precompute_code_version="multi_excitation_v1")
    return key, blob


def phase_precompute(chunk_worker=0, chunk_workers=1):
    """chunk_worker / chunk_workers: this process computes the chunks with index % chunk_workers == chunk_worker
    (several processes in parallel; default: all chunks in one process)."""
    grid = production_grid()
    setup = build_production_setup(grid)
    sites = site_positions_of(setup.plate_config)
    drive_points = np.vstack([candidate_drive_points(setup.plate_config),
                              [[setup.shaker_config.x, setup.shaker_config.y]]])
    key, blob = precompute_key(setup, grid, sites, drive_points)
    paths = chunk_paths(grid, key)
    log(f"precompute: {len(grid)} frequencies {grid[0]:.1f}-{grid[-1]:.1f} Hz, {len(drive_points)} drive points, "
        f"{len(sites)} sites, {len(paths)} chunks, key {key}")
    start = time.perf_counter()
    for index, path in enumerate(paths):
        if index % chunk_workers != chunk_worker:
            continue
        if path.exists():
            log(f"  chunk {index + 1}/{len(paths)} cached")
            continue
        chunk_grid = grid[index * CHUNK_SIZE:(index + 1) * CHUNK_SIZE]
        chunk_start = time.perf_counter()
        precompute, timings = precompute_multi_excitation(setup, chunk_grid, sites, drive_points,
                                                          include_dissipation=True, verbose=False)
        save_precompute(path, precompute, blob)
        elapsed = time.perf_counter() - chunk_start
        remaining = (len(paths) - index - 1) // chunk_workers * elapsed
        log(f"  chunk {index + 1}/{len(paths)} ({chunk_grid[0]:.0f}-{chunk_grid[-1]:.0f} Hz): {elapsed / 60:.1f} min "
            f"({timings['per_frequency_s']:.1f} s per frequency); about {remaining / 60:.0f} min left")
    log(f"precompute done in {(time.perf_counter() - start) / 60:.1f} min")


def synthetic_precompute():
    """Dry run only: damped modal model of a simply supported 1 x 1 m, 5 mm steel plate (mass-normalized modes
    sin(m pi x) sin(n pi y)), so P, P_in and the energy balance are physically consistent. Not used for results."""
    from types import SimpleNamespace
    from config import PlateConfig
    from shaker_force import ShakerParameters
    from radiation import radiation_resistance_matrix
    plate = PlateConfig(length=1.0, width=1.0, thickness=0.005, nx=10, ny=10, rho=7850, mu=77e9, lambda_=115e9)
    setup = SimpleNamespace(plate_config=plate, shaker_config=ShakerParameters(x=1 / 3, y=1 / 3, force_amplitude=1.0),
                            gamma_plate=0.04)
    grid = production_grid()
    sites = site_positions_of(plate)
    drive_points = np.vstack([candidate_drive_points(plate), [[1 / 3, 1 / 3]]])
    mass_per_area = plate.rho * plate.thickness
    bending = 200e9 * plate.thickness ** 3 / (12 * (1 - 0.3 ** 2))
    orders = [(m, n) for m in range(1, 31) for n in range(1, 31)]
    modal_omega_squared = np.array([bending / mass_per_area * (np.pi ** 2 * (m ** 2 + n ** 2)) ** 2 for m, n in orders])
    keep = modal_omega_squared < (2 * np.pi * 9000) ** 2
    orders = [order for order, flag in zip(orders, keep) if flag]
    modal_omega_squared = modal_omega_squared[keep]
    def shapes(points):
        return np.array([[2 / np.sqrt(mass_per_area) * np.sin(m * np.pi * x) * np.sin(n * np.pi * y) for m, n in orders]
                         for x, y in points])                                      # (n_points, n_modes)
    radiation_axis = (np.arange(20) + 0.5) / 20
    radiation_points = np.array([(x, y) for x in radiation_axis for y in radiation_axis])
    distances = np.linalg.norm(radiation_points[:, None] - radiation_points[None], axis=2)
    site_shapes, drive_shapes, radiation_shapes = shapes(sites), shapes(drive_points), shapes(radiation_points)
    n_f, n_e, n_s = len(grid), len(drive_points), len(sites)
    values = {name: np.empty(shape, dtype=complex) for name, shape in (
        ("bare_deflection_at_sites", (n_f, n_e, n_s)), ("radiation_cross_term", (n_f, n_e, n_s)),
        ("compliance_matrix", (n_f, n_s, n_s)), ("radiation_coupling_matrix", (n_f, n_s, n_s)),
        ("stiffness_cross", (n_f, n_e, n_s)), ("stiffness_coupling", (n_f, n_s, n_s)),
        ("bare_drive_point_deflection", (n_f, n_e)))}
    radiated_power_bare = np.empty((n_f, n_e)); stiffness_energy_bare = np.empty((n_f, n_e))
    for index, frequency in enumerate(grid):
        omega = 2 * np.pi * frequency
        denominator = modal_omega_squared * (1 + 0.04j) - omega ** 2
        drive_modal = drive_shapes.T / denominator[:, None]                        # (n_modes, n_e)
        site_modal = site_shapes.T / denominator[:, None]                          # (n_modes, n_s)
        values["bare_deflection_at_sites"][index] = (site_shapes @ drive_modal).T
        values["bare_drive_point_deflection"][index] = np.einsum("em,me->e", drive_shapes, drive_modal)
        values["compliance_matrix"][index] = site_shapes @ site_modal
        resistance = radiation_resistance_matrix(distances, 1 / 400, omega)
        drive_velocity = 1j * omega * radiation_shapes @ drive_modal
        site_velocity = 1j * omega * radiation_shapes @ site_modal
        radiated_power_bare[index] = np.einsum("pe,pe->e", drive_velocity.conj(), resistance @ drive_velocity).real
        values["radiation_cross_term"][index] = (site_velocity.conj().T @ resistance @ drive_velocity).T
        values["radiation_coupling_matrix"][index] = site_velocity.conj().T @ resistance @ site_velocity
        stiffness_energy_bare[index] = np.einsum("me,m,me->e", drive_modal.conj(), modal_omega_squared, drive_modal).real
        values["stiffness_cross"][index] = (site_modal.conj().T @ (modal_omega_squared[:, None] * drive_modal)).T
        values["stiffness_coupling"][index] = site_modal.conj().T @ (modal_omega_squared[:, None] * site_modal)
    from multi_excitation_reward import MultiExcitationPrecompute
    return MultiExcitationPrecompute(f_values=grid, site_positions=sites, excitation_positions=drive_points,
                                     gamma_plate=np.asarray(0.04), radiated_power_bare=radiated_power_bare,
                                     stiffness_energy_bare=stiffness_energy_bare, **values), setup


def load_production_precompute():
    if DRY_RUN:
        cached = OUTPUT_DIR / "synthetic_precompute.npz"
        if cached.exists():
            from types import SimpleNamespace
            from config import PlateConfig
            from shaker_force import ShakerParameters
            plate = PlateConfig(length=1.0, width=1.0, thickness=0.005, nx=10, ny=10, rho=7850, mu=77e9, lambda_=115e9)
            return load_precompute(cached), SimpleNamespace(plate_config=plate, gamma_plate=0.04,
                                                            shaker_config=ShakerParameters(1 / 3, 1 / 3, 1.0))
        precompute, setup = synthetic_precompute()
        save_precompute(cached, precompute)
        return precompute, setup
    grid = production_grid()
    setup = build_production_setup(grid)
    sites = site_positions_of(setup.plate_config)
    drive_points = np.vstack([candidate_drive_points(setup.plate_config),
                              [[setup.shaker_config.x, setup.shaker_config.y]]])
    key, _ = precompute_key(setup, grid, sites, drive_points)
    paths = chunk_paths(grid, key)
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"precompute chunks missing: {missing}")
    return concatenate_frequency_chunks([load_precompute(path) for path in paths]), setup


# --- band matrices ---

def band_sets(grid):
    """Weight matrices of the default bands and the robustness variants (rows = bands n = -3 ... 7, halves: two rows
    per band)."""
    indices = list(range(BAND_RANGE[0], BAND_RANGE[1] + 1))
    return dict(default=band_weight_matrix(grid, third_octave_edges(indices)),
                edges_up=band_weight_matrix(grid, third_octave_edges(indices, EDGE_MARGIN_FACTOR)),
                edges_down=band_weight_matrix(grid, third_octave_edges(indices, 1 / EDGE_MARGIN_FACTOR)),
                halves=band_weight_matrix(grid, half_band_edges(indices)))


def target_rows(tuning_hz):
    return [n - BAND_RANGE[0] for n in target_band_indices(tuning_hz)]


# --- preflight ---

def select_drive_points(precompute, weights):
    """Nodal-line guard: reject candidate e if E_0^(e)(b) < 0.1 x median over candidates in any band 500-5000 Hz.
    Returns (accepted candidate indices in draw order, report)."""
    bare_energies = weights @ precompute.radiated_power_bare[:, :CANDIDATE_COUNT]         # (11, 96)
    medians = np.median(bare_energies, axis=1, keepdims=True)
    low = bare_energies < NODAL_GUARD_FRACTION * medians                                    # (11, 96)
    rejected = np.flatnonzero(low.any(axis=0))
    accepted = [index for index in range(CANDIDATE_COUNT) if index not in set(rejected)]
    bands_of_rejected = {int(index): [float(band_center_hz(BAND_RANGE[0] + row)) for row in np.flatnonzero(low[:, index])]
                         for index in rejected}
    share = len(rejected) / CANDIDATE_COUNT
    report = dict(candidates=CANDIDATE_COUNT, rejected=len(rejected), rejected_share=share,
                  rejected_bands=bands_of_rejected, flag_biased=share > 0.10, accepted=len(accepted))
    return accepted[:SELECTED_COUNT], report


def phase_preflight():
    full, setup = load_production_precompute()
    grid = full.f_values
    weights = band_sets(grid)["default"]
    accepted, selection = select_drive_points(full, weights)
    gates = {"enough accepted drive points": len(accepted) == SELECTED_COUNT}
    log(f"drive points: {selection['rejected']} of {CANDIDATE_COUNT} rejected ({selection['rejected_share']:.0%}), "
        f"bands {selection['rejected_bands']}; flag (>10 %): {selection['flag_biased']}")
    columns = np.array(accepted + [CANDIDATE_COUNT])
    precompute = select_excitations(full, columns)
    plate = setup.plate_config
    stiffness, mass = resonator_values(plate, 1200.0)
    everything = np.ones(100, dtype=int)

    # old shaker numbers (point shaker, full lattice, f_r 1.2 kHz): gap band +7.98 dB, 1000-1300 Hz -7.31 dB
    result = evaluate_layout(precompute, everything, stiffness, mass, RESONATOR_GAMMA, include_dissipation=True)
    bare = evaluate_layout(precompute, np.zeros(100, dtype=int), stiffness, mass)["resonator"]
    reproduction = {}
    for name, band, expected in (("gap band", (1031.4, 1195.3), 7.98), ("1000-1300 Hz", (1000.0, 1300.0), -7.31)):
        vector = band_weight_vector(grid, *band)
        value = decibel_ratio(vector @ bare["radiated_power"][:, -1], vector @ result["resonator"]["radiated_power"][:, -1])
        reproduction[name] = dict(value=float(value), expected=expected, passed=abs(value - expected) <= 0.05)
    gates["old shaker numbers reproduced (0.05 dB)"] = DRY_RUN or all(item["passed"] for item in reproduction.values())
    log(f"old shaker reproduction: {reproduction}")

    balance = max(float(np.max(np.abs(values["plate_dissipation"] + values["resonator_dissipation"] - values["input_power"])
                               / values["input_power"])) for values in result.values())
    gates["energy balance on production precompute (1e-8)"] = balance <= 1e-8
    log(f"energy balance, full lattice, all 65 drive points: worst relative {balance:.1e}")

    timing = {}
    generator = np.random.default_rng(1)
    for occupancy in (10, 50, 90, 100):
        state = np.zeros(100, dtype=int)
        state[generator.choice(100, occupancy, replace=False)] = 1
        start = time.perf_counter()
        for _ in range(3):
            evaluate_layout(precompute, state, stiffness, mass, RESONATOR_GAMMA)
        timing[occupancy] = (time.perf_counter() - start) / 3
    log(f"time per layout (65 drive points, both variants, 1 thread): {timing}")
    estimate_h = sum(LAYOUTS_PER_OCCUPANCY * timing[occupancy] for occupancy in OCCUPANCIES) * len(TUNINGS_HZ) / 3600
    log(f"estimated random-layout CPU time {estimate_h:.1f} h, wall {estimate_h / WORKERS:.1f} h on {WORKERS} workers")

    report = dict(selection=selection, accepted_candidates=accepted, columns=columns.tolist(),
                  drive_points=precompute.excitation_positions.tolist(), reproduction=reproduction,
                  energy_balance_worst=balance, seconds_per_layout=timing, random_cpu_hours=estimate_h,
                  workers=WORKERS, gates=gates, all_passed=all(gates.values()))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "preflight.json", "w") as handle:
        json.dump(report, handle, indent=2, default=float)
    log("PREFLIGHT PASSED" if report["all_passed"] else f"PREFLIGHT FAILED: {gates}")
    sys.exit(0 if report["all_passed"] else 1)


# --- study (worker side) ---

STATE = {}


def initialize_worker_state(precompute, plate_config, grid):
    sets = band_sets(grid)
    STATE.update(precompute=precompute, reward_precompute=select_excitations(precompute, REWARD_SET), sets=sets,
                 resonators={tuning: resonator_values(plate_config, tuning) for tuning in TUNINGS_HZ})
    bare = evaluate_layout(precompute, np.zeros(100, dtype=int), 1.0, 1.0)["resonator"]
    STATE["bare_power"] = bare
    STATE["bare_energies"] = {name: (weights @ bare["radiated_power"], weights @ bare["input_power"])
                              for name, weights in sets.items()}


def reward_from_energies(bare_radiated, layout_radiated, rows_target, penalty_weight=1.0, tolerance_db=TOLERANCE_DB,
                         hinge_bare=None, hinge_layout=None, penalty_rows=None):
    """J^(e) from band energies (..., n_bands, n_e). hinge_*: optional separate band energies for the hinge.
    penalty_rows: rows of the hinge bands that are penalized (None = all, i.e. T u G, the default of the study;
    the rectified reward of 2026-12-07 passes the rows of G only)."""
    target = decibel_ratio(bare_radiated[..., rows_target, :].sum(-2), layout_radiated[..., rows_target, :].sum(-2))
    hinge_il = decibel_ratio(hinge_bare if hinge_bare is not None else bare_radiated,
                             hinge_layout if hinge_layout is not None else layout_radiated)
    if penalty_rows is not None:
        hinge_il = hinge_il[..., penalty_rows, :]
    penalty = np.maximum(0.0, -hinge_il - tolerance_db).sum(-2)
    return target - penalty_weight * penalty, target, penalty


def evaluate_full(task):
    """All drive points, both variants: band energies (4, n_bands, n_e) [rad A, in A, rad M, in M], robustness rewards
    (Jbar on the reward set) and the largest 2 x 2 identity residual."""
    state, tuning = task
    stiffness, mass = STATE["resonators"][tuning]
    result = evaluate_layout(STATE["precompute"], np.asarray(state), stiffness, mass, RESONATOR_GAMMA)
    weights = STATE["sets"]["default"]
    energies = np.stack([weights @ result["resonator"]["radiated_power"], weights @ result["resonator"]["input_power"],
                         weights @ result["rigid"]["radiated_power"], weights @ result["rigid"]["input_power"]])
    summary = summarize_layout(weights, target_rows(tuning), STATE["bare_power"], result["resonator"], result["rigid"])
    residual = max(summary["per_band"]["identity_residual_db"], summary["target"]["identity_residual_db"],
                   summary["union"]["identity_residual_db"])
    robustness = {}
    rows = target_rows(tuning)
    for name in ("edges_up", "edges_down"):
        bare_radiated = STATE["bare_energies"][name][0][:, REWARD_SET]
        layout_radiated = (STATE["sets"][name] @ result["resonator"]["radiated_power"])[:, REWARD_SET]
        robustness[name] = float(reward_from_energies(bare_radiated, layout_radiated, rows)[0].mean())
    halves_bare = STATE["bare_energies"]["halves"][0][:, REWARD_SET]
    halves_layout = (STATE["sets"]["halves"] @ result["resonator"]["radiated_power"])[:, REWARD_SET]
    robustness["halves"] = float(reward_from_energies(STATE["bare_energies"]["default"][0][:, REWARD_SET],
                                                      energies[0][:, REWARD_SET], rows, hinge_bare=halves_bare,
                                                      hinge_layout=halves_layout)[0].mean())
    return energies.astype(np.float32), robustness, residual


def evaluate_reward_set(task):
    """Jbar on drive points 1-16 (lambda_h = 1, tau = 1 dB), resonator variant only (greedy, leave-one-out)."""
    state, tuning = task
    stiffness, mass = STATE["resonators"][tuning]
    precompute = STATE["reward_precompute"]
    power = evaluate_layout(precompute, np.asarray(state), stiffness, mass, RESONATOR_GAMMA,
                            variants=("resonator",))["resonator"]["radiated_power"]
    weights = STATE["sets"]["default"]
    bare_radiated = STATE["bare_energies"]["default"][0][:, REWARD_SET]
    reward = reward_from_energies(bare_radiated, weights @ power, target_rows(tuning))[0]
    return float(reward.mean())


def evaluate_many(pool, function, tasks, label, progress):
    results = []
    start = time.perf_counter()
    report_every = max(1, len(tasks) // 20)
    for index, value in enumerate(pool.imap(function, tasks, chunksize=4)):
        results.append(value)
        if (index + 1) % report_every == 0 or index + 1 == len(tasks):
            elapsed = time.perf_counter() - start
            progress(f"{label}: {index + 1}/{len(tasks)} ({elapsed / 60:.1f} min, about "
                     f"{elapsed / (index + 1) * (len(tasks) - index - 1) / 60:.0f} min left in this block)")
    return results


def random_layouts(occupancy):
    generator = np.random.default_rng(LAYOUT_SEED + occupancy)
    states = np.zeros((LAYOUTS_PER_OCCUPANCY, 100), dtype=np.int8)
    for row in states:
        row[generator.choice(100, occupancy, replace=False)] = 1
    return states


def save_block(path, energies_list, robustness_list, residuals, states):
    np.savez(path, energies=np.stack(energies_list), states=np.asarray(states, dtype=np.int8),
             robustness_edges_up=np.array([item["edges_up"] for item in robustness_list]),
             robustness_edges_down=np.array([item["edges_down"] for item in robustness_list]),
             robustness_halves=np.array([item["halves"] for item in robustness_list]),
             identity_residual=np.array(residuals))


def mean_reward_from_block(energies, bare_radiated, rows, subset):
    """Jbar over the drive points of subset from stored energies (L, 4, n_bands, n_e)."""
    reward = reward_from_energies(bare_radiated[None][:, :, subset], energies[:, 0][:, :, subset].astype(float), rows)[0]
    return reward.mean(-1)


def phase_study():
    full, setup = load_production_precompute()
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    if not preflight["all_passed"]:
        raise RuntimeError("preflight did not pass")
    precompute = select_excitations(full, np.array(preflight["columns"]))
    del full
    grid = precompute.f_values
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    initialize_worker_state(precompute, setup.plate_config, grid)
    np.savez(DATA_DIR / "bare.npz", f_values=grid, radiated_power=STATE["bare_power"]["radiated_power"],
             input_power=STATE["bare_power"]["input_power"], drive_points=precompute.excitation_positions,
             site_positions=precompute.site_positions,
             **{f"energies_{name}": np.stack(values) for name, values in STATE["bare_energies"].items()})
    study_start = time.perf_counter()
    progress_path = OUTPUT_DIR / "progress.log"

    def progress(message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] (+{(time.perf_counter() - study_start) / 3600:.2f} h) {message}"
        print(line, flush=True)
        with open(progress_path, "a") as handle:
            handle.write(line + "\n")

    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        # 1. full lattice and single-site layouts, with narrowband powers
        for tuning in TUNINGS_HZ:
            path = DATA_DIR / f"special_fr{tuning:.0f}.npz"
            if path.exists():
                continue
            singles = [np.eye(100, dtype=int)[site] for site in range(100)]
            outputs = evaluate_many(pool, evaluate_full, [(state, tuning) for state in singles + [np.ones(100, int)]],
                                    f"f_r {tuning:.0f} Hz single sites + full lattice", progress)
            stiffness, mass = STATE["resonators"][tuning]
            full_result = evaluate_layout(precompute, np.ones(100, dtype=int), stiffness, mass, RESONATOR_GAMMA)
            save_block(path, [item[0] for item in outputs], [item[1] for item in outputs], [item[2] for item in outputs],
                       singles + [np.ones(100, int)])
            np.savez(DATA_DIR / f"narrowband_full_fr{tuning:.0f}.npz",
                     **{f"{variant}_{name}": values for variant, result in full_result.items()
                        for name, values in result.items()})

        # 2. random layouts
        for occupancy in OCCUPANCIES:
            states = random_layouts(occupancy)
            for tuning in TUNINGS_HZ:
                path = DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz"
                if path.exists():
                    progress(f"random N_A {occupancy}, f_r {tuning:.0f} Hz cached")
                    continue
                outputs = evaluate_many(pool, evaluate_full, [(state, tuning) for state in states],
                                        f"random N_A {occupancy}, f_r {tuning:.0f} Hz", progress)
                save_block(path, [item[0] for item in outputs], [item[1] for item in outputs],
                           [item[2] for item in outputs], states)

        # 3. greedy (nested, drive points 1-16), then full evaluation of the greedy layouts
        for tuning in TUNINGS_HZ:
            path = DATA_DIR / f"greedy_fr{tuning:.0f}.npz"
            if path.exists():
                continue
            state = np.zeros(100, dtype=int)
            history = []
            for step in range(max(OCCUPANCIES)):
                candidates = np.flatnonzero(state == 0)
                tasks = []
                for site in candidates:
                    trial = state.copy(); trial[site] = 1
                    tasks.append((trial, tuning))
                rewards = pool.map(evaluate_reward_set, tasks, chunksize=2)
                best = int(candidates[int(np.argmax(rewards))])
                state[best] = 1
                history.append((best, float(np.max(rewards))))
                if (step + 1) % 10 == 0:
                    progress(f"greedy f_r {tuning:.0f} Hz: {step + 1} sites, Jbar(1-16) {history[-1][1]:+.3f} dB")
            order = [site for site, _ in history]
            greedy_states = []
            for occupancy in OCCUPANCIES:
                greedy_state = np.zeros(100, dtype=int); greedy_state[order[:occupancy]] = 1
                greedy_states.append(greedy_state)
            outputs = pool.map(evaluate_full, [(greedy_state, tuning) for greedy_state in greedy_states])
            np.savez(path, order=np.array(order), greedy_reward=np.array([value for _, value in history]),
                     energies=np.stack([item[0] for item in outputs]), states=np.array(greedy_states),
                     identity_residual=np.array([item[2] for item in outputs]))
            for occupancy, greedy_state in zip(OCCUPANCIES, greedy_states):
                stiffness, mass = STATE["resonators"][tuning]
                result = evaluate_layout(precompute, greedy_state, stiffness, mass, RESONATOR_GAMMA)
                np.savez(DATA_DIR / f"narrowband_greedy_n{occupancy}_fr{tuning:.0f}.npz",
                         **{f"{variant}_{name}": values for variant, result_variant in result.items()
                            for name, values in result_variant.items()})

        # 4. leave-one-out importance: top-5 random (by Jbar 1-16) and greedy layouts per occupancy
        bare_radiated = STATE["bare_energies"]["default"][0]
        for tuning in TUNINGS_HZ:
            path = DATA_DIR / f"leave_one_out_fr{tuning:.0f}.npz"
            if path.exists():
                continue
            greedy = np.load(DATA_DIR / f"greedy_fr{tuning:.0f}.npz")
            records = []
            for occupancy_index, occupancy in enumerate(OCCUPANCIES):
                with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                    rewards = mean_reward_from_block(block["energies"], bare_radiated, target_rows(tuning), REWARD_SET)
                    top = np.argsort(rewards)[::-1][:5]
                    layouts = [("random top %d" % (rank + 1), block["states"][index].astype(int),
                                evaluate_reward_set((block["states"][index].astype(int), tuning)))
                               for rank, index in enumerate(top)]
                greedy_state = greedy["states"][occupancy_index]
                layouts.append(("greedy", greedy_state, evaluate_reward_set((greedy_state, tuning))))
                for name, state, reward in layouts:
                    sites = np.flatnonzero(state)
                    tasks = []
                    for site in sites:
                        trial = state.copy(); trial[site] = 0
                        tasks.append((trial, tuning))
                    reduced = pool.map(evaluate_reward_set, tasks, chunksize=2)
                    for site, value in zip(sites, reduced):
                        records.append((occupancy, name, int(site), reward, reward - value))
                progress(f"leave-one-out f_r {tuning:.0f} Hz, N_A {occupancy} done")
            np.savez(path, occupancy=np.array([r[0] for r in records]), layout=np.array([r[1] for r in records]),
                     site=np.array([r[2] for r in records]), reward=np.array([r[3] for r in records]),
                     importance=np.array([r[4] for r in records]))
    progress("study done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("precompute", "preflight", "study", "analysis"))
    parser.add_argument("--chunk-worker", type=int, default=0)
    parser.add_argument("--chunk-workers", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.phase == "precompute":
        phase_precompute(arguments.chunk_worker, arguments.chunk_workers)
    elif arguments.phase == "preflight":
        phase_preflight()
    elif arguments.phase == "study":
        phase_study()
    else:
        from reward_landscape_analysis import run_analysis
        run_analysis()
