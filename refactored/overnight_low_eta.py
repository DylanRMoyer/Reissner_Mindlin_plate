"""Overnight queue of 2026-12-07/08: low plate damping (eta = 0.005), fair-budget optimizer comparison, line load.

Phases (select the plate variant with LANDSCAPE_VARIANT=low_eta; see run_overnight_low_eta.sh):
  preflight        low-eta precompute checks (energy balance <= 1e-8 on the full lattice, input power > 0, modal
                   overlap estimate from the bare input-power peaks, nodal-line guard reported only, timing) and
                   preflight.json with drive-point columns 0-63 + old shaker (same columns as the eta = 0.04 study)
  fair             fair-budget comparison: 50 resonators, single drive points, 4000 reward evaluations per run;
                   random search, greedy then local search, local search with restarts, simulated annealing, genetic
                   algorithm; best value vs evaluations (low_eta: f_r 1.2 / 2.0 kHz x points 40 / 30;
                   default variant: f_r 1.2 kHz x points 40 / 30 as the eta = 0.04 reference)
  line-precompute  multi-excitation precompute with the line load on edge x = 0 as the only excitation
  line-validate    the line column equals compliance_reward's line-load precompute (<= 1e-10), energy balance
  line-study       random layouts (2000 x 10/50/90 % x 1.2/2.0/3.0 kHz), single sites, full lattice, greedy,
                   difficulty measures (1.2 / 2.0 kHz, 10 / 50 resonators)
Reward everywhere: rectified (hinge over G only, lambda_h = 1, tau = 1 dB)."""
import argparse
import json
import multiprocessing
import sys
import time

import numpy as np

import reward_landscape_study as study
from multi_excitation_reward import (evaluate_layout, select_excitations, precompute_multi_excitation, save_precompute,
                                     load_precompute, concatenate_frequency_chunks)
from reward_landscape_analysis import decomposition
from reward_landscape_rectified import per_drive_point, rectified_reward_task
from reward_landscape_difficulty import (reward_of, random_swap, random_state, annealing_task, local_search_task,
                                         walk_task, swap_distance, additivity)
from reward_landscape_study import STATE, OUTPUT_DIR, DATA_DIR, TUNINGS_HZ, OCCUPANCIES, RESONATOR_GAMMA, WORKERS, log

FAIR_DIR = OUTPUT_DIR / "fair_budget"
LINE_DIR = OUTPUT_DIR / "line_load"
FAIR_BUDGET = 4000
FAIR_SEEDS = 3
FAIR_OCCUPANCY = 50
FAIR_SETUPS = {"low_eta": [(1200.0, 40), (1200.0, 30), (2000.0, 40), (2000.0, 30)],
               "default": [(1200.0, 40), (1200.0, 30)]}
STOCHASTIC_ALGORITHMS = ("random_search", "local_restarts", "annealing", "genetic")
LOCAL_PATIENCE = 150
GA_POPULATION, GA_TOURNAMENT, GA_ELITES, GA_MUTATION = 40, 3, 2, 0.5
SEED = 20261209


def load_selected_precompute():
    full, setup = study.load_production_precompute()
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    precompute = select_excitations(full, np.array(preflight["columns"]))
    del full
    return precompute, setup


# --- preflight ---

def modal_density_per_hz(plate):
    """Kirchhoff plate: n = A / 2 sqrt(rho h / D) modes per Hz."""
    young = plate.mu * (3 * plate.lambda_ + 2 * plate.mu) / (plate.lambda_ + plate.mu)
    poisson = plate.lambda_ / (2 * (plate.lambda_ + plate.mu))
    bending = young * plate.thickness ** 3 / (12 * (1 - poisson ** 2))
    return 0.5 * plate.length * plate.width * np.sqrt(plate.rho * plate.thickness / bending)


def phase_preflight():
    full, setup = study.load_production_precompute()
    grid = full.f_values
    weights = study.band_sets(grid)["default"]
    accepted, selection = study.select_drive_points(full, weights)
    columns = np.array(list(range(study.SELECTED_COUNT)) + [study.CANDIDATE_COUNT])
    rejected_in_use = [int(index) for index in selection["rejected_bands"] if int(index) < study.SELECTED_COUNT]
    precompute = select_excitations(full, columns)
    del full
    plate = setup.plate_config
    stiffness, mass = study.resonator_values(plate, 1200.0)
    gates = {}
    result = evaluate_layout(precompute, np.ones(100, dtype=int), stiffness, mass, RESONATOR_GAMMA, include_dissipation=True)
    balance = max(float(np.max(np.abs(values["plate_dissipation"] + values["resonator_dissipation"] - values["input_power"])
                               / values["input_power"])) for values in result.values())
    gates["energy balance (1e-8)"] = balance <= 1e-8
    bare = evaluate_layout(precompute, np.zeros(100, dtype=int), stiffness, mass, include_dissipation=True)["resonator"]
    gates["input power > 0"] = bool(np.all(bare["input_power"] > 0) and all(np.all(v["input_power"] > 0) for v in result.values()))
    bare_balance = float(np.max(np.abs(bare["plate_dissipation"] - bare["input_power"]) / bare["input_power"]))
    gates["bare energy balance (1e-8)"] = bare_balance <= 1e-8
    log(f"energy balance full lattice {balance:.1e}, bare {bare_balance:.1e}; input power positive {gates['input power > 0']}")
    # modal overlap: theory M = eta f n, and resolved peaks of the bare input power per band (median over drive points)
    density = modal_density_per_hz(plate)
    overlap = {}
    input_power = bare["input_power"][:, :study.SELECTED_COUNT]
    is_peak = (input_power[1:-1] > input_power[:-2]) & (input_power[1:-1] > input_power[2:])
    for row, n in enumerate(range(study.BAND_RANGE[0], study.BAND_RANGE[1] + 1)):
        low, high = study.band_edges_hz(n)
        inside = (grid[1:-1] >= low) & (grid[1:-1] < high)
        centre = float(study.band_center_hz(n))
        overlap[f"{centre:.0f}"] = dict(modal_overlap_theory=float(setup.gamma_plate * centre * density),
                                        modes_expected=float(density * (high - low)),
                                        peaks_resolved_median=float(np.median(is_peak[inside].sum(0))))
    log(f"modal density {density:.4f} per Hz; per band (M theory, modes expected, peaks resolved): "
        + ", ".join(f"{k}: {v['modal_overlap_theory']:.2f} / {v['modes_expected']:.0f} / {v['peaks_resolved_median']:.0f}"
                    for k, v in overlap.items()))
    log(f"nodal-line guard (report only): {selection['rejected']} of {study.CANDIDATE_COUNT} candidates would be rejected; "
        f"among columns 0-63: {rejected_in_use}")
    timing = {}
    generator = np.random.default_rng(1)
    for occupancy in (10, 50, 90):
        state = np.zeros(100, dtype=int)
        state[generator.choice(100, occupancy, replace=False)] = 1
        start = time.perf_counter()
        evaluate_layout(precompute, state, stiffness, mass, RESONATOR_GAMMA)
        single = select_excitations(precompute, [40])
        middle = time.perf_counter()
        evaluate_layout(single, state, stiffness, mass, RESONATOR_GAMMA, variants=("resonator",))
        timing[occupancy] = dict(all_65_both_variants=middle - start, single_point=time.perf_counter() - middle)
    log(f"time per layout: {timing}")
    report = dict(selection=selection, accepted_candidates=list(range(study.SELECTED_COUNT)), columns=columns.tolist(),
                  nodal_guard_rejected_in_use=rejected_in_use, drive_points=precompute.excitation_positions.tolist(),
                  reproduction={}, energy_balance_worst=balance, bare_energy_balance_worst=bare_balance,
                  modal_density_per_hz=float(density), modal_overlap=overlap, seconds_per_layout=timing,
                  gamma_plate=setup.gamma_plate, frequencies=len(grid), workers=WORKERS, gates=gates,
                  all_passed=all(gates.values()))
    with open(OUTPUT_DIR / "preflight.json", "w") as handle:
        json.dump(report, handle, indent=2, default=float)
    log("PREFLIGHT PASSED" if report["all_passed"] else f"PREFLIGHT FAILED: {gates}")
    sys.exit(0 if report["all_passed"] else 1)


# --- fair-budget comparison ---

class BudgetExhausted(Exception):
    pass


def budget_evaluator(name, budget):
    history, best = [], [-np.inf, None]

    def evaluate(state):
        if len(history) >= budget:
            raise BudgetExhausted
        value = reward_of(state, name)
        # only complete layouts (FAIR_OCCUPANCY resonators) count as a result: the greedy's partial layouts
        # (1 ... 49 resonators) are evaluated and charged to the budget but cannot be the best design
        if int(np.sum(state)) == FAIR_OCCUPANCY and value > best[0]:
            best[0], best[1] = value, state.copy()
        history.append(best[0])
        return value
    return evaluate, history, best


def run_random_search(evaluate, generator, sigma):
    while True:
        evaluate(random_state(FAIR_OCCUPANCY, generator))


def first_improvement(evaluate, state, value, generator, patience=None):
    failures = 0
    while patience is None or failures < patience:
        trial = random_swap(state, generator)
        trial_value = evaluate(trial)
        if trial_value > value + 1e-9:
            state, value, failures = trial, trial_value, 0
        else:
            failures += 1
    return state, value


def run_greedy_then_local(evaluate, generator, sigma):
    state = np.zeros(100, dtype=int)
    value = -np.inf
    for _ in range(FAIR_OCCUPANCY):
        candidates = np.flatnonzero(state == 0)
        values = [evaluate(np.where(np.arange(100) == site, 1, state)) for site in candidates]
        state = np.where(np.arange(100) == candidates[int(np.argmax(values))], 1, state)
        value = max(values)
    first_improvement(evaluate, state, value, generator)


def run_local_restarts(evaluate, generator, sigma):
    while True:
        state = random_state(FAIR_OCCUPANCY, generator)
        first_improvement(evaluate, state, evaluate(state), generator, LOCAL_PATIENCE)


def run_annealing(evaluate, generator, sigma):
    state = random_state(FAIR_OCCUPANCY, generator)
    value = evaluate(state)
    temperatures = 0.5 * sigma * 0.01 ** (np.arange(FAIR_BUDGET) / (FAIR_BUDGET - 1))
    for temperature in temperatures:
        trial = random_swap(state, generator)
        trial_value = evaluate(trial)
        if trial_value >= value or generator.random() < np.exp((trial_value - value) / temperature):
            state, value = trial, trial_value


def run_genetic(evaluate, generator, sigma):
    """Steady generational GA: tournament selection, crossover keeping the common sites and filling from the union,
    one random swap as mutation with probability GA_MUTATION, GA_ELITES elites."""
    population = [random_state(FAIR_OCCUPANCY, generator) for _ in range(GA_POPULATION)]
    fitness = [evaluate(state) for state in population]
    while True:
        order = np.argsort(fitness)[::-1]
        children = [population[index] for index in order[:GA_ELITES]]
        child_fitness = [fitness[index] for index in order[:GA_ELITES]]
        while len(children) < GA_POPULATION:
            parents = []
            for _ in range(2):
                entrants = generator.choice(GA_POPULATION, GA_TOURNAMENT, replace=False)
                parents.append(population[max(entrants, key=lambda index: fitness[index])])
            common = (parents[0] == 1) & (parents[1] == 1)
            pool_sites = np.flatnonzero(((parents[0] == 1) | (parents[1] == 1)) & ~common)
            child = common.astype(int)
            child[generator.choice(pool_sites, FAIR_OCCUPANCY - common.sum(), replace=False)] = 1
            if generator.random() < GA_MUTATION:
                child = random_swap(child, generator)
            children.append(child)
            child_fitness.append(evaluate(child))
        population, fitness = children, child_fitness


ALGORITHMS = dict(random_search=run_random_search, greedy_then_local=run_greedy_then_local,
                  local_restarts=run_local_restarts, annealing=run_annealing, genetic=run_genetic)


def fair_task(task):
    algorithm, name, seed, sigma = task
    evaluate, history, best = budget_evaluator(name, FAIR_BUDGET)
    start = time.perf_counter()
    try:
        ALGORITHMS[algorithm](evaluate, np.random.default_rng(seed), sigma)
    except BudgetExhausted:
        pass
    return dict(algorithm=algorithm, name=name, seed=seed, history=np.array(history, dtype=np.float32),
                best_value=float(best[0]), best_state=best[1], seconds=time.perf_counter() - start)


def phase_fair():
    FAIR_DIR.mkdir(parents=True, exist_ok=True)
    precompute, setup = load_selected_precompute()
    study.initialize_worker_state(precompute, setup.plate_config, precompute.f_values)
    bare_radiated = STATE["bare_energies"]["default"][0]
    setups = FAIR_SETUPS[study.VARIANT]
    STATE["candidates"] = {}
    tasks, reference = [], {}
    for tuning, column in setups:
        name = f"e{column}_fr{tuning:.0f}"
        STATE["candidates"][name] = dict(columns=np.array([column]), tuning=tuning,
                                         precompute=select_excitations(precompute, [column]))
        with np.load(DATA_DIR / f"random_n{FAIR_OCCUPANCY}_fr{tuning:.0f}.npz") as block:
            values = per_drive_point(block["energies"], bare_radiated, tuning)[0][:, column]
        reference[name] = dict(random_median=float(np.median(values)), random_std=float(values.std()),
                               random_max=float(values.max()))
        tasks.append(("greedy_then_local", name, SEED, reference[name]["random_std"]))
        tasks += [(algorithm, name, SEED + 100 * seed + index, reference[name]["random_std"])
                  for index, algorithm in enumerate(STOCHASTIC_ALGORITHMS) for seed in range(FAIR_SEEDS)]
    log(f"fair-budget comparison ({study.VARIANT}): {len(tasks)} runs x {FAIR_BUDGET} evaluations on {WORKERS} workers")
    start = time.perf_counter()
    results = []
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        for result in pool.imap_unordered(fair_task, tasks):
            results.append(result)
            log(f"  {result['name']} {result['algorithm']} seed {result['seed']}: best {result['best_value']:+.3f} dB "
                f"({result['seconds'] / 60:.1f} min); {len(results)}/{len(tasks)} done, "
                f"{(time.perf_counter() - start) / 60:.0f} min elapsed")
    summary = dict(variant=study.VARIANT, budget=FAIR_BUDGET, occupancy=FAIR_OCCUPANCY, setups={})
    for tuning, column in setups:
        name = f"e{column}_fr{tuning:.0f}"
        runs = [result for result in results if result["name"] == name]
        best_known = max(result["best_value"] for result in runs)
        entry = dict(reference[name], best_known=best_known, algorithms={})
        for algorithm in ALGORITHMS:
            chosen = [result for result in runs if result["algorithm"] == algorithm]
            reach = []
            for result in chosen:
                hits = np.flatnonzero(result["history"] >= best_known - 0.1)
                reach.append(int(hits[0]) + 1 if len(hits) else None)
            entry["algorithms"][algorithm] = dict(
                best_values=[result["best_value"] for result in chosen],
                mean_best=float(np.mean([result["best_value"] for result in chosen])),
                gap_to_best_known=float(best_known - np.mean([result["best_value"] for result in chosen])),
                evaluations_to_within_0p1_db=reach,
                best_at_evaluations={str(count): float(np.mean([result["history"][min(count, len(result["history"])) - 1]
                                                                for result in chosen]))
                                     for count in (250, 500, 1000, 2000, 4000)})
        summary["setups"][name] = entry
    with open(FAIR_DIR / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    np.savez(FAIR_DIR / "runs.npz", **{f"{r['name']}_{r['algorithm']}_{r['seed']}": r["history"] for r in results},
             **{f"state_{r['name']}_{r['algorithm']}_{r['seed']}": r["best_state"] for r in results})
    log("fair-budget comparison done")


# --- line load ---

def line_setup_and_vector():
    from line_load import build_line_load_vector
    grid = study.production_grid()
    setup = study.build_production_setup(grid)
    load = build_line_load_vector(setup.domain, setup.function_space, setup.plate_config)
    return grid, setup, np.asarray(load, dtype=float)


def line_chunk_paths(grid, key):
    count = int(np.ceil(len(grid) / study.CHUNK_SIZE))
    return [LINE_DIR / "precompute" / f"chunk_{index:02d}_of_{count:02d}_{key}.npz" for index in range(count)]


def line_key(setup, grid, sites):
    from sweep_cache import make_cache_key
    from parameter_study import radiation_cache_settings
    return make_cache_key(plate_config=setup.plate_config, grid=np.asarray(grid), gamma_plate=setup.gamma_plate,
                          shear_quadrature_degree=setup.shear_quadrature_degree, site_positions=sites,
                          excitation="line load, edge x = 0, LineLoadParameters()", **radiation_cache_settings(setup),
                          precompute_code_version="multi_excitation_v1_line")


def phase_line_precompute(chunk_worker, chunk_workers):
    grid, setup, load = line_setup_and_vector()
    sites = study.site_positions_of(setup.plate_config)
    key, blob = line_key(setup, grid, sites)
    paths = line_chunk_paths(grid, key)
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    for index, path in enumerate(paths):
        if index % chunk_workers != chunk_worker or path.exists():
            continue
        chunk_grid = grid[index * study.CHUNK_SIZE:(index + 1) * study.CHUNK_SIZE]
        start = time.perf_counter()
        precompute, timings = precompute_multi_excitation(setup, chunk_grid, sites, np.empty((0, 2)),
                                                          include_dissipation=True, verbose=False,
                                                          excitation_load_vectors=load[:, None])
        save_precompute(path, precompute, blob)
        log(f"  line chunk {index + 1}/{len(paths)} ({chunk_grid[0]:.0f}-{chunk_grid[-1]:.0f} Hz): "
            f"{(time.perf_counter() - start) / 60:.1f} min ({timings['per_frequency_s']:.1f} s per frequency)")


def load_line_precompute():
    grid, setup, _ = line_setup_and_vector()
    sites = study.site_positions_of(setup.plate_config)
    key, _ = line_key(setup, grid, sites)
    paths = line_chunk_paths(grid, key)
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"line precompute chunks missing: {missing}")
    return concatenate_frequency_chunks([load_precompute(path) for path in paths]), setup


def phase_line_validate():
    from compliance_reward import precompute_compliance
    _, setup, load = line_setup_and_vector()
    grid = np.geomspace(500.0, 5000.0, 6)
    sites = study.site_positions_of(setup.plate_config)
    multi, _ = precompute_multi_excitation(setup, grid, sites, np.empty((0, 2)), include_dissipation=True,
                                           verbose=False, excitation_load_vectors=load[:, None])
    single, _ = precompute_compliance(setup, grid, sites, verbose=False, excitation_load_vector=load)
    relative = lambda a, b: float(np.max(np.abs(a - b)) / np.max(np.abs(b)))
    errors = dict(radiated_power_bare=relative(multi.radiated_power_bare[:, 0], single.radiated_power_bare),
                  bare_deflection_at_sites=relative(multi.bare_deflection_at_sites[:, 0], single.bare_deflection_at_sites),
                  radiation_cross_term=relative(multi.radiation_cross_term[:, 0], single.radiation_cross_term),
                  compliance_matrix=relative(multi.compliance_matrix, single.compliance_matrix),
                  radiation_coupling_matrix=relative(multi.radiation_coupling_matrix, single.radiation_coupling_matrix))
    stiffness, mass = study.resonator_values(setup.plate_config, 1200.0)
    balance = 0.0
    positive = True
    for state in (np.ones(100, dtype=int), np.zeros(100, dtype=int), (np.arange(100) % 3 == 0).astype(int)):
        result = evaluate_layout(multi, state, stiffness, mass, RESONATOR_GAMMA, include_dissipation=True)
        for values in result.values():
            balance = max(balance, float(np.max(np.abs(values["plate_dissipation"] + values["resonator_dissipation"]
                                                       - values["input_power"]) / values["input_power"])))
            positive = positive and bool(np.all(values["input_power"] > 0))
    gates = {"line column = compliance_reward line precompute (1e-10)": max(errors.values()) <= 1e-10,
             "energy balance (1e-8)": balance <= 1e-8, "input power > 0": positive}
    report = dict(errors=errors, energy_balance=balance, gates=gates, all_passed=all(gates.values()))
    LINE_DIR.mkdir(parents=True, exist_ok=True)
    with open(LINE_DIR / "line_validation.json", "w") as handle:
        json.dump(report, handle, indent=2)
    log(f"line validation: {errors}, energy balance {balance:.1e}, input power > 0 {positive} -> "
        f"{'PASSED' if report['all_passed'] else 'FAILED'}")
    sys.exit(0 if report["all_passed"] else 1)


def line_full_task(task):
    """Band energies (4, n_bands, 1) [rad A, in A, rad M, in M] of one layout under the line load."""
    state, tuning = task
    stiffness, mass = STATE["resonators"][tuning]
    result = evaluate_layout(STATE["precompute"], np.asarray(state), stiffness, mass, RESONATOR_GAMMA)
    weights = STATE["sets"]["default"]
    return np.stack([weights @ result["resonator"]["radiated_power"], weights @ result["resonator"]["input_power"],
                     weights @ result["rigid"]["radiated_power"], weights @ result["rigid"]["input_power"]]).astype(np.float32)


def initialize_line_state(precompute, plate_config):
    """study.initialize_worker_state without the drive-point subset 1-16 (the line load is the only excitation)."""
    sets = study.band_sets(precompute.f_values)
    STATE.update(precompute=precompute, sets=sets,
                 resonators={tuning: study.resonator_values(plate_config, tuning) for tuning in TUNINGS_HZ})
    bare = evaluate_layout(precompute, np.zeros(100, dtype=int), 1.0, 1.0)["resonator"]
    STATE["bare_power"] = bare
    STATE["bare_energies"] = {name: (weights @ bare["radiated_power"], weights @ bare["input_power"])
                              for name, weights in sets.items()}


def phase_line_study():
    precompute, setup = load_line_precompute()
    initialize_line_state(precompute, setup.plate_config)
    STATE["filtered_reward"] = np.array([0])
    STATE["filtered_precompute"] = precompute
    STATE["candidates"] = {f"line_{tuning:.0f}": dict(columns=np.array([0]), tuning=tuning, precompute=precompute)
                           for tuning in TUNINGS_HZ}
    bare = (STATE["bare_energies"]["default"][0], STATE["bare_energies"]["default"][1])
    data_dir = LINE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    start = time.perf_counter()
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        for tuning in TUNINGS_HZ:
            rows = study.target_rows(tuning)
            entry = dict(occupancies={})
            singles = [np.eye(100, dtype=int)[site] for site in range(100)] + [np.ones(100, dtype=int)]
            special = np.stack(pool.map(line_full_task, [(state, tuning) for state in singles], chunksize=4))
            single_rewards = per_drive_point(special[:100], bare[0], tuning)[0][:, 0]
            full_reward = float(per_drive_point(special[100:], bare[0], tuning)[0][0, 0])
            entry["full_lattice"] = dict(reward=full_reward, decomposition=decomposition(special[100], bare, rows, np.array([0])))
            entry["single_site"] = dict(best_site=int(np.argmax(single_rewards)), best_reward=float(single_rewards.max()),
                                        median_reward=float(np.median(single_rewards)), rewards=single_rewards.tolist())
            # greedy (nested to 90 sites) on the line-load reward
            state, order, history = np.zeros(100, dtype=int), [], []
            for _ in range(max(OCCUPANCIES)):
                candidates = np.flatnonzero(state == 0)
                values = pool.map(rectified_reward_task,
                                  [(np.where(np.arange(100) == site, 1, state), tuning) for site in candidates], chunksize=2)
                best = int(candidates[int(np.argmax(values))])
                state[best] = 1
                order.append(best); history.append(float(np.max(values)))
            greedy_states = [np.isin(np.arange(100), order[:occupancy]).astype(int) for occupancy in OCCUPANCIES]
            greedy_energies = np.stack(pool.map(line_full_task, [(greedy_state, tuning) for greedy_state in greedy_states]))
            np.savez(data_dir / f"special_greedy_fr{tuning:.0f}.npz", special=special, greedy_order=np.array(order),
                     greedy_reward=np.array(history), greedy_states=np.array(greedy_states), greedy_energies=greedy_energies)
            for index, occupancy in enumerate(OCCUPANCIES):
                states = study.random_layouts(occupancy)
                energies = np.stack(pool.map(line_full_task, [(layout, tuning) for layout in states], chunksize=4))
                np.savez(data_dir / f"random_n{occupancy}_fr{tuning:.0f}.npz", energies=energies, states=states)
                rewards, target, _ = per_drive_point(energies, bare[0], tuning)
                rewards, target = rewards[:, 0], target[:, 0]
                greedy_reward = float(per_drive_point(greedy_energies[index][None], bare[0], tuning)[0][0, 0])
                item = dict(reward_quantiles={q: float(np.quantile(rewards, q)) for q in (0.0, 0.05, 0.5, 0.95, 0.99, 1.0)},
                            share_positive=float(np.mean(rewards > 0)), il_T_median=float(np.median(target)),
                            random_std=float(rewards.std()), greedy_reward=greedy_reward,
                            greedy_headroom_db=greedy_reward - float(np.median(rewards)),
                            greedy_headroom_sigma=(greedy_reward - float(np.median(rewards))) / float(rewards.std()),
                            greedy_sites=np.flatnonzero(greedy_states[index]).tolist(),
                            greedy_decomposition=decomposition(greedy_energies[index], bare, rows, np.array([0])))
                if tuning in (1200.0, 2000.0) and occupancy in (10, 50):
                    item["difficulty"] = line_difficulty(pool, f"line_{tuning:.0f}", occupancy, states, rewards,
                                                         greedy_states[index], greedy_reward)
                entry["occupancies"][occupancy] = item
                log(f"line f_r {tuning:.0f} Hz, N_A {occupancy}: median {item['reward_quantiles'][0.5]:+.2f}, greedy "
                    f"{greedy_reward:+.2f} dB ({item['greedy_headroom_sigma']:.1f} sigma); "
                    f"{(time.perf_counter() - start) / 60:.0f} min")
            summary[f"{tuning:.0f}"] = entry
            with open(LINE_DIR / "summary.json", "w") as handle:
                json.dump(summary, handle, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    log("line study done")


def line_difficulty(pool, name, occupancy, states, random_values, greedy_state, greedy_value):
    """The measures of reward_landscape_difficulty.py for the line load (same budgets)."""
    from reward_landscape_difficulty import SA_RUNS, LOCAL_RUNS, WALKS
    from scipy.stats import spearmanr
    spread, median = float(random_values.std()), float(np.median(random_values))
    annealing = pool.map(annealing_task, [(name, occupancy, 0.5 * spread, SEED + 1000 * occupancy + run)
                                          for run in range(SA_RUNS)], chunksize=1)
    local = pool.map(local_search_task, [(name, occupancy, SEED + 5000 + 1000 * occupancy + run)
                                         for run in range(LOCAL_RUNS)], chunksize=1)
    walks = pool.map(walk_task, [(name, occupancy, SEED + 9000 + 1000 * occupancy + run) for run in range(WALKS)])
    candidates = [(greedy_value, greedy_state)] + [(r[1], r[0]) for r in annealing] + [(r[1], r[0]) for r in local]
    best_value, best_state = max(candidates, key=lambda pair: pair[0])
    local_values = np.array([r[1] for r in local])
    end_states = np.vstack([np.array([r[0] for r in local]), np.array([r[0] for r in annealing])])
    end_values = np.concatenate([local_values, [r[1] for r in annealing]])
    distances = swap_distance(end_states, best_state)
    lag1 = float(np.mean([np.corrcoef(walk[:-1], walk[1:])[0, 1] for walk in walks]))
    r_squared, _ = additivity(states, random_values, np.random.default_rng(SEED))
    return dict(headroom_sigma=float((best_value - median) / spread), headroom_db=float(best_value - median),
                greedy_gap_to_best_db=float(best_value - greedy_value), annealing_best=[float(r[1]) for r in annealing],
                local_values=local_values.tolist(), local_distinct=len({tuple(r[0]) for r in local}),
                local_spread_db=float(local_values.std()), local_gap_to_best_db=float(best_value - np.median(local_values)),
                fitness_distance_spearman=float(spearmanr(end_values, distances).statistic) if np.ptp(distances) > 0 else None,
                additivity_r2=r_squared, walk_correlation_length=float(-1 / np.log(lag1)) if 0 < lag1 < 1 else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True,
                        choices=("preflight", "fair", "line-precompute", "line-validate", "line-study"))
    parser.add_argument("--chunk-worker", type=int, default=0)
    parser.add_argument("--chunk-workers", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.phase == "preflight":
        phase_preflight()
    elif arguments.phase == "fair":
        phase_fair()
    elif arguments.phase == "line-precompute":
        phase_line_precompute(arguments.chunk_worker, arguments.chunk_workers)
    elif arguments.phase == "line-validate":
        phase_line_validate()
    else:
        phase_line_study()
