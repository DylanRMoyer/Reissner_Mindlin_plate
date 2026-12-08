"""Landscape difficulty measures (2026-12-07): is a reward setup a useful benchmark for comparing optimizers?

Candidates (rectified reward: hinge over G only, lambda_h = 1, tau = 1 dB; drive points outside r_nf(1.2 kHz)):
  single_1200: single drive point "center" (stored column 40) at f_r = 1.2 kHz
  single_2000: the same drive point at f_r = 2.0 kHz
  average_1200: mean over the 13 filtered reward drive points at f_r = 1.2 kHz
each at 10 and 50 resonators (fixed count, so all moves are swaps: one resonator moves to an empty site).

Measures per candidate and occupancy:
  headroom   (best known - median random) / std random, from the 10,000 stored random layouts
  SA         8 simulated-annealing runs, 2000 swap evaluations each, T from 0.5 to 0.005 std random (geometric);
             best SA vs greedy: if greedy is within ~0.1 dB of the best found, the problem is easy
  local      14 first-improvement swap searches from random layouts, stopped after 150 consecutive failed
             random swaps (approximate local optima) or 1500 evaluations: number of distinct optima, spread of values
  additivity R^2 on 2000 held-out random layouts of a linear model J = b + sum_k w_k x_k fitted on 8000
  FDC        Spearman correlation between J and the swap distance to the best known layout, over the local optima
             and the SA end points (fitness-distance correlation, Jones & Forrest 1995; strongly negative = easy)
  walk       autocorrelation of J along 2 random swap walks of 600 steps; correlation length -1 / ln(rho_1)

Run (from refactored/): OMP_NUM_THREADS=1 python -u reward_landscape_difficulty.py
Output: results/reward_landscape/difficulty/ (summary.json, runs.npz, progress.log)."""
import json
import multiprocessing
import time

import numpy as np
from scipy.stats import spearmanr

import reward_landscape_study as study
from multi_excitation_reward import evaluate_layout, select_excitations
from reward_landscape_analysis import near_field_radius
from reward_landscape_rectified import per_drive_point, drive_point_filter, guard_rows, RECTIFIED_DATA
from reward_landscape_single_point import SINGLE_DATA
from reward_landscape_study import STATE, DATA_DIR, OUTPUT_DIR, OCCUPANCIES, RESONATOR_GAMMA, WORKERS, \
    reward_from_energies, target_rows

DIFFICULTY_DIR = OUTPUT_DIR / "difficulty"
SINGLE_COLUMN = 40
OCCUPANCIES_STUDIED = (10, 50)
SA_RUNS, SA_STEPS = 8, 2000
LOCAL_RUNS, LOCAL_PATIENCE, LOCAL_BUDGET = 14, 150, 1500
WALKS, WALK_STEPS = 2, 600
SEED = 20261208


def candidates(sets):
    if study.VARIANT == "low_eta":   # overnight queue 2026-12-07: single points "center" and "corner region"
        return {f"{label}_{tuning}": dict(columns=np.array([column]), tuning=float(tuning),
                                          greedy_file=SINGLE_DATA / f"greedy_e{column}_fr{tuning}.npz")
                for label, column in (("center", SINGLE_COLUMN), ("corner", 36)) for tuning in (1200, 2000, 3000)}
    return {"single_1200": dict(columns=np.array([SINGLE_COLUMN]), tuning=1200.0,
                                greedy_file=SINGLE_DATA / f"greedy_e{SINGLE_COLUMN}_fr1200.npz"),
            "single_2000": dict(columns=np.array([SINGLE_COLUMN]), tuning=2000.0,
                                greedy_file=SINGLE_DATA / f"greedy_e{SINGLE_COLUMN}_fr2000.npz"),
            "average_1200": dict(columns=sets["reward"], tuning=1200.0, greedy_file=RECTIFIED_DATA / "greedy_fr1200.npz")}


def reward_of(state, name):
    """Rectified Jbar of a layout for one candidate (worker side; STATE prepared before the fork)."""
    candidate = STATE["candidates"][name]
    stiffness, mass = STATE["resonators"][candidate["tuning"]]
    power = evaluate_layout(candidate["precompute"], np.asarray(state), stiffness, mass, RESONATOR_GAMMA,
                            variants=("resonator",))["resonator"]["radiated_power"]
    bare = STATE["bare_energies"]["default"][0][:, candidate["columns"]]
    return float(reward_from_energies(bare, STATE["sets"]["default"] @ power, target_rows(candidate["tuning"]),
                                      penalty_rows=guard_rows(candidate["tuning"]))[0].mean())


def random_swap(state, generator):
    trial = state.copy()
    trial[generator.choice(np.flatnonzero(state == 1))] = 0
    trial[generator.choice(np.flatnonzero(state == 0))] = 1
    return trial


def random_state(occupancy, generator):
    state = np.zeros(100, dtype=int)
    state[generator.choice(100, occupancy, replace=False)] = 1
    return state


def annealing_task(task):
    name, occupancy, temperature_start, seed = task
    generator = np.random.default_rng(seed)
    state = random_state(occupancy, generator)
    value = reward_of(state, name)
    best_state, best_value = state.copy(), value
    temperatures = temperature_start * (0.01 ** (np.arange(SA_STEPS) / (SA_STEPS - 1)))
    history = np.empty(SA_STEPS)
    for step, temperature in enumerate(temperatures):
        trial = random_swap(state, generator)
        trial_value = reward_of(trial, name)
        if trial_value >= value or generator.random() < np.exp((trial_value - value) / temperature):
            state, value = trial, trial_value
            if value > best_value:
                best_state, best_value = state.copy(), value
        history[step] = best_value
    return best_state, best_value, history


def local_search_task(task):
    name, occupancy, seed = task
    generator = np.random.default_rng(seed)
    state = random_state(occupancy, generator)
    value = reward_of(state, name)
    start_value, failures, evaluations = value, 0, 1
    while failures < LOCAL_PATIENCE and evaluations < LOCAL_BUDGET:
        trial = random_swap(state, generator)
        trial_value = reward_of(trial, name)
        evaluations += 1
        if trial_value > value + 1e-9:
            state, value, failures = trial, trial_value, 0
        else:
            failures += 1
    return state, value, start_value, evaluations


def walk_task(task):
    name, occupancy, seed = task
    generator = np.random.default_rng(seed)
    state = random_state(occupancy, generator)
    values = []
    for _ in range(WALK_STEPS):
        values.append(reward_of(state, name))
        state = random_swap(state, generator)
    return np.array(values)


def swap_distance(states, reference):
    return np.abs(np.asarray(states) - reference).sum(-1) // 2


def additivity(states, values, generator):
    order = generator.permutation(len(values))
    split = int(0.8 * len(values))                      # 8000 / 2000 for 10,000 layouts
    train, test = order[:split], order[split:]
    design = np.column_stack([np.ones(len(values)), states.astype(float)])
    weights = np.linalg.lstsq(design[train], values[train], rcond=None)[0]
    residual = values[test] - design[test] @ weights
    return float(1 - residual.var() / values[test].var()), weights[1:]


def main():
    DIFFICULTY_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def log(message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] (+{(time.perf_counter() - start) / 60:.1f} min) {message}"
        print(line, flush=True)
        with open(DIFFICULTY_DIR / "progress.log", "a") as handle:
            handle.write(line + "\n")

    bare_file = np.load(DATA_DIR / "bare.npz")
    bare_radiated = bare_file["energies_default"][0]
    sets = drive_point_filter(bare_file["drive_points"][:64], bare_file["site_positions"], near_field_radius(1200.0))
    chosen = candidates(sets)
    full, setup = study.load_production_precompute()
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    precompute = select_excitations(full, np.array(preflight["columns"]))
    del full
    study.initialize_worker_state(precompute, setup.plate_config, precompute.f_values)
    STATE["candidates"] = {name: dict(columns=item["columns"], tuning=item["tuning"],
                                      precompute=select_excitations(precompute, item["columns"]))
                           for name, item in chosen.items()}
    generator = np.random.default_rng(SEED)
    summary, runs = {}, {}
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        for name, item in chosen.items():
            summary[name] = {}
            greedy = np.load(item["greedy_file"])
            for occupancy in OCCUPANCIES_STUDIED:
                key = f"{name}_n{occupancy}"
                with np.load(DATA_DIR / f"random_n{occupancy}_fr{item['tuning']:.0f}.npz") as block:
                    matrix = per_drive_point(block["energies"], bare_radiated, item["tuning"])[0]
                    states = block["states"].astype(int)
                random_values = matrix[:, item["columns"]].mean(1)
                spread, median = float(random_values.std()), float(np.median(random_values))
                greedy_state = greedy["states"][OCCUPANCIES.index(occupancy)]
                greedy_value = pool.apply(reward_of, (greedy_state, name))
                tasks_sa = [(name, occupancy, 0.5 * spread, SEED + 1000 * occupancy + run) for run in range(SA_RUNS)]
                annealing = pool.map(annealing_task, tasks_sa, chunksize=1)
                log(f"{key}: SA done, best {max(r[1] for r in annealing):+.3f} dB, greedy {greedy_value:+.3f} dB")
                tasks_local = [(name, occupancy, SEED + 5000 + 1000 * occupancy + run) for run in range(LOCAL_RUNS)]
                local = pool.map(local_search_task, tasks_local, chunksize=1)
                walks = pool.map(walk_task, [(name, occupancy, SEED + 9000 + 1000 * occupancy + run) for run in range(WALKS)])
                log(f"{key}: local search and walks done")
                candidates_best = [(greedy_value, greedy_state)] + [(r[1], r[0]) for r in annealing] + [(r[1], r[0]) for r in local]
                best_value, best_state = max(candidates_best, key=lambda pair: pair[0])
                local_values = np.array([r[1] for r in local])
                local_states = np.array([r[0] for r in local])
                distinct = len({tuple(state) for state in local_states})
                end_states = np.vstack([local_states, np.array([r[0] for r in annealing])])
                end_values = np.concatenate([local_values, [r[1] for r in annealing]])
                distances = swap_distance(end_states, best_state)
                fdc = float(spearmanr(end_values, distances).statistic) if np.ptp(distances) > 0 else float("nan")
                r_squared, site_weights = additivity(states, random_values, generator)
                lag1 = float(np.mean([np.corrcoef(walk[:-1], walk[1:])[0, 1] for walk in walks]))
                summary[name][occupancy] = dict(
                    random_median=median, random_std=spread, random_max=float(random_values.max()),
                    greedy=greedy_value, best_known=float(best_value),
                    headroom_sigma=float((best_value - median) / spread),
                    greedy_headroom_sigma=float((greedy_value - median) / spread),
                    annealing_best=[float(r[1]) for r in annealing], greedy_gap_to_best_db=float(best_value - greedy_value),
                    local_values=local_values.tolist(), local_distinct=distinct, local_start_values=[float(r[2]) for r in local],
                    local_evaluations=[int(r[3]) for r in local],
                    local_spread_db=float(local_values.std()), local_gap_to_best_db=float(best_value - np.median(local_values)),
                    local_distance_to_best=swap_distance(local_states, best_state).tolist(),
                    fitness_distance_spearman=fdc, additivity_r2=r_squared,
                    walk_lag1=lag1, walk_correlation_length=float(-1 / np.log(lag1)) if 0 < lag1 < 1 else float("nan"),
                    best_sites=np.flatnonzero(best_state).tolist())
                runs[f"{key}_annealing_history"] = np.array([r[2] for r in annealing])
                runs[f"{key}_walks"] = np.array(walks)
                runs[f"{key}_site_weights"] = site_weights
                item_summary = summary[name][occupancy]
                log(f"{key}: headroom {item_summary['headroom_sigma']:.1f} sigma (greedy {item_summary['greedy_headroom_sigma']:.1f}), "
                    f"greedy gap {item_summary['greedy_gap_to_best_db']:+.3f} dB, local optima {distinct}/{LOCAL_RUNS} "
                    f"spread {item_summary['local_spread_db']:.3f} dB, FDC {fdc:+.2f}, R2 {r_squared:.2f}, "
                    f"walk length {item_summary['walk_correlation_length']:.1f}")
                with open(DIFFICULTY_DIR / "summary.json", "w") as handle:
                    json.dump(summary, handle, indent=2)
                np.savez(DIFFICULTY_DIR / "runs.npz", **runs)
    log("done")


if __name__ == "__main__":
    main()
