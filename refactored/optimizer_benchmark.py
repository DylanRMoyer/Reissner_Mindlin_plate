"""T3 (2026-12-15): resumable fair-budget optimizer runs for single drive points at low plate damping (eta = 0.005).

Extends the fair-budget comparison of overnight_low_eta.py (same reward, same move, same greedy and local search) by
  - parameters for simulated annealing and the genetic algorithm (defaults = the old settings),
  - a log of every evaluation (layout bits + reward) per run. An interrupted run is resumed by replaying the algorithm with
    the same seed: logged evaluations are read instead of computed, and every replayed layout is compared with the log,
  - a memory of evaluated layouts within a run: a repeated layout costs budget as before, but no computing time.
Phases: smoke (checks and speed), queue (the runs of one night, see night_tasks). Starting a queue again resumes it:
finished runs are skipped, interrupted ones continue from their log. stop_optimizer_queue.sh stops a running queue.

Criterion (5), agreed with Dylan on 2026-12-15 before any comparison run: a setup (drive point x tuning) passes if its best
algorithm (highest mean final J over 10 seeds) beats at least two of the other three by >= 0.2 dB with confidence
intervals that exclude zero (97.5 % level, corrected for the 6 pairs per setup). Met: >= 3 of 4 setups pass. Undecided
(intervals too wide): 10 more seeds, once, then the final verdict at the same level. Random search does not count.

Run (from refactored/): LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1 python -u optimizer_benchmark.py --phase smoke
Output: results/optimizer_benchmark/smoke/ (summary.json, run logs *.bin)."""
import argparse
import fcntl
import json
import multiprocessing
import os
import signal
import time

import numpy as np

import overnight_low_eta as previous
import reward_landscape_study as study
from multi_excitation_reward import select_excitations
from overnight_low_eta import BudgetExhausted, run_greedy_then_local, run_local_restarts, run_random_search
from reward_landscape_difficulty import random_state, random_swap, reward_of
from reward_landscape_rectified import per_drive_point
from reward_landscape_study import STATE, WORKERS, log

OUTPUT_DIR = study.CACHE_DIR / "optimizer_benchmark"
PREVIOUS_RUNS = study.CACHE_DIR / "reward_landscape_low_eta" / "fair_budget" / "runs.npz"
OCCUPANCY = 50
BUDGET = 20000
COMPARISON_COLUMNS = (40, 30)      # plate center, near the old shaker
TUNING_COLUMN = 22                 # (0.699, 0.602) m, 6.8 cm from the nearest site; not part of the comparison
RECORD = np.dtype([("layout", np.uint8, 13), ("reward", np.float64)])   # 100 bits packed in 13 bytes
FLUSH_INTERVAL = 10

ANNEALING_SETTINGS = {f"annealing_start{start}_end{end}": dict(start_factor=start, end_factor=end)
                      for start in (0.5, 0.2, 1.0) for end in (0.005, 0.02)}
GENETIC_SETTINGS = {
    "genetic_pop40_generational": dict(population_size=40),
    "genetic_pop100_generational": dict(population_size=100),
    "genetic_pop40_plus": dict(population_size=40, replacement="plus"),
    "genetic_pop100_plus": dict(population_size=100, replacement="plus"),
    "genetic_pop100_tournament2": dict(population_size=100, tournament_size=2),
    "genetic_pop100_mutation1": dict(population_size=100, mutation_probability=1.0)}

# settings chosen by the tuning of 2026-12-15/16 at 1.2 kHz (highest mean final J over 3 seeds), used in the comparison
TUNED_ANNEALING_1200 = dict(start_factor=0.2, end_factor=0.005)
TUNED_GENETIC_1200 = dict(population_size=200, tournament_size=2, replacement="plus")
# the three best settings per algorithm at 1.2 kHz, tested again at 2.0 kHz
CANDIDATES_2000 = {
    "annealing_start0.2_end0.005": ("annealing", TUNED_ANNEALING_1200),
    "annealing_start0.1_end0.005": ("annealing", dict(start_factor=0.1, end_factor=0.005)),
    "annealing_start0.05_end0.005": ("annealing", dict(start_factor=0.05, end_factor=0.005)),
    "genetic_pop200_tournament2_plus": ("genetic", TUNED_GENETIC_1200),
    "genetic_pop100_tournament2": ("genetic", dict(population_size=100, tournament_size=2)),
    "genetic_pop100_plus": ("genetic", dict(population_size=100, replacement="plus"))}


# --- algorithms ---

def run_annealing(evaluate, generator, sigma, budget, start_factor=0.5, end_factor=0.005):
    """One random swap per step, geometric cooling from start_factor * sigma to end_factor * sigma over the budget."""
    state = random_state(OCCUPANCY, generator)
    value = evaluate(state)
    temperatures = start_factor * sigma * (end_factor / start_factor) ** (np.arange(budget) / (budget - 1))
    for temperature in temperatures:
        trial = random_swap(state, generator)
        trial_value = evaluate(trial)
        if trial_value >= value or generator.random() < np.exp((trial_value - value) / temperature):
            state, value = trial, trial_value


def crossover(first_parent, second_parent, generator):
    """Keep the common sites, fill up from the sites that only one parent occupies."""
    common = (first_parent == 1) & (second_parent == 1)
    pool_sites = np.flatnonzero(((first_parent == 1) | (second_parent == 1)) & ~common)
    child = common.astype(int)
    child[generator.choice(pool_sites, OCCUPANCY - common.sum(), replace=False)] = 1
    return child


def best_distinct(population, fitness, count):
    """The count best layouts without duplicates (duplicates only fill up if there are too few distinct ones)."""
    order = np.argsort(fitness)[::-1]
    seen, distinct, repeated = set(), [], []
    for index in order:
        key = np.packbits(population[index]).tobytes()
        (repeated if key in seen else distinct).append(index)
        seen.add(key)
    chosen = (distinct + repeated)[:count]
    return [population[index] for index in chosen], [fitness[index] for index in chosen]


def run_genetic(evaluate, generator, sigma, budget, population_size=40, tournament_size=3, elites=2,
                mutation_probability=0.5, replacement="generational"):
    """generational: the elites and the children form the next population (the old setting).
    plus: the best population_size distinct layouts of parents and children survive."""
    population = [random_state(OCCUPANCY, generator) for _ in range(population_size)]
    fitness = [evaluate(state) for state in population]
    while True:
        children, child_fitness = [], []
        for _ in range(population_size - elites):
            parents = []
            for _ in range(2):
                entrants = generator.choice(population_size, tournament_size, replace=False)
                parents.append(population[max(entrants, key=lambda index: fitness[index])])
            child = crossover(parents[0], parents[1], generator)
            if generator.random() < mutation_probability:
                child = random_swap(child, generator)
            children.append(child)
            child_fitness.append(evaluate(child))
        if replacement == "plus":
            population, fitness = best_distinct(population + children, fitness + child_fitness, population_size)
        else:
            order = np.argsort(fitness)[::-1][:elites]
            population, fitness = ([population[index] for index in order] + children,
                                   [fitness[index] for index in order] + child_fitness)


def run_algorithm(algorithm, evaluate, seed, sigma, budget, parameters):
    generator = np.random.default_rng(seed)
    try:
        if algorithm == "annealing":
            run_annealing(evaluate, generator, sigma, budget, **parameters)
        elif algorithm == "genetic":
            run_genetic(evaluate, generator, sigma, budget, **parameters)
        else:
            dict(greedy_then_local=run_greedy_then_local, local_restarts=run_local_restarts,
                 random_search=run_random_search)[algorithm](evaluate, generator, sigma)
    except BudgetExhausted:
        pass


# --- resumable evaluation log ---

def read_log(path):
    """All complete records; a record cut off by an interruption is ignored."""
    if not path.exists():
        return np.empty(0, dtype=RECORD)
    data = path.read_bytes()
    return np.frombuffer(data[:len(data) // RECORD.itemsize * RECORD.itemsize], dtype=RECORD)


class LoggedEvaluator:
    def __init__(self, reward_function, path, evaluation_limit):
        self.reward_function, self.evaluation_limit = reward_function, evaluation_limit
        self.stored = read_log(path)
        with open(path, "ab") as handle:
            handle.truncate(len(self.stored) * RECORD.itemsize)
        self.handle = open(path, "ab")
        self.count, self.computed, self.known = 0, 0, {}

    def __call__(self, state):
        if self.count >= self.evaluation_limit:
            raise BudgetExhausted
        layout = np.packbits(np.asarray(state, dtype=np.uint8))
        key = layout.tobytes()
        if self.count < len(self.stored):
            record = self.stored[self.count]
            if record["layout"].tobytes() != key:
                raise RuntimeError(f"replay differs from the log at evaluation {self.count}")
            value = float(record["reward"])
        else:
            value = self.known.get(key)
            if value is None:
                value = float(self.reward_function(state))
                self.computed += 1
            self.handle.write(np.array([(layout, value)], dtype=RECORD).tobytes())
            if self.count % FLUSH_INTERVAL == 0:
                self.handle.flush()
        self.known[key] = value
        self.count += 1
        return value


def run_task(task):
    """task: label, setup, algorithm, parameters, seed, budget (sets the cooling), evaluation_limit (stops earlier)."""
    path = OUTPUT_DIR / task["folder"] / f"{task['label']}.bin"
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    evaluator = LoggedEvaluator(lambda state: reward_of(state, task["setup"]), path, task["evaluation_limit"])
    replayed = len(evaluator.stored)
    run_algorithm(task["algorithm"], evaluator, task["seed"], STATE["sigma"][task["setup"]], task["budget"],
                  task["parameters"])
    evaluator.handle.close()
    return dict(label=task["label"], setup=task["setup"], path=str(path), replayed=replayed,
                computed=evaluator.computed, evaluations=evaluator.count, seconds=time.perf_counter() - start)


def make_task(label, setup, algorithm, seed, evaluation_limit, folder, budget=BUDGET, parameters=None):
    return dict(label=label, setup=setup, algorithm=algorithm, seed=seed, evaluation_limit=evaluation_limit,
                folder=folder, budget=budget, parameters=parameters or {})


def best_so_far(records):
    """Best reward after each evaluation; only complete layouts (OCCUPANCY resonators) count, as in the old runs."""
    complete = np.unpackbits(records["layout"], axis=1)[:, :100].sum(1) == OCCUPANCY
    return np.maximum.accumulate(np.where(complete, records["reward"], -np.inf))


def initialize():
    if study.VARIANT != "low_eta":
        raise SystemExit("set LANDSCAPE_VARIANT=low_eta")
    precompute, setup = previous.load_selected_precompute()
    study.initialize_worker_state(precompute, setup.plate_config, precompute.f_values)
    bare_radiated = STATE["bare_energies"]["default"][0]
    STATE["candidates"], STATE["sigma"] = {}, {}
    for tuning in (1200.0, 2000.0):
        with np.load(study.DATA_DIR / f"random_n{OCCUPANCY}_fr{tuning:.0f}.npz") as block:
            rewards = per_drive_point(block["energies"], bare_radiated, tuning)[0]
        for column in (*COMPARISON_COLUMNS, TUNING_COLUMN):
            name = f"e{column}_fr{tuning:.0f}"
            STATE["candidates"][name] = dict(columns=np.array([column]), tuning=tuning,
                                             precompute=select_excitations(precompute, [column]))
            STATE["sigma"][name] = float(rewards[:, column].std())
    log(f"sigma per setup (dB): { {name: round(value, 3) for name, value in STATE['sigma'].items()} }")


# --- smoke test ---

def check_toy_problem():
    """Additive reward with known optimum (sum of the 50 largest weights): do annealing and the GA find it?"""
    weights = np.random.default_rng(1).normal(size=100)
    optimum = float(np.sort(weights)[-OCCUPANCY:].sum())
    sigma = float(np.std([weights @ random_state(OCCUPANCY, np.random.default_rng(seed)) for seed in range(500)]))
    gaps = {}
    for name, (algorithm, parameters) in all_tuning_settings().items():
        best = [-np.inf]
        count = [0]

        def evaluate(state):
            if count[0] >= BUDGET:
                raise BudgetExhausted
            if state.sum() != OCCUPANCY:
                raise RuntimeError("wrong number of resonators")
            count[0] += 1
            value = float(weights @ state)
            best[0] = max(best[0], value)
            return value
        run_algorithm(algorithm, evaluate, 5, sigma, BUDGET, parameters)
        gaps[name] = (optimum - best[0]) / sigma
    return gaps


def all_tuning_settings():
    return {**{name: ("annealing", parameters) for name, parameters in ANNEALING_SETTINGS.items()},
            **{name: ("genetic", parameters) for name, parameters in GENETIC_SETTINGS.items()}}


def interrupted_copy(task, interrupt_at):
    """Run the task in a separate process, kill it (SIGKILL) after interrupt_at logged evaluations, add a torn record."""
    path = OUTPUT_DIR / task["folder"] / f"{task['label']}.bin"
    process = multiprocessing.get_context("fork").Process(target=run_task, args=(task,))
    process.start()
    while len(read_log(path)) < interrupt_at and process.is_alive():
        time.sleep(0.2)
    was_running = process.is_alive()
    if was_running:
        os.kill(process.pid, signal.SIGKILL)
    process.join()
    stored = len(read_log(path))
    with open(path, "ab") as handle:
        handle.write(b"torn")
    return was_running, stored


def phase_smoke(speed_evaluations=1200, resume_evaluations=300):
    started = time.perf_counter()
    folder = OUTPUT_DIR / "smoke"
    folder.mkdir(parents=True, exist_ok=True)
    for old_file in folder.glob("*.bin"):      # only this test's own logs
        old_file.unlink()
    gates = {}
    toy = check_toy_problem()
    log(f"toy problem, gap to the known optimum in sigma: { {name: round(gap, 3) for name, gap in toy.items()} }")
    gates["T toy optimum found by all settings (gap <= 0.1 sigma)"] = max(toy.values()) <= 0.1
    initialize()
    context = multiprocessing.get_context("fork")
    summary = dict(toy_gap_sigma=toy, sigma=STATE["sigma"])

    # A: the same seeds and settings as the stored 4000-evaluation runs must give the same histories
    old_budget = previous.FAIR_BUDGET
    reproduction = [make_task("reproduce_e40_fr1200_greedy_then_local_20261209", "e40_fr1200", "greedy_then_local",
                              previous.SEED, old_budget, "smoke", budget=old_budget)]
    for setup in ("e40_fr1200", "e30_fr2000"):
        for index, algorithm in ((1, "local_restarts"), (2, "annealing"), (3, "genetic")):
            seed = previous.SEED + index
            reproduction.append(make_task(f"reproduce_{setup}_{algorithm}_{seed}", setup, algorithm, seed, 600, "smoke",
                                          budget=old_budget))
    # B: uninterrupted runs, to be compared with interrupted and resumed copies
    resume_cases = {"annealing": {}, "genetic": dict(replacement="plus"), "local_restarts": {}}
    complete = [make_task(f"complete_{algorithm}", "e22_fr1200", algorithm, 7, resume_evaluations, "smoke",
                          parameters=parameters) for algorithm, parameters in resume_cases.items()]
    with context.Pool(WORKERS - 3) as pool:
        pending = pool.map_async(run_task, reproduction + complete, chunksize=1)
        interrupted = []
        for algorithm, parameters in resume_cases.items():
            task = make_task(f"resumed_{algorithm}", "e22_fr1200", algorithm, 7, resume_evaluations, "smoke",
                             parameters=parameters)
            interrupted.append((algorithm, task, *interrupted_copy(task, interrupt_at=resume_evaluations // 2)))
        resumed = {algorithm: run_task(task) for algorithm, task, _, _ in interrupted}
        pending.get()
    differences = {}
    with np.load(PREVIOUS_RUNS) as stored_runs:
        for task in reproduction:
            new = best_so_far(read_log(folder / f"{task['label']}.bin")).astype(np.float32)
            old = stored_runs[task["label"].removeprefix("reproduce_")][:len(new)]
            finite = np.isfinite(old)
            same_start = len(new) == task["evaluation_limit"] and np.array_equal(finite, np.isfinite(new))
            differences[task["label"]] = float(np.abs(new[finite] - old[finite]).max()) if same_start else float("inf")
    log(f"A largest difference to the stored histories (dB): {differences}")
    gates["A stored histories reproduced (<= 1e-5 dB)"] = max(differences.values()) <= 1e-5
    resume_ok = {}
    for algorithm, task, was_running, stored in interrupted:
        same = (folder / f"resumed_{algorithm}.bin").read_bytes() == (folder / f"complete_{algorithm}.bin").read_bytes()
        resume_ok[algorithm] = bool(was_running and same and 0 < resumed[algorithm]["replayed"] < resume_evaluations)
        log(f"B {algorithm}: killed while running {was_running}, {stored} evaluations kept, "
            f"identical after resuming {same}")
    gates["B killed and resumed runs identical to uninterrupted ones"] = all(resume_ok.values())
    log(f"parts A and B done after {(time.perf_counter() - started) / 60:.1f} min")

    # C: every tuning setting on the tuning point with all workers; speed
    tasks = [make_task(f"speed_{name}", "e22_fr1200", algorithm, 11, speed_evaluations, "smoke", parameters=parameters)
             for name, (algorithm, parameters) in all_tuning_settings().items()]
    tasks += [make_task(f"speed_{algorithm}", "e22_fr2000", algorithm, 11, speed_evaluations, "smoke")
              for algorithm in ("local_restarts", "random_search")]
    speed_start = time.perf_counter()
    with context.Pool(WORKERS) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    wall = time.perf_counter() - speed_start
    valid = []
    for result in results:
        records = read_log(OUTPUT_DIR / "smoke" / f"{result['label']}.bin")
        counts = np.unpackbits(records["layout"], axis=1)[:, :100].sum(1)
        valid.append(len(records) == speed_evaluations and bool(np.isfinite(records["reward"]).all())
                     and bool((counts == OCCUPANCY).all()))
        result["best_reward"] = float(records["reward"].max())
        log(f"C {result['label']}: {result['seconds'] / result['evaluations']:.3f} s per evaluation, "
            f"{result['evaluations'] - result['computed']} repeats")
    gates["C all settings run, 50 resonators, finite rewards, exact budget"] = all(valid)
    rate = sum(result["evaluations"] / result["seconds"] for result in results)
    log(f"C speed: {rate:.1f} evaluations/s with {WORKERS} busy workers ({wall / 60:.1f} min)")
    summary.update(reproduction_difference_db=differences, resume_ok=resume_ok, speed_runs=results,
                   evaluations_per_second=rate, workers=WORKERS, gates=gates, all_passed=all(gates.values()),
                   minutes=(time.perf_counter() - started) / 60)
    with open(folder / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    for name, passed in gates.items():
        log(f"{'PASS' if passed else 'FAIL'}  {name}")
    log(f"SMOKE TEST {'PASSED' if summary['all_passed'] else 'FAILED'} in {summary['minutes']:.1f} min")
    raise SystemExit(0 if summary["all_passed"] else 1)


# --- overnight queues ---

def night_tasks(night):
    """The runs of one night in queue order. tuesday: tune annealing and the GA at 1.2 kHz on the tuning point (12 settings,
    3 seeds shared by all settings), then greedy + local search on the four comparison setups (10 seeds).
    wednesday_tuning: lower start temperatures for annealing (0.2 sigma, the lowest of tuesday, was the best),
    the GA with population 200 and tournament 2, with and without plus selection, and local restarts as a reference (is
    plain local search already enough?).
    wednesday: local restarts, annealing and the GA on the two comparison setups at 1.2 kHz (10 seeds, different seeds per
    algorithm so that the runs are independent), then the short tuning at 2.0 kHz on the tuning point (2 seeds).
    thursday: the same comparison at 2.0 kHz with the same settings, then random search with the full budget on the four
    comparison setups (3 seeds; does not count for criterion 5).
    reserve_1200: the 10 extra seeds of criterion 5 for the two 1.2 kHz setups (both undecided after 10 seeds), all four
    algorithms, seeds following on the first ten.
    thursday_then_reserve: thursday, then reserve_1200, in one queue so that no worker idles between them."""
    if night == "tuesday":
        tasks = [make_task(f"{name}_seed{seed}", f"e{TUNING_COLUMN}_fr1200", algorithm, seed, BUDGET, "tuning_1200",
                           parameters=parameters)
                 for seed in (101, 102, 103) for name, (algorithm, parameters) in all_tuning_settings().items()]
        tasks += [make_task(f"e{column}_fr{tuning}_greedy_then_local_seed{seed}", f"e{column}_fr{tuning}",
                            "greedy_then_local", seed, BUDGET, "comparison")
                  for seed in range(1001, 1011) for tuning in (1200, 2000) for column in COMPARISON_COLUMNS]
        return tasks
    if night == "wednesday_tuning":
        setup = f"e{TUNING_COLUMN}_fr1200"
        tasks = [make_task(f"annealing_start{start_factor}_end0.005_seed{seed}", setup, "annealing", seed, BUDGET,
                           "tuning_1200", parameters=dict(start_factor=start_factor, end_factor=0.005))
                 for seed in (101, 102, 103) for start_factor in (0.1, 0.05)]
        tasks += [make_task(f"genetic_pop200_tournament2_{replacement}_seed{seed}", setup, "genetic", seed, BUDGET,
                            "tuning_1200", parameters=dict(population_size=200, tournament_size=2,
                                                           replacement=replacement))
                  for seed in (101, 102, 103) for replacement in ("generational", "plus")]
        tasks += [make_task(f"local_restarts_seed{seed}", setup, "local_restarts", seed, BUDGET, "tuning_1200")
                  for seed in (101, 102)]
        return tasks
    if night == "wednesday":
        algorithms = {"local_restarts": (2001, {}), "annealing": (3001, TUNED_ANNEALING_1200),
                      "genetic": (4001, TUNED_GENETIC_1200)}
        tasks = [make_task(f"e{column}_fr1200_{algorithm}_seed{first_seed + repetition}", f"e{column}_fr1200", algorithm,
                           first_seed + repetition, BUDGET, "comparison", parameters=parameters)
                 for repetition in range(10) for column in COMPARISON_COLUMNS
                 for algorithm, (first_seed, parameters) in algorithms.items()]
        tasks += [make_task(f"{name}_seed{seed}", f"e{TUNING_COLUMN}_fr2000", algorithm, seed, BUDGET, "tuning_2000",
                            parameters=parameters)
                  for seed in (101, 102) for name, (algorithm, parameters) in CANDIDATES_2000.items()]
        return tasks
    if night == "thursday":
        algorithms = {"local_restarts": (2001, {}), "annealing": (3001, TUNED_ANNEALING_1200),
                      "genetic": (4001, TUNED_GENETIC_1200)}       # 2.0 kHz tuning: no setting gained 0.2 dB, so kept
        tasks = [make_task(f"e{column}_fr2000_{algorithm}_seed{first_seed + repetition}", f"e{column}_fr2000", algorithm,
                           first_seed + repetition, BUDGET, "comparison", parameters=parameters)
                 for repetition in range(10) for column in COMPARISON_COLUMNS
                 for algorithm, (first_seed, parameters) in algorithms.items()]
        tasks += [make_task(f"e{column}_fr{tuning}_random_search_seed{seed}", f"e{column}_fr{tuning}", "random_search",
                            seed, BUDGET, "comparison")
                  for seed in (5001, 5002, 5003) for tuning in (1200, 2000) for column in COMPARISON_COLUMNS]
        return tasks
    if night == "reserve_1200":
        algorithms = {"greedy_then_local": (1011, {}), "local_restarts": (2011, {}),
                      "annealing": (3011, TUNED_ANNEALING_1200), "genetic": (4011, TUNED_GENETIC_1200)}
        return [make_task(f"e{column}_fr1200_{algorithm}_seed{first_seed + repetition}", f"e{column}_fr1200", algorithm,
                          first_seed + repetition, BUDGET, "comparison", parameters=parameters)
                for repetition in range(10) for column in COMPARISON_COLUMNS
                for algorithm, (first_seed, parameters) in algorithms.items()]
    if night == "thursday_then_reserve":
        return night_tasks("thursday") + night_tasks("reserve_1200")
    raise ValueError(f"no tasks defined for {night}")


def log_path(task):
    return OUTPUT_DIR / task["folder"] / f"{task['label']}.bin"


def run_queue_task(task):
    """A failing run is reported and does not stop the queue."""
    try:
        result = run_task(task)
        result["best_reward"] = float(best_so_far(read_log(log_path(task)))[-1])
        return result
    except Exception as error:
        return dict(label=task["label"], setup=task["setup"], error=repr(error))


def phase_queue(night, dry_run=False):
    tasks = night_tasks(night)
    if dry_run:            # a few evaluations per run in a separate folder: tests the queue mechanics only
        tasks = [dict(task, folder=f"dry_run/{task['folder']}", evaluation_limit=25) for task in tasks]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(OUTPUT_DIR / "queue.lock", "w")      # inherited by the workers: held until the last one has ended
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("another queue is still running")
    (OUTPUT_DIR / "queue.pid").write_text(str(os.getpid()))
    initialize()
    open_tasks = [task for task in tasks if len(read_log(log_path(task))) < task["evaluation_limit"]]
    log(f"queue {night}: {len(tasks)} runs, {len(tasks) - len(open_tasks)} already finished, {WORKERS} workers")
    start, failed = time.perf_counter(), []
    with multiprocessing.get_context("fork").Pool(WORKERS, maxtasksperchild=1) as pool:
        for done, result in enumerate(pool.imap_unordered(run_queue_task, open_tasks, chunksize=1), start=1):
            progress = f"{done}/{len(open_tasks)} done, {(time.perf_counter() - start) / 3600:.2f} h elapsed"
            if "error" in result:
                failed.append(result["label"])
                log(f"  FAILED {result['label']} ({result['setup']}): {result['error']}; {progress}")
            else:
                log(f"  {result['setup']} {result['label']}: best {result['best_reward']:+.3f} dB, "
                    f"{result['seconds'] / 60:.0f} min, {result['replayed']} evaluations from the log; {progress}")
    log(f"QUEUE {night} FINISHED, {len(failed)} failed runs {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("smoke", "queue"))
    parser.add_argument("--night", choices=("tuesday", "wednesday_tuning", "wednesday", "thursday",
                                                  "reserve_1200", "thursday_then_reserve"))
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if arguments.phase == "smoke":
        phase_smoke()
    else:
        phase_queue(arguments.night, arguments.dry_run)
