"""Tables and figures of the weekly optimizer report (T3, week of 2026-12-14), from the logs of optimizer_benchmark.py.

  evaluate  evaluates the final layouts at all stored drive points (transfer), the additive-model layouts and the random
            statistics; writes report_week_51/evaluations.npz
  report    reads the run logs and evaluations.npz; writes figures/*.pdf, tables/*.tex and numbers.json
All error bars are stated in the figure captions: seed spread = sample standard deviation over the seeds (ddof = 1),
sigma = standard deviation of J over the 2,000 stored random layouts of a setup.
Run (from refactored/): LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1 python -u optimizer_weekly_report.py --phase evaluate"""
import argparse
import json
import multiprocessing
import re
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np

import optimizer_benchmark as benchmark
import reward_landscape_study as study
from multi_excitation_reward import evaluate_layout
from overnight_low_eta import LOCAL_PATIENCE
from reward_landscape_analysis import near_field_radius
from reward_landscape_difficulty import additivity
from reward_landscape_rectified import drive_point_filter, guard_rows, per_drive_point
from reward_landscape_study import STATE, WORKERS, log, reward_from_energies, target_rows

REPORT_DIR = benchmark.OUTPUT_DIR / "report_week_51"
QUEUES = ("tuesday", "wednesday_tuning", "wednesday", "thursday_then_reserve")
SETUPS = {"e22_fr1200": ("tuning point", 22, 1200.0), "e40_fr1200": ("center", 40, 1200.0),
          "e30_fr1200": ("near old shaker", 30, 1200.0), "e40_fr2000": ("center", 40, 2000.0),
          "e30_fr2000": ("near old shaker", 30, 2000.0)}
TUNING_ONLY_SETUPS = {"e22_fr2000": ("tuning point", 22, 2000.0)}     # runs only, no random-search statistics
RUN_SETUPS = {**SETUPS, **TUNING_ONLY_SETUPS}
COLORS = {"annealing": "#257de0", "genetic": "#f47230", "local_restarts": "#00b894", "greedy_then_local": "#f2a600",
          "random": "#9c9c9c"}
MARKERS = {"annealing": "o", "genetic": "s", "local_restarts": "^", "greedy_then_local": "D", "random": "v"}
INK, SECONDARY = "#191919", "#666666"


# --- data ---

def unpack(records):
    return np.unpackbits(records["layout"], axis=1)[:, :100].astype(int)


def load_runs():
    """One entry per finished run: setting, seed, setup, times, best-so-far curve and best layout.
    Runs of a queue that is still computing are skipped until they are finished (complete log and a line in the queue log)."""
    times, queue_start = {}, {}
    for queue in QUEUES:
        text = (benchmark.OUTPUT_DIR / f"queue_{queue}.log").read_text()
        queue_start[queue] = datetime.fromisoformat(text[1:20])
        for end, label, minutes in re.findall(r"\[(.{19})\]   \S+ (\S+): best .*? dB, (\d+) min", text):
            times[queue, label] = (datetime.fromisoformat(end), int(minutes))
    runs = []
    for queue in QUEUES:
        for task in benchmark.night_tasks(queue):
            if (queue, task["label"]) not in times:
                continue                                               # not finished yet
            records = benchmark.read_log(benchmark.log_path(task))
            assert len(records) == benchmark.BUDGET, task["label"]
            curve = benchmark.best_so_far(records)
            best_index = int(np.argmax(curve == curve[-1]))
            end, minutes = times[queue, task["label"]]
            start = max(end - timedelta(minutes=minutes), queue_start[queue])      # minutes are rounded in the log
            runs.append(dict(queue=queue, label=task["label"], setup=task["setup"], algorithm=task["algorithm"],
                             setting=re.sub(r"^e\d+_fr\d+_|_seed\d+$", "", task["label"]), seed=task["seed"],
                             end=end, start=start, minutes=minutes, curve=curve,
                             best=float(curve[-1]), best_at=best_index + 1, layout=unpack(records[best_index:best_index + 1])[0],
                             path=benchmark.log_path(task)))
    return runs


def restart_optima(path):
    """Replays the acceptance rule of run_local_restarts on a log: (end value, start value, evaluations) per search."""
    rewards = benchmark.read_log(path)["reward"]
    searches, position = [], 0
    while position < len(rewards):
        start = position
        value, failures = rewards[position], 0
        position += 1
        while failures < LOCAL_PATIENCE and position < len(rewards):
            if rewards[position] > value + 1e-9:
                value, failures = rewards[position], 0
            else:
                failures += 1
            position += 1
        if failures == LOCAL_PATIENCE:                # the last search is cut off by the budget
            searches.append((value, rewards[start], position - start))
    return np.array(searches)


def transfer_task(task):
    """(J, IL_T, penalty) of one layout at all stored drive points."""
    layout, tuning = task
    stiffness, mass = STATE["resonators"][tuning]
    power = evaluate_layout(STATE["precompute"], layout, stiffness, mass, study.RESONATOR_GAMMA,
                            variants=("resonator",))["resonator"]["radiated_power"]
    return np.array(reward_from_energies(STATE["bare_energies"]["default"][0], STATE["sets"]["default"] @ power,
                                         target_rows(tuning), penalty_rows=guard_rows(tuning)))


def phase_evaluate():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    benchmark.initialize()
    runs, output, tasks, keys = load_runs(), {}, [], []
    for run in runs:
        tasks.append((run["layout"], RUN_SETUPS[run["setup"]][2]))
        keys.append(f"run/{run['label'] if run['label'].startswith('e') else run['setup'] + '_' + run['label']}")
    bare = STATE["bare_energies"]["default"][0]
    for name, (_, column, tuning) in SETUPS.items():
        with np.load(study.DATA_DIR / f"random_n{benchmark.OCCUPANCY}_fr{tuning:.0f}.npz") as block:
            states, values = block["states"].astype(int), np.array(per_drive_point(block["energies"], bare, tuning))
        output[f"random/{name}"] = values[0][:, column]
        output[f"random_all/{tuning:.0f}"] = values                    # (J, IL_T, penalty) x layouts x drive points
        fits = [additivity(states, values[0][:, column], np.random.default_rng(seed)) for seed in range(20)]
        output[f"additive_r2/{name}"] = np.array([fit[0] for fit in fits])
        design = np.column_stack([np.ones(len(states)), states])
        coefficients = np.linalg.lstsq(design, values[0][:, column], rcond=None)[0]
        output[f"additive_coefficients/{name}"] = coefficients
        layout = np.zeros(100, dtype=int)
        layout[np.argsort(coefficients[1:])[-benchmark.OCCUPANCY:]] = 1
        output[f"additive_layout/{name}"] = layout
        tasks.append((layout, tuning)); keys.append(f"additive/{name}")
    positions, sites = STATE["precompute"].excitation_positions, STATE["precompute"].site_positions
    for tuning in (1200.0, 2000.0):
        output[f"valid/{tuning:.0f}"] = drive_point_filter(positions[:64], sites, near_field_radius(1200.0))["valid"]
    with multiprocessing.get_context("fork").Pool(WORKERS) as pool:
        for key, values in zip(keys, pool.map(transfer_task, tasks, chunksize=1)):
            output[key] = values
    for run, key in zip(runs, keys):                                   # check: same J as in the run log
        difference = abs(output[key][0][RUN_SETUPS[run["setup"]][1]] - run["best"])
        assert difference < 1e-6, (key, difference)
    np.savez(REPORT_DIR / "evaluations.npz", **output)
    log(f"{len(tasks)} layouts evaluated at {len(positions)} drive points; J at the own point equals the logs")


# --- criterion (5) ---

RELEVANT_GAP_DB, ERROR_PER_LOOK, PAIR_COUNT = 0.2, 0.025, 6


def gap_interval(first, second):
    """(gap of the means, half width, degrees of freedom, multiplier) of the Welch t interval for first - second.
    Bonferroni: each of the 6 pairs gets 1/6 of the error probability of 2.5 % per look (two-sided)."""
    from scipy.stats import t as student
    first, second = np.asarray(first), np.asarray(second)
    parts = np.array([first.var(ddof=1) / len(first), second.var(ddof=1) / len(second)])
    gap = first.mean() - second.mean()
    if parts.sum() == 0:
        return gap, 0.0, np.inf, np.nan
    freedom = parts.sum() ** 2 / (parts[0] ** 2 / (len(first) - 1) + parts[1] ** 2 / (len(second) - 1))
    multiplier = student.ppf(1 - ERROR_PER_LOOK / PAIR_COUNT / 2, freedom)
    return gap, multiplier * np.sqrt(parts.sum()), freedom, multiplier


def judge_setup(finals):
    """finals: algorithm -> final J of all seeds. Returns (verdict, best algorithm, comparisons with the other three).
    pass: at least two clear wins (gap >= 0.2 dB and interval above zero). fail: for at least two of the others the whole
    interval lies below 0.2 dB, so two relevant wins are ruled out. Otherwise undecided."""
    best = max(finals, key=lambda name: np.mean(finals[name]))
    comparisons = {}
    for name in finals:
        if name != best:
            gap, half_width, _, _ = gap_interval(finals[best], finals[name])
            comparisons[name] = dict(gap=gap, low=gap - half_width, high=gap + half_width,
                                     win=bool(gap >= RELEVANT_GAP_DB and gap - half_width > 0),
                                     ruled_out=bool(gap + half_width < RELEVANT_GAP_DB))
    if sum(item["win"] for item in comparisons.values()) >= 2:
        return "pass", best, comparisons
    return ("fail" if sum(item["ruled_out"] for item in comparisons.values()) >= 2 else "undecided"), best, comparisons


# --- tables and figures ---

SETTING_NAMES = {
    "annealing_start0.2_end0.005": ("start 0.2, end 0.005", "annealing"),
    "annealing_start0.05_end0.005": ("start 0.05, end 0.005", "annealing"),
    "annealing_start0.1_end0.005": ("start 0.1, end 0.005", "annealing"),
    "annealing_start0.2_end0.02": ("start 0.2, end 0.02", "annealing"),
    "annealing_start0.5_end0.005": ("start 0.5, end 0.005 (old)", "annealing"),
    "annealing_start1.0_end0.02": ("start 1.0, end 0.02", "annealing"),
    "annealing_start1.0_end0.005": ("start 1.0, end 0.005", "annealing"),
    "annealing_start0.5_end0.02": ("start 0.5, end 0.02", "annealing"),
    "genetic_pop200_tournament2_plus": ("pop. 200, tourn. 2, plus", "genetic"),
    "genetic_pop100_tournament2": ("pop. 100, tourn. 2", "genetic"),
    "genetic_pop100_plus": ("pop. 100, tourn. 3, plus", "genetic"),
    "genetic_pop200_tournament2_generational": ("pop. 200, tourn. 2", "genetic"),
    "genetic_pop100_generational": ("pop. 100, tourn. 3", "genetic"),
    "genetic_pop40_plus": ("pop. 40, tourn. 3, plus", "genetic"),
    "genetic_pop100_mutation1": ("pop. 100, tourn. 3, mutation 1.0", "genetic"),
    "genetic_pop40_generational": ("pop. 40, tourn. 3 (old)", "genetic"),
    "local_restarts": ("local restarts", "local_restarts")}
WINNERS = ("annealing_start0.2_end0.005", "genetic_pop200_tournament2_plus")
NAMES = {"annealing": "annealing", "genetic": "genetic algorithm", "local_restarts": "local restarts",
         "greedy_then_local": "greedy + local", "random": "random layouts"}


COMPARISON_SETTINGS = {"annealing": "start 0.2, end 0.005", "genetic": "pop. 200, tourn. 2, plus",
                       "local_restarts": "local restarts", "greedy_then_local": "greedy + local",
                       "random_search": "random search"}
COMPARED = ("greedy_then_local", "local_restarts", "annealing", "genetic")
COMPARISON_SETUPS = ("e40_fr1200", "e30_fr1200", "e40_fr2000", "e30_fr2000")
COMPARISON_QUEUES = ("tuesday", "wednesday", "thursday_then_reserve")


def is_first_look_seed(seed):
    """The first 10 comparison seeds of every algorithm end in 001-010 (1001-1010, ..., 4001-4010); the reserve seeds in 011-020."""
    return seed % 1000 <= 10


def comparison_runs(runs, setup, look):
    """look 1: the first 10 seeds per algorithm; look 2: all 20 (first 10 plus the reserve)."""
    return [run for run in runs if run["setup"] == setup and run["algorithm"] in COMPARED
            and run["queue"] in COMPARISON_QUEUES and (look == 2 or is_first_look_seed(run["seed"]))]


def comparison_finals(runs, setup, look=1):
    """algorithm -> final J of the comparison seeds of one look at one setup."""
    finals = defaultdict(list)
    for run in comparison_runs(runs, setup, look):
        finals[run["algorithm"]].append(run["best"])
    return {name: np.array(finals[name]) for name in COMPARED if name in finals}


def overall_verdict(setup_verdicts):
    """met: at least 3 of 4 setups pass; not met: at least 2 of 4 fail; otherwise undecided."""
    verdicts = list(setup_verdicts.values())
    if verdicts.count("pass") >= 3:
        return "met"
    return "not met" if verdicts.count("fail") >= 2 else "undecided"


def group_runs(runs, key):
    groups = defaultdict(list)
    for run in runs:
        groups[key(run)].append(run)
    return groups


def mean_and_spread(runs):
    values = np.array([run["best"] for run in runs])
    return values.mean(), values.std(ddof=1), values


def number(value, digits=2):
    return f"${value:+.{digits}f}$"


def period(runs):
    """Day and time from the first start to the last end of a group of runs."""
    start, end = min(run["start"] for run in runs), max(run["end"] for run in runs)
    if end.date() == start.date():
        return f"{start:%d %b}, {start:%H:%M}--{end:%H:%M}"
    return f"{start:%d %b}, {start:%H:%M} -- {end:%d %b}, {end:%H:%M}"      # spans midnight or several queues


def duration(runs):
    minutes = [run["minutes"] for run in runs]
    return f"{np.mean(minutes) / 60:.1f} ({min(minutes) / 60:.1f}--{max(minutes) / 60:.1f})"


def setting_table(groups, algorithm):
    lines = []
    chosen = sorted((name for name in groups if SETTING_NAMES[name][1] == algorithm),
                    key=lambda name: -mean_and_spread(groups[name])[0])
    for name in chosen:
        mean, spread, values = mean_and_spread(groups[name])
        cells = [SETTING_NAMES[name][0], number(mean), f"{spread:.2f}", f"{number(values.min())} to {number(values.max())}",
                 str(len(values))]
        if name in WINNERS:
            cells = [rf"\textbf{{{cells[0]}}}", rf"$\mathbf{{{mean:+.2f}}}$", *cells[2:]]
        lines.append(" & ".join(cells + [period(groups[name]), duration(groups[name])]) + r" \\")
    return "\n".join(lines) + "\n"


def phase_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c",
                         "axes.labelcolor": SECONDARY, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
                         "text.color": INK, "axes.titlesize": 9.5, "axes.titlelocation": "left", "legend.frameon": False,
                         "legend.fontsize": 8, "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True,
                         "figure.constrained_layout.use": True})
    figures, tables = REPORT_DIR / "figures", REPORT_DIR / "tables"
    figures.mkdir(exist_ok=True); tables.mkdir(exist_ok=True)
    runs = load_runs()
    data = dict(np.load(REPORT_DIR / "evaluations.npz"))
    tuning = [run for run in runs if run["setup"] == "e22_fr1200"]
    groups = group_runs(tuning, lambda run: run["setting"])
    greedy = group_runs([run for run in runs if run["algorithm"] == "greedy_then_local" and run["queue"] == "tuesday"],
                        lambda run: run["setup"])        # the first 10 seeds; the reserve seeds belong to criterion (5)
    best = {name: max((run for run in runs if run["setup"] == name), key=lambda run: run["best"]) for name in SETUPS}
    labels = {name: f"{place}\n{tuning_hz / 1000:.1f} kHz" for name, (place, _, tuning_hz) in SETUPS.items()}
    numbers = {}

    def save(figure, name):
        figure.savefig(figures / f"{name}.pdf"); plt.close(figure)

    # tables
    for algorithm in ("annealing", "genetic", "local_restarts"):
        (tables / f"{algorithm}.tex").write_text(setting_table(groups, algorithm))
    lines = []
    for name in list(SETUPS)[1:]:
        mean, spread, values = mean_and_spread(greedy[name])
        greedy_value = benchmark.best_so_far(benchmark.read_log(greedy[name][0]["path"]))[3774]
        distinct = len({run["layout"].tobytes() for run in greedy[name]})
        lines.append(f"{SETUPS[name][0]}, {SETUPS[name][2] / 1000:.1f}~kHz & {number(greedy_value)} & {number(mean)} & "
                     f"{spread:.2f} & {number(values.min())} to {number(values.max())} & {distinct} & "
                     f"{period(greedy[name])} & {duration(greedy[name])} \\\\")
    (tables / "greedy.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for run in sorted(runs, key=lambda run: (QUEUES.index(run["queue"]), run["end"])):
        setting = SETTING_NAMES[run["setting"]][0] if run["setting"] in SETTING_NAMES else COMPARISON_SETTINGS[run["algorithm"]]
        algorithm = {"annealing": "SA: ", "genetic": "GA: "}.get(run["algorithm"], "")
        place, _, tuning_hz = RUN_SETUPS[run["setup"]]
        lines.append(f"{run['start']:%a %H:%M} & {run['end']:%a %H:%M} & {run['minutes']} & {place}, {tuning_hz / 1000:.1f} & "
                     f"{algorithm}{setting} & {run['seed']} & {number(run['best'], 3)} & {run['best_at']} \\\\")
    (tables / "all_runs.tex").write_text("\n".join(lines) + "\n")

    # 1 tuning results: every seed, mean and seed spread
    order = [name for algorithm in ("local_restarts", "genetic", "annealing")
             for name in sorted((n for n in groups if SETTING_NAMES[n][1] == algorithm),
                                key=lambda n: mean_and_spread(groups[n])[0])]
    figure, axis = plt.subplots(figsize=(6.3, 4.9))
    for row, name in enumerate(order):
        mean, spread, values = mean_and_spread(groups[name])
        algorithm = SETTING_NAMES[name][1]
        axis.plot(values, np.full(len(values), row), MARKERS[algorithm], ms=4, mfc="white", mec=COLORS[algorithm], zorder=3)
        axis.errorbar(mean, row - 0.28, xerr=spread, fmt=MARKERS[algorithm], ms=6, color=COLORS[algorithm], capsize=3, lw=1.5)
    axis.set_yticks(range(len(order)), [SETTING_NAMES[name][0] for name in order])
    for tick, name in zip(axis.get_yticklabels(), order):
        tick.set_color(INK)
        tick.set_fontweight("bold" if name in WINNERS else "normal")
    axis.set_xlabel("final J (dB), larger is better"); axis.grid(axis="x")
    axis.legend(handles=[plt.Line2D([], [], marker=MARKERS[a], color=COLORS[a], lw=1.5, label=NAMES[a])
                         for a in ("annealing", "genetic", "local_restarts")], loc="upper left")
    save(figure, "tuning_results")

    # 2 progress over the budget
    figure, axis = plt.subplots(figsize=(6.3, 3.5))
    evaluations = np.arange(1, benchmark.BUDGET + 1)
    for name, style, label in (("annealing_start0.2_end0.005", "-", "annealing (start 0.2)"),
                               ("genetic_pop200_tournament2_plus", "-", "GA (pop. 200, tourn. 2, plus)"),
                               ("genetic_pop40_generational", "--", "GA, old setting (pop. 40)"),
                               ("local_restarts", "-", "local restarts (2 seeds)")):
        curves = np.array([run["curve"] for run in groups[name]])
        color = COLORS[SETTING_NAMES[name][1]]
        mean, spread = curves.mean(0), curves.std(0, ddof=1)
        axis.plot(evaluations, mean, style, color=color, lw=1.8, label=label)
        if style == "-":
            axis.fill_between(evaluations, mean - spread, mean + spread, color=color, alpha=0.2, lw=0)
    sample = data["random/e22_fr1200"]
    axis.axhline(sample.max(), color=SECONDARY, lw=1, ls=":")
    axis.text(20000, sample.max() - 0.08, "best of 2,000 random layouts", ha="right", va="top", color=SECONDARY, fontsize=8)
    axis.set(xlabel="reward evaluations", ylabel="best J so far (dB)", ylim=(-6, -2), xlim=(0, 20000)); axis.grid(axis="y")
    axis.legend(loc="lower right", bbox_to_anchor=(1, 0.36)); axis.xaxis.set_major_formatter("{x:,.0f}")
    save(figure, "progress")

    # 3 headroom
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.8, 3.4), width_ratios=(1.7, 1))
    lines = []
    for position, name in enumerate(SETUPS):
        sample = data[f"random/{name}"]
        violin = left.violinplot(sample, [position], widths=0.8, showextrema=False)
        violin["bodies"][0].set(facecolor="#cfcfcf", alpha=1, edgecolor="none")
        median, sigma, top = np.median(sample), sample.std(), best[name]["best"]
        left.errorbar(position, median, yerr=sigma, fmt="o", ms=5, color=INK, capsize=4, lw=1.5)
        left.plot(position, top, "*", ms=12, color=COLORS["annealing"])
        left.text(position + 0.2, top, f"{top:+.1f}", ha="left", va="center", fontsize=8)
        resampled = np.random.default_rng(0).choice(sample, (2000, len(sample)))
        bootstrap = (top - np.median(resampled, axis=1)) / resampled.std(1)
        headroom = (top - median) / sigma
        right.errorbar(headroom, position, xerr=1.96 * bootstrap.std(), fmt="*", ms=11, color=COLORS["annealing"], capsize=3)
        right.text(headroom, position - 0.2, f"{headroom:.1f}", ha="center", va="bottom", fontsize=8)
        numbers[f"headroom/{name}"] = [top - median, headroom, 1.96 * bootstrap.std()]
        lines.append(f"{SETUPS[name][0]}, {SETUPS[name][2] / 1000:.1f}~kHz & {number(median)} & {sigma:.2f} & {number(sample.max())} & "
                     f"{number(top)} & {top - median:.1f} & " + (rf"\textbf{{{headroom:.1f}}}" if headroom >= 3 else f"{headroom:.1f}") + " \\\\")
    (tables / "headroom.tex").write_text("\n".join(lines) + "\n")
    left.axhline(0, color=SECONDARY, lw=0.8); left.text(-0.45, 0.1, "as loud as the bare plate", fontsize=7.5, color=SECONDARY)
    left.set_xticks(range(5), [label.replace("near old shaker", "near old\nshaker").replace("tuning point", "tuning\npoint") for label in labels.values()], fontsize=8)
    left.set_ylabel("J (dB)"); left.grid(axis="y"); left.set_ylim(None, 5.4)
    left.legend(handles=[plt.Line2D([], [], marker="o", color=INK, lw=1.5, label="random: median \u00b1 1\u03c3"),
                         plt.Line2D([], [], marker="*", ms=10, color=COLORS["annealing"], lw=0, label="best layout of this week")], loc="lower right")
    right.axvline(3, color=SECONDARY, lw=1, ls=":"); right.text(2.95, 4.62, "threshold 3\u03c3", fontsize=7.5, color=SECONDARY, ha="right")
    right.set_yticks(range(5), [label.replace("\n", ", ") for label in labels.values()], fontsize=8); right.invert_yaxis()
    right.set(xlabel="headroom (in \u03c3)", xlim=(0, 5.6), ylim=(4.75, -0.5)); right.grid(axis="x")
    save(figure, "headroom")

    # 4 local searches
    searches = np.concatenate([restart_optima(run["path"]) for run in groups["local_restarts"]])
    numbers["local_searches"] = dict(count=len(searches), mean=searches[:, 0].mean(), spread=searches[:, 0].std(ddof=1),
                                     best=searches[:, 0].max(), evaluations=searches[:, 2].mean())
    figure, axis = plt.subplots(figsize=(6.3, 3.1))
    bins = np.arange(-12.5, -1.9, 0.25)
    axis.hist(searches[:, 1], bins, color="#cfcfcf", edgecolor="white", lw=1, label="start: random layout")
    axis.hist(searches[:, 0], bins, color=COLORS["local_restarts"], edgecolor="white", lw=1, label="end of the local search")
    for height, name, label in ((13.6, "annealing_start0.2_end0.005", "annealing"), (12.1, "genetic_pop200_tournament2_plus", "GA")):
        mean, spread, _ = mean_and_spread(groups[name]); algorithm = SETTING_NAMES[name][1]
        axis.errorbar(mean, height, xerr=spread, fmt=MARKERS[algorithm], ms=6, color=COLORS[algorithm], capsize=3, label=f"{label}: mean \u00b1 SD, 3 seeds")
    axis.errorbar(searches[:, 0].mean(), 15.1, xerr=searches[:, 0].std(ddof=1), fmt="^", ms=6, color="#007a62", capsize=3, label="local searches: mean \u00b1 SD")
    axis.set(xlabel="J (dB)", ylabel="number of local searches", ylim=(0, 16.5)); axis.grid(axis="y"); axis.legend(loc="upper left")
    save(figure, "local_searches")

    # 5 many different good layouts
    reference = best["e22_fr1200"]
    distance = {id(run): int(benchmark.OCCUPANCY - (run["layout"] & reference["layout"]).sum()) for run in tuning}
    figure, axis = plt.subplots(figsize=(6.3, 3.2))
    for algorithm in ("annealing", "genetic", "local_restarts"):
        chosen = [run for run in tuning if run["algorithm"] == algorithm and run is not reference]
        axis.plot([distance[id(run)] for run in chosen], [run["best"] for run in chosen], MARKERS[algorithm], ms=6,
                  color=COLORS[algorithm], mec="white", mew=0.8, label=NAMES[algorithm])
    axis.plot(0, reference["best"], "*", ms=13, color=INK, label="best layout found (GA)")
    axis.axhspan(reference["best"] - 0.3, reference["best"], color="#efefef", zorder=0)
    axis.text(29.5, reference["best"] - 0.02, "within 0.3 dB of the best", fontsize=8, color=SECONDARY, va="top", ha="right")
    axis.axvline(25, color=SECONDARY, lw=1, ls=":"); axis.text(25.3, -2.62, "two random layouts\n(on average)", ha="left", fontsize=8, color=SECONDARY)
    axis.set(xlabel="resonators in a different place than in the best layout (of 50)", ylabel="final J (dB)", xlim=(-1, 30)); axis.grid(axis="y")
    axis.legend(loc="lower left")
    save(figure, "distance")
    near = [run for run in tuning if run["best"] > reference["best"] - 0.3]
    shared = [int((a["layout"] & b["layout"]).sum()) for a, b in combinations(near, 2)]
    numbers["near_best"] = dict(runs=len(near), distinct=len({run["layout"].tobytes() for run in near}), shared_mean=np.mean(shared),
                                shared_range=[min(shared), max(shared)])

    # 6 additivity
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.8, 3.2), width_ratios=(1, 1.25))
    with np.load(study.DATA_DIR / "random_n50_fr1200.npz") as block:
        states = block["states"].astype(int)
    actual, coefficients = data["random/e22_fr1200"], data["additive_coefficients/e22_fr1200"]
    test = np.random.default_rng(0).permutation(len(actual))
    design = np.column_stack([np.ones(len(states)), states])
    weights = np.linalg.lstsq(design[test[:1600]], actual[test[:1600]], rcond=None)[0]
    predicted = design[test[1600:]] @ weights
    residual = actual[test[1600:]] - predicted
    left.plot(predicted, actual[test[1600:]], ".", ms=4, color=COLORS["annealing"], alpha=0.6)
    left.plot([-12, -4], [-12, -4], color=SECONDARY, lw=1)
    left.errorbar(-7.2, -12.2, yerr=residual.std(), fmt="none", color=INK, capsize=4); left.text(-6.9, -12.2, f"error \u00b1{residual.std():.2f} dB", va="center", fontsize=8)
    left.set(xlabel="J predicted by the additive model (dB)", ylabel="actual J (dB)", title="Tuning point, 1.2 kHz"); left.grid()
    numbers["additive_residual"] = [residual.std(), 1 - residual.var() / actual[test[1600:]].var()]
    for position, name in enumerate(SETUPS):
        sample, column = data[f"random/{name}"], SETUPS[name][1]
        right.errorbar(position, np.median(sample), yerr=sample.std(), fmt="o", ms=5, color="#9c9c9c", capsize=3)
        right.plot(position, data[f"additive/{name}"][0][column], "X", ms=8, color="#6a4ce2")
        right.plot(position, best[name]["best"], "*", ms=12, color=COLORS["annealing"])
    right.set_xticks(range(5), [label.replace("near old shaker", "near old\nshaker").replace("tuning point", "tuning\npoint") for label in labels.values()], fontsize=7.5)
    right.set(ylabel="J (dB)", ylim=(-13, 8)); right.grid(axis="y")
    right.legend(handles=[plt.Line2D([], [], marker="*", ms=10, color=COLORS["annealing"], lw=0, label="best layout of this week"),
                          plt.Line2D([], [], marker="X", ms=7, color="#6a4ce2", lw=0, label="50 best sites of the additive model"),
                          plt.Line2D([], [], marker="o", color="#9c9c9c", label="random: median \u00b1 1\u03c3")], loc="upper left", fontsize=7.5)
    save(figure, "additivity")

    # 7 applicability: own drive point vs the other valid ones
    figure, (left, right) = plt.subplots(1, 2, figsize=(6.8, 3.3), sharey=True)
    lines = []
    for position, (name, (place, column, tuning_hz)) in enumerate(SETUPS.items()):
        others = data[f"valid/{tuning_hz:.0f}"]; others = others[others != column]
        everything = data[f"random_all/{tuning_hz:.0f}"]
        key = best[name]["label"] if best[name]["label"].startswith("e") else f"{name}_{best[name]['label']}"
        design_values, sample = data[f"run/{key}"], data[f"random/{name}"]
        random_median = np.median(everything[0], axis=0)
        left.errorbar(position - 0.13, np.median(sample), yerr=sample.std(), fmt="o", ms=5, color="#9c9c9c", capsize=3)
        left.plot(position + 0.13, design_values[0][column], "*", ms=12, color=COLORS["annealing"])
        right.errorbar(position - 0.13, random_median[others].mean(), yerr=random_median[others].std(ddof=1), fmt="o", ms=5, color="#9c9c9c", capsize=3)
        right.errorbar(position + 0.13, design_values[0][others].mean(), yerr=design_values[0][others].std(ddof=1), fmt="*", ms=11, color=COLORS["annealing"], capsize=3)
        target_random, penalty_random = np.median(everything[1], axis=0), np.median(everything[2], axis=0)
        lines.append(f"{place}, {tuning_hz / 1000:.1f}~kHz & {number(design_values[0][column])} & {number(target_random[column])} & "
                     f"{number(design_values[1][column])} & {penalty_random[column]:.2f} & {design_values[2][column]:.2f} & {number(random_median[others].mean())} & "
                     f"{number(design_values[0][others].mean())} & {number(target_random[others].mean())} & "
                     f"{number(design_values[1][others].mean())} & {100 * (design_values[0][others] > 0).mean():.0f}~\\% \\\\")
    (tables / "applicability.tex").write_text("\n".join(lines) + "\n")
    for axis, title in ((left, "At the drive point it was optimized for"), (right, f"At the {len(others)} other drive points")):
        axis.axhline(0, color=SECONDARY, lw=0.8); axis.set_title(title); axis.grid(axis="y")
        axis.set_xticks(range(5), [label.replace("near old shaker", "near old\nshaker").replace("tuning point", "tuning\npoint") for label in labels.values()], fontsize=7)
    left.set_ylabel("J (dB), above 0 = quieter"); left.set_ylim(-13.5, 5)
    left.legend(handles=[plt.Line2D([], [], marker="*", ms=10, color=COLORS["annealing"], lw=0, label="best layout of this week"),
                         plt.Line2D([], [], marker="o", color="#9c9c9c", label="random layouts (median)")], loc="upper left")
    save(figure, "applicability")
    # 9 comparison and criterion (5): one figure and two tables per frequency and look
    def comparison_section(setups, look, name):
        comparison_lines, criterion_lines = [], []
        figure, axes = plt.subplots(len(setups), 2, figsize=(6.8, 2.3 * len(setups)), width_ratios=(1, 1.15), squeeze=False)
        # own x range per setup on the left (J differs by several dB between setups), one common gap axis on the right
        for row, setup in enumerate(setups):
            place, _, tuning_hz = SETUPS[setup]
            finals = comparison_finals(runs, setup, look)
            verdict, winner, comparisons = judge_setup(finals)
            numbers[f"criterion/look{look}/{setup}"] = dict(verdict=verdict, best=winner, comparisons=comparisons,
                                                            finals={key: list(values) for key, values in finals.items()})
            left, right = axes[row]
            for position, algorithm in enumerate(COMPARED):
                values = finals[algorithm]
                chosen = [run for run in comparison_runs(runs, setup, look) if run["algorithm"] == algorithm]
                cells = [NAMES[algorithm], number(values.mean()), f"{values.std(ddof=1):.2f}",
                         f"{number(values.min())} to {number(values.max())}", str(len(values)), period(chosen), duration(chosen)]
                if algorithm == winner:
                    cells[0], cells[1] = rf"\textbf{{{cells[0]}}}", rf"$\mathbf{{{values.mean():+.2f}}}$"
                comparison_lines.append((f"{place}, {tuning_hz / 1000:.1f}~kHz" if position == 0 else "") + " & " + " & ".join(cells) + r" \\")
                left.plot(values, np.full(len(values), position) + 0.18, MARKERS[algorithm], ms=3.5, mfc="white", mec=COLORS[algorithm], zorder=3)
                left.errorbar(values.mean(), position - 0.18, xerr=values.std(ddof=1), fmt=MARKERS[algorithm], ms=5.5, color=COLORS[algorithm], capsize=3, lw=1.5)
            left.set_yticks(range(4), [NAMES[algorithm] for algorithm in COMPARED], fontsize=8); left.invert_yaxis(); left.grid(axis="x")
            left.set_title(f"{place}, {tuning_hz / 1000:.1f} kHz ({len(finals[winner])} seeds)")
            others = [algorithm for algorithm in COMPARED if algorithm != winner]
            for position, algorithm in enumerate(others):
                item = comparisons[algorithm]
                gap, freedom, multiplier = item["gap"], *gap_interval(finals[winner], finals[algorithm])[2:]
                color = COLORS[winner] if item["win"] else "#9c9c9c"
                right.errorbar(gap, position, xerr=[[gap - item["low"]], [item["high"] - gap]], fmt="o", ms=5.5, color=color, capsize=4, lw=1.8)
                label = "clear win" if item["win"] else ("relevant gap ruled out" if item["ruled_out"] else "undecided")
                right.text(1.02, position, label, va="center", fontsize=7.5, transform=right.get_yaxis_transform())
                criterion_lines.append((f"{place}, {tuning_hz / 1000:.1f}~kHz" if position == 0 else "") + f" & {NAMES[winner]} vs {NAMES[algorithm]} & "
                                       f"{number(gap)} & {freedom:.1f} & {multiplier:.2f} & ${item['low']:+.2f}$ to ${item['high']:+.2f}$ & "
                                       + (r"\textbf{clear win}" if item["win"] else label) + " & " + (rf"\textbf{{{verdict}}}" if position == 0 else "") + r" \\")
            right.axvline(0, color=INK, lw=1); right.axvline(0.2, color=SECONDARY, lw=1, ls=":")
            right.set_yticks(range(3), [f"vs {NAMES[algorithm]}" for algorithm in others], fontsize=8); right.invert_yaxis()
            right.set_title(f"lead of {NAMES[winner]}: {verdict}")
            if row < len(setups) - 1:
                comparison_lines.append(r"\midrule"); criterion_lines.append(r"\midrule")
        low = min(axis.get_xlim()[0] for axis in axes[:, 1]); high = max(axis.get_xlim()[1] for axis in axes[:, 1])
        for axis in axes[:, 1]:
            axis.set_xlim(min(low, -0.3), max(high, 1.0))
        for axis in axes[:, 0]:
            axis.set_xlabel("final J (dB), larger is better", fontsize=8)
        axes[-1][1].set_xlabel("gap with 97.5 % interval (dB)")
        save(figure, f"comparison_{name}")
        (tables / f"comparison_{name}.tex").write_text("\n".join(comparison_lines) + "\n")
        (tables / f"criterion_{name}.tex").write_text("\n".join(criterion_lines) + "\n")

    def look_is_complete(setups, look):
        return all(len(comparison_finals(runs, setup, look).get(algorithm, [])) == 10 * look
                   for setup in setups for algorithm in COMPARED)

    setups_1200, setups_2000 = COMPARISON_SETUPS[:2], COMPARISON_SETUPS[2:]
    comparison_section(setups_1200, 1, "1200")
    if look_is_complete(setups_2000, 1):
        comparison_section(setups_2000, 1, "2000")
    if look_is_complete(setups_1200, 2):
        comparison_section(setups_1200, 2, "1200_20_seeds")
    final = {}                                     # per setup the last complete look (the reserve only where undecided)
    for setup in COMPARISON_SETUPS:
        for look in (2, 1):
            if f"criterion/look{look}/{setup}" in numbers:
                final[setup] = (look, numbers[f"criterion/look{look}/{setup}"]["verdict"]); break
    if len(final) == 4:
        numbers["criterion/overall"] = dict(verdict=overall_verdict({setup: verdict for setup, (_, verdict) in final.items()}),
                                            per_setup={setup: dict(look=look, verdict=verdict) for setup, (look, verdict) in final.items()})

    # 9b random search with the full budget (3 seeds; not part of criterion 5)
    lines = []
    for setup in COMPARISON_SETUPS:
        place, _, tuning_hz = SETUPS[setup]
        searches = sorted((run for run in runs if run["setup"] == setup and run["algorithm"] == "random_search"), key=lambda run: run["seed"])
        if len(searches) < 3:
            continue
        values = np.array([run["best"] for run in searches])
        finals = comparison_finals(runs, setup, 1)
        winner = max(finals, key=lambda algorithm: finals[algorithm].mean())
        worst = min(finals, key=lambda algorithm: finals[algorithm].mean())
        sample_best = data[f"random/{setup}"].max()
        numbers[f"random_search/{setup}"] = dict(seeds=list(values), mean=values.mean(), best_of_2000=sample_best,
                                                 best_algorithm=winner, best_mean=finals[winner].mean(),
                                                 worst_algorithm=worst, worst_mean=finals[worst].mean())
        lines.append(f"{place}, {tuning_hz / 1000:.1f}~kHz & {number(sample_best)} & ${', '.join(f'{value:+.2f}' for value in values)}$ & "
                     f"{number(values.mean())} & {NAMES[worst]}: {number(finals[worst].mean())} & "
                     rf"\textbf{{{NAMES[winner]}}}: $\mathbf{{{finals[winner].mean():+.2f}}}$ & {finals[winner].mean() - values.mean():.2f} \\")
    (tables / "random_search.tex").write_text("\n".join(lines) + "\n")

    # 10 tuning at 2.0 kHz (2 seeds)
    groups_2000 = group_runs([run for run in runs if run["setup"] == "e22_fr2000"], lambda run: run["setting"])
    lines = []
    for algorithm, current in (("annealing", "annealing_start0.2_end0.005"), ("genetic", "genetic_pop200_tournament2_plus")):
        chosen = sorted((name for name in groups_2000 if SETTING_NAMES[name][1] == algorithm), key=lambda name: -mean_and_spread(groups_2000[name])[0])
        reference = mean_and_spread(groups_2000[current])[0]
        for name in chosen:
            mean, _, values = mean_and_spread(groups_2000[name])
            seeds = ", ".join(f"{value:+.2f}" for value in values)
            label = SETTING_NAMES[name][0] + (" (chosen)" if name == current else "")
            lines.append(f"{NAMES[algorithm]} & {label} & ${seeds}$ & {number(mean)} & {mean - reference:+.2f} & "
                         f"{period(groups_2000[name])} & {duration(groups_2000[name])} \\\\")
            numbers[f"tuning_2000/{name}"] = [mean, mean - reference]
        lines.append(r"\midrule" if algorithm == "annealing" else "")
    (tables / "tuning_2000.tex").write_text("\n".join(lines) + "\n")

    # 8 criterion (5): invented examples
    figure, axis = plt.subplots(figsize=(6.3, 3.0))
    examples = [("against the GA", 0.10, 0.29), ("against greedy + local", 0.40, 0.29), ("against local restarts", 0.60, 0.29),
                ("equal: relevant gap ruled out", 0.05, 0.10), ("too wide to decide", 0.25, 0.29)]
    verdicts = ("no clear win", "clear win", "clear win", "practically equal", "undecided")
    for row, ((name, gap, half), verdict) in enumerate(zip(examples, verdicts)):
        position = row + (0.6 if row > 2 else 0)
        color = COLORS["annealing"] if verdict == "clear win" else "#9c9c9c"
        axis.errorbar(gap, position, xerr=half, fmt="o", ms=6, color=color, capsize=4, lw=1.8)
        axis.text(1.0, position, verdict, va="center", fontsize=8.5)
    axis.axvline(0, color=INK, lw=1); axis.axvline(0.2, color=SECONDARY, lw=1, ls=":")
    axis.text(0.01, -0.75, "no gap", fontsize=8, color=SECONDARY); axis.text(0.21, -0.75, "relevant from 0.2 dB", fontsize=8, color=SECONDARY)
    axis.set_yticks([0, 1, 2, 3.6, 4.6], [example[0] for example in examples]); axis.set(xlim=(-0.25, 1.25), ylim=(5.1, -1.05))
    axis.set_xlabel("gap between the mean final J of two algorithms (dB)")
    save(figure, "criterion_five")
    for name in SETUPS:
        values = data[f"additive_r2/{name}"]
        numbers[f"r2/{name}"] = [values.mean(), values.std(ddof=1), float(data[f"additive/{name}"][0][SETUPS[name][1]])]
    with open(REPORT_DIR / "numbers.json", "w") as handle:
        json.dump(numbers, handle, indent=2, default=float)
    print(json.dumps(numbers, indent=1, default=float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("evaluate", "report"))
    if parser.parse_args().phase == "evaluate":
        phase_evaluate()
    else:
        phase_report()
