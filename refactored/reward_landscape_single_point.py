"""Single drive point with the r_nf exclusion zone (2026-12-07): the setup of most papers, on the stored landscape data.

Question: if the reward uses one fixed drive point (outside r_nf(1.2 kHz) = 3.18 cm of every site), how does the
landscape look, what does an optimizer (greedy) find, and how much of it carries over to the rest of the plate
(the other 50 valid stored drive points)?

Reward: the rectified reward (hinge over G only, lambda_h = 1, tau = 1 dB) at the chosen drive point alone.
Points: the valid stored drive point closest to the old shaker (1/3, 1/3) (the shaker itself is 2.4 cm from site 33,
inside the zone), the one closest to the plate center, the one closest to the corner region (0.85, 0.15).
Post-processing of the stored random layouts; greedy (nested to 90 sites) and its leave-one-out on the fast path.

Run (from refactored/): OMP_NUM_THREADS=1 python -u reward_landscape_single_point.py
Output: results/reward_landscape/single_point/ (summary.json, data/, figures/)."""
import json
import multiprocessing
import time

import numpy as np
from scipy.stats import spearmanr

import reward_landscape_study as study
from multi_excitation_reward import select_excitations
from reward_landscape_analysis import near_field_radius, decomposition, COLORS
from reward_landscape_rectified import per_drive_point, drive_point_filter, rectified_reward_task
from reward_landscape_study import STATE, DATA_DIR, OUTPUT_DIR, TUNINGS_HZ, OCCUPANCIES, WORKERS, target_rows

SINGLE_DIR = OUTPUT_DIR / "single_point"
SINGLE_DATA = SINGLE_DIR / "data"
SINGLE_FIGURES = SINGLE_DIR / "figures"
REFERENCE_POSITIONS = {"near old shaker": (1 / 3, 1 / 3), "center": (0.5, 0.5), "corner region": (0.85, 0.15)}


def spearman(a, b):
    return float(spearmanr(a, b).statistic)


def choose_points(drive_points, valid):
    """Stored column of the valid drive point closest to each reference position."""
    chosen = {}
    for name, position in REFERENCE_POSITIONS.items():
        distance = np.linalg.norm(drive_points[valid] - np.array(position), axis=1)
        chosen[name] = int(valid[int(np.argmin(distance))])
    return chosen


def run_greedy(precompute, setup, column, log):
    """Greedy for one drive point at all tunings (+ leave-one-out of the greedy layouts); cached."""
    STATE["filtered_reward"] = np.array([column])
    STATE["filtered_precompute"] = select_excitations(precompute, [column])
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        for tuning in TUNINGS_HZ:
            path = SINGLE_DATA / f"greedy_e{column}_fr{tuning:.0f}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            state = np.zeros(100, dtype=int)
            order, history = [], []
            for _ in range(max(OCCUPANCIES)):
                candidates = np.flatnonzero(state == 0)
                values = pool.map(rectified_reward_task,
                                  [(np.where(np.arange(100) == site, 1, state), tuning) for site in candidates], chunksize=2)
                best = int(candidates[int(np.argmax(values))])
                state[best] = 1
                order.append(best); history.append(float(np.max(values)))
            greedy_states = [np.isin(np.arange(100), order[:occupancy]).astype(int) for occupancy in OCCUPANCIES]
            outputs = pool.map(study.evaluate_full, [(greedy_state, tuning) for greedy_state in greedy_states])
            importance = []
            for greedy_state in greedy_states:
                occupied = np.flatnonzero(greedy_state)
                reward = rectified_reward_task((greedy_state, tuning))
                reduced = pool.map(rectified_reward_task,
                                   [(np.where(np.arange(100) == site, 0, greedy_state), tuning) for site in occupied], chunksize=2)
                importance.append(np.full(100, np.nan))
                importance[-1][occupied] = reward - np.array(reduced)
            np.savez(path, order=np.array(order), greedy_reward=np.array(history), states=np.array(greedy_states),
                     energies=np.stack([item[0] for item in outputs]), importance=np.array(importance))
            log(f"drive point {column}, f_r {tuning:.0f} Hz: greedy + leave-one-out {(time.perf_counter() - start) / 60:.1f} min")


def analyze(points, sets, bare_file, log):
    bare = (bare_file["energies_default"][0], bare_file["energies_default"][1])
    drive_points, sites = bare_file["drive_points"], bare_file["site_positions"]
    summary = dict(points={name: dict(column=column, position=drive_points[column].tolist(),
                                      nearest_site_cm=float(100 * np.linalg.norm(sites - drive_points[column], axis=1).min()))
                           for name, column in points.items()}, results={})
    plots = {}
    for name, column in points.items():
        others = np.array([c for c in sets["valid"] if c != column])
        distance_to_point = np.linalg.norm(sites - drive_points[column], axis=1)
        summary["results"][name] = {}
        plots[name] = {}
        for tuning in TUNINGS_HZ:
            rows = target_rows(tuning)
            greedy = np.load(SINGLE_DATA / f"greedy_e{column}_fr{tuning:.0f}.npz")
            special = np.load(DATA_DIR / f"special_fr{tuning:.0f}.npz")
            single = per_drive_point(special["energies"][:100], bare[0], tuning)[0]
            full = per_drive_point(special["energies"][100:101], bare[0], tuning)[0][0]
            entry = dict(full_lattice=dict(at_point=float(full[column]), other_points=float(full[others].mean())),
                         single_site=dict(best_site=int(np.argmax(single[:, column])), best_at_point=float(single[:, column].max()),
                                          best_site_distance_cm=float(100 * distance_to_point[int(np.argmax(single[:, column]))]),
                                          best_site_other_points=float(single[int(np.argmax(single[:, column])), others].mean())),
                         occupancies={})
            plots[name][tuning] = {}
            for index, occupancy in enumerate(OCCUPANCIES):
                with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                    energies = block["energies"]
                matrix = per_drive_point(energies, bare[0], tuning)[0]
                at_point = matrix[:, column]
                elsewhere = matrix[:, others].mean(1)
                pairwise = [spearman(at_point, matrix[:, other]) for other in others]
                top = np.argsort(at_point)[::-1][:max(1, len(at_point) // 100)]
                greedy_matrix = per_drive_point(greedy["energies"][index][None], bare[0], tuning)[0][0]
                greedy_at, greedy_elsewhere = float(greedy_matrix[column]), float(greedy_matrix[others].mean())
                importance = greedy["importance"][index]
                occupied = ~np.isnan(importance)
                order = np.argsort(np.where(occupied, importance, -np.inf))[::-1][:3]
                entry["occupancies"][occupancy] = dict(
                    at_point=dict(quantiles={q: float(np.quantile(at_point, q)) for q in (0.0, 0.05, 0.5, 0.95, 0.99, 1.0)},
                                  share_positive=float(np.mean(at_point > 0)), spread_db=float(at_point.std())),
                    elsewhere=dict(median=float(np.median(elsewhere)), p99=float(np.quantile(elsewhere, 0.99))),
                    transfer=dict(spearman_point_vs_plate_average=spearman(at_point, elsewhere),
                                  spearman_point_vs_other_points_median=float(np.median(pairwise)),
                                  top1pct_at_point_mean=float(at_point[top].mean()),
                                  top1pct_elsewhere_mean=float(elsewhere[top].mean()),
                                  top1pct_elsewhere_gain_over_median=float(elsewhere[top].mean() - np.median(elsewhere))),
                    greedy=dict(at_point=greedy_at, elsewhere=greedy_elsewhere,
                                gain_at_point_over_random_median=greedy_at - float(np.median(at_point)),
                                gain_elsewhere_over_random_median=greedy_elsewhere - float(np.median(elsewhere)),
                                sites=np.flatnonzero(greedy["states"][index]).tolist(),
                                decomposition_at_point=decomposition(greedy["energies"][index], bare, rows, np.array([column])),
                                decomposition_elsewhere=decomposition(greedy["energies"][index], bare, rows, others),
                                top3_importance=[dict(site=int(site), importance_db=float(importance[site]),
                                                      distance_cm=float(100 * distance_to_point[site])) for site in order],
                                importance_vs_distance_spearman=spearman(importance[occupied], -distance_to_point[occupied])))
                plots[name][tuning][occupancy] = dict(at_point=at_point, elsewhere=elsewhere, greedy=(greedy_at, greedy_elsewhere),
                                                      importance=importance[occupied], distance=distance_to_point[occupied])
                item = entry["occupancies"][occupancy]
                log(f"{name} (column {column}), f_r {tuning:.0f} Hz, N_A {occupancy}: greedy gain at point "
                    f"{item['greedy']['gain_at_point_over_random_median']:+.2f}, elsewhere "
                    f"{item['greedy']['gain_elsewhere_over_random_median']:+.2f} dB; Spearman point vs plate "
                    f"{item['transfer']['spearman_point_vs_plate_average']:.2f}")
            summary["results"][name][f"{tuning:.0f}"] = entry
    with open(SINGLE_DIR / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    return summary, plots


def make_figures(summary, plots, points, bare_file, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SINGLE_FIGURES.mkdir(parents=True, exist_ok=True)
    drive_points, sites = bare_file["drive_points"], bare_file["site_positions"]
    marker_colors = dict(zip(points, (COLORS["full"], COLORS["greedy"], COLORS["best"])))

    # 1. the chosen points
    figure, axis = plt.subplots(figsize=(5.5, 5.2), layout="constrained")
    for site in sites:
        axis.add_patch(plt.Circle(site, radius, color="#b0b0b0", alpha=0.35, lw=0))
    axis.scatter(sites[:, 0], sites[:, 1], s=8, color="#6b6b6b", label="sites")
    axis.plot(1 / 3, 1 / 3, marker="*", ms=12, color="#0b0b0b", ls="none", label="old shaker")
    for name, column in points.items():
        axis.plot(*drive_points[column], marker="o", ms=8, color=marker_colors[name], ls="none", label=name)
    axis.set_xlim(0, 1); axis.set_ylim(0, 1); axis.set_aspect("equal"); axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, loc="upper right"); axis.set_title("Single drive points (circles: exclusion zone)", fontsize=9)
    figure.savefig(SINGLE_FIGURES / "drive_points.pdf"); plt.close(figure)

    # 2. transfer scatter per point: reward at the point vs mean over the other valid points
    for name, column in points.items():
        figure, axes = plt.subplots(len(TUNINGS_HZ), len(OCCUPANCIES), figsize=(9.5, 9), layout="constrained")
        for row, tuning in enumerate(TUNINGS_HZ):
            for col, occupancy in enumerate(OCCUPANCIES):
                data = plots[name][tuning][occupancy]
                transfer = summary["results"][name][f"{tuning:.0f}"]["occupancies"][occupancy]["transfer"]
                axis = axes[row, col]
                axis.scatter(data["at_point"], data["elsewhere"], s=1, alpha=0.3, color=COLORS["full"])
                axis.plot(*data["greedy"], marker="D", color=COLORS["greedy"], ls="none", label="greedy")
                axis.set_title(f"{tuning / 1000:.1f} kHz, {occupancy} %: Spearman "
                               f"{transfer['spearman_point_vs_plate_average']:.2f}", fontsize=7)
                axis.grid(True, alpha=0.3)
                if row == len(TUNINGS_HZ) - 1:
                    axis.set_xlabel(f"J at drive point {column} (dB)")
                if col == 0:
                    axis.set_ylabel("Jbar, other 50 points (dB)")
        axes[0, 0].legend(fontsize=7)
        figure.suptitle(f"{name}: single-point reward vs the rest of the plate", fontsize=9)
        figure.savefig(SINGLE_FIGURES / f"transfer_{name.replace(' ', '_')}.pdf"); plt.close(figure)

    # 3. greedy gain over the random median: at the point vs elsewhere
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        positions = np.arange(len(OCCUPANCIES))
        for offset, (name, column) in enumerate(points.items()):
            entries = [summary["results"][name][f"{tuning:.0f}"]["occupancies"][occupancy]["greedy"] for occupancy in OCCUPANCIES]
            axis.bar(positions + (offset - 1) * 0.27, [e["gain_at_point_over_random_median"] for e in entries], width=0.25,
                     color=marker_colors[name], alpha=0.35, label=f"{name}: at point" if tuning == TUNINGS_HZ[0] else None)
            axis.bar(positions + (offset - 1) * 0.27, [e["gain_elsewhere_over_random_median"] for e in entries], width=0.13,
                     color=marker_colors[name], label=f"{name}: elsewhere" if tuning == TUNINGS_HZ[0] else None)
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.set_xticks(positions, [f"{occupancy} %" for occupancy in OCCUPANCIES])
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9); axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("greedy gain over random median (dB)"); axes[0].legend(fontsize=6)
    figure.savefig(SINGLE_FIGURES / "greedy_gain_transfer.pdf"); plt.close(figure)

    # 4. leave-one-out importance of the greedy layouts vs distance to the drive point
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        for name in points:
            for occupancy, marker in zip(OCCUPANCIES, ("o", "s", "^")):
                data = plots[name][tuning][occupancy]
                axis.scatter(100 * data["distance"], data["importance"], s=8, alpha=0.6, marker=marker,
                             color=marker_colors[name], label=f"{name}, {occupancy} %" if tuning == TUNINGS_HZ[0] else None)
        axis.axvline(100 * radius, color="#0b0b0b", lw=0.8, ls="--")
        axis.axhline(0, color="#6b6b6b", lw=0.8); axis.grid(True, alpha=0.3)
        axis.set_xlabel("distance to the drive point (cm)"); axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9)
    axes[0].set_ylabel("leave-one-out importance (dB)"); axes[0].legend(fontsize=5, ncol=3)
    figure.savefig(SINGLE_FIGURES / "leave_one_out_importance.pdf"); plt.close(figure)


def main():
    SINGLE_DATA.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def log(message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] (+{(time.perf_counter() - start) / 60:.1f} min) {message}"
        print(line, flush=True)
        with open(SINGLE_DIR / "progress.log", "a") as handle:
            handle.write(line + "\n")

    bare_file = np.load(DATA_DIR / "bare.npz")
    radius = near_field_radius(1200.0)
    sets = drive_point_filter(bare_file["drive_points"][:64], bare_file["site_positions"], radius)
    points = choose_points(bare_file["drive_points"], sets["valid"])
    log(f"points: { {name: (column, bare_file['drive_points'][column].round(3).tolist()) for name, column in points.items()} }")
    full, setup = study.load_production_precompute()
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    precompute = select_excitations(full, np.array(preflight["columns"]))
    del full
    study.initialize_worker_state(precompute, setup.plate_config, precompute.f_values)
    for column in points.values():
        run_greedy(precompute, setup, column, log)
    summary, plots = analyze(points, sets, bare_file, log)
    make_figures(summary, plots, points, bare_file, radius)
    log("done")


if __name__ == "__main__":
    main()
