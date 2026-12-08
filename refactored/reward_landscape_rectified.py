"""Step 1 after the landscape study (2026-12-07): the rectified reward on the stored data.

Changes against reward_landscape_study.py (Dylan's decisions of 2026-12-07):
  - drive points within r_nf(1.2 kHz) = 3.2 cm of any resonator site are dropped (one radius for all tunings),
    which leaves 13 / 13 / 25 of the stored 16 / 16 / 32 reward / second / held-out drive points;
  - the hinge penalty runs over G only (no longer T u G).

Post-processing of the stored band energies (no new solves): all random-layout checks, the 2 x 2 variant table
(old / new penalty x all / filtered drive points), the noise measures (standard error, pairwise resolution,
ranking agreement vs N_e). Fast-path evaluations (minutes): greedy and leave-one-out with the rectified reward,
the band-edge robustness check R on 1000 layouts per block (its band energies were not stored).

Run (from refactored/): OMP_NUM_THREADS=1 python -u reward_landscape_rectified.py
Output: results/reward_landscape/rectified/ (summary.json, data/, figures/)."""
import json
import multiprocessing
import time

import numpy as np
from scipy.stats import spearmanr

import reward_landscape_study as study
from band_conventions import band_center_hz
from multi_excitation_reward import evaluate_layout, select_excitations
from reward_landscape_analysis import near_field_radius, top_overlap, decomposition, BAND_CENTERS, COLORS
from reward_landscape_study import (STATE, DATA_DIR, OUTPUT_DIR, TUNINGS_HZ, OCCUPANCIES, REWARD_SET, SECOND_SET,
                                    HELD_OUT_SET, PENALTY_WEIGHTS, RESONATOR_GAMMA, WORKERS, reward_from_energies,
                                    target_rows)

RECTIFIED_DIR = OUTPUT_DIR / "rectified"
RECTIFIED_DATA = RECTIFIED_DIR / "data"
RECTIFIED_FIGURES = RECTIFIED_DIR / "figures"
ROBUSTNESS_SAMPLE = 1000
PAIR_COUNT = 20000
CURVE_SIZES = (2, 4, 8, 12, 16, 20, 25)
CURVE_REPEATS = 20
SEED = 20261207
BAND_COUNT = len(BAND_CENTERS)


def guard_rows(tuning_hz):
    """Rows of G (all bands of the range that are not in T)."""
    target = set(target_rows(tuning_hz))
    return [row for row in range(BAND_COUNT) if row not in target]


def half_rows(rows):
    """Rows of the half-band matrix that belong to the given third-octave rows (two halves per band)."""
    return [2 * row + half for row in rows for half in (0, 1)]


def drive_point_filter(drive_points, sites, radius):
    """Stored columns 0-63 whose distance to every site exceeds radius, split into the three sets."""
    distance = np.linalg.norm(drive_points[:, None, :] - sites[None, :, :], axis=2).min(1)
    keep = distance > radius
    pick = lambda subset: np.array([column for column in subset if keep[column]])
    return dict(reward=pick(REWARD_SET), second=pick(SECOND_SET), held_out=pick(HELD_OUT_SET),
                valid=pick(np.arange(64)), distance=distance)


def per_drive_point(energies, bare_radiated, tuning_hz, penalty_weight=1.0, guard_only=True):
    """(J^(e), IL_T^(e), penalty^(e)) for all stored columns; energies (L, 4, n_b, n_e)."""
    return reward_from_energies(bare_radiated[None], energies[:, 0].astype(float), target_rows(tuning_hz),
                                penalty_weight, penalty_rows=guard_rows(tuning_hz) if guard_only else None)


def spearman(a, b):
    return float(spearmanr(a, b).statistic)


# --- noise measures ---

def noise_measures(reward_matrix, sets, generator):
    """reward_matrix: J^(e) (L, n_e). Standard error, the N_e needed for SE <= 1/4 of the true spread between
    layouts, and the pairwise check (pairs resolved on the reward set and their agreement with the held-out set)."""
    on_reward = reward_matrix[:, sets["reward"]]
    count = on_reward.shape[1]
    mean_reward = on_reward.mean(1)
    # spread over drive points after removing each drive point's offset common to all layouts (that offset shifts
    # every layout equally and cannot change a ranking): the layout x drive-point interaction
    spread_over_drive_points = (on_reward - on_reward.mean(0, keepdims=True)).std(1, ddof=1)
    observed_variance = mean_reward.var(ddof=1)
    noise_variance = np.mean(spread_over_drive_points ** 2) / count
    true_variance = observed_variance - noise_variance
    needed = float(16 * np.mean(spread_over_drive_points ** 2) / true_variance) if true_variance > 0 else float("inf")
    first, second = generator.integers(0, len(reward_matrix), (2, PAIR_COUNT))
    differences = on_reward[first] - on_reward[second]
    mean_difference = differences.mean(1)
    standard_error = differences.std(1, ddof=1) / np.sqrt(count)
    resolved = np.abs(mean_difference) > 2 * standard_error
    held = reward_matrix[:, sets["held_out"]].mean(1)
    agrees = np.sign(mean_difference) == np.sign(held[first] - held[second])
    return dict(drive_points=int(count), spread_over_drive_points_db=float(np.mean(spread_over_drive_points)),
                standard_error_db=float(np.sqrt(noise_variance)), spread_between_layouts_observed_db=float(np.sqrt(observed_variance)),
                spread_between_layouts_true_db=float(np.sqrt(max(true_variance, 0.0))),
                drive_points_needed_for_se_quarter_spread=needed,
                pairwise_resolved_share=float(resolved.mean()),
                pairwise_held_out_agreement_resolved=float(agrees[resolved].mean()) if resolved.any() else float("nan"),
                pairwise_held_out_agreement_all=float(agrees.mean()),
                pairwise_paired_standard_error_db=float(np.median(standard_error)))


def agreement_curve(reward_matrix, valid, generator):
    """Spearman of Jbar between two disjoint random subsets of size N of the valid drive points, mean and std."""
    curve = {}
    for size in CURVE_SIZES:
        if 2 * size > len(valid):
            continue
        values = []
        for _ in range(CURVE_REPEATS):
            chosen = generator.permutation(valid)
            values.append(spearman(reward_matrix[:, chosen[:size]].mean(1), reward_matrix[:, chosen[size:2 * size]].mean(1)))
        curve[size] = dict(mean=float(np.mean(values)), std=float(np.std(values)))
    return curve


# --- fast-path workers (fork: STATE of reward_landscape_study is shared) ---

def filtered_radiated_energies(state, tuning_hz):
    stiffness, mass = STATE["resonators"][tuning_hz]
    power = evaluate_layout(STATE["filtered_precompute"], np.asarray(state), stiffness, mass, RESONATOR_GAMMA,
                            variants=("resonator",))["resonator"]["radiated_power"]
    return {name: weights @ power for name, weights in STATE["sets"].items()}


def rectified_reward_task(task):
    """Jbar of the rectified reward on the filtered reward set (greedy, leave-one-out)."""
    state, tuning_hz = task
    energies = filtered_radiated_energies(state, tuning_hz)
    bare = STATE["bare_energies"]["default"][0][:, STATE["filtered_reward"]]
    return float(reward_from_energies(bare, energies["default"], target_rows(tuning_hz),
                                      penalty_rows=guard_rows(tuning_hz))[0].mean())


def robustness_task(task):
    """Jbar of the rectified reward with the default bands, edges x1.05 / x0.95 and the hinge on half bands."""
    state, tuning_hz = task
    energies = filtered_radiated_energies(state, tuning_hz)
    columns = STATE["filtered_reward"]
    rows, guard = target_rows(tuning_hz), guard_rows(tuning_hz)
    output = {}
    for name in ("default", "edges_up", "edges_down"):
        bare = STATE["bare_energies"][name][0][:, columns]
        output[name] = float(reward_from_energies(bare, energies[name], rows, penalty_rows=guard)[0].mean())
    output["halves"] = float(reward_from_energies(
        STATE["bare_energies"]["default"][0][:, columns], energies["default"], rows,
        hinge_bare=STATE["bare_energies"]["halves"][0][:, columns], hinge_layout=energies["halves"],
        penalty_rows=half_rows(guard))[0].mean())
    return output


def run_fast_path_parts(sets, log):
    """Greedy (nested to 90 sites), leave-one-out, robustness sample; cached in rectified/data."""
    full, setup = study.load_production_precompute()
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    precompute = select_excitations(full, np.array(preflight["columns"]))
    del full
    study.initialize_worker_state(precompute, setup.plate_config, precompute.f_values)
    STATE["filtered_reward"] = sets["reward"]
    STATE["filtered_precompute"] = select_excitations(precompute, sets["reward"])
    bare_radiated = STATE["bare_energies"]["default"][0]
    context = multiprocessing.get_context("fork")
    with context.Pool(WORKERS) as pool:
        for tuning in TUNINGS_HZ:
            path = RECTIFIED_DATA / f"greedy_fr{tuning:.0f}.npz"
            if not path.exists():
                start = time.perf_counter()
                state = np.zeros(100, dtype=int)
                order, history = [], []
                for step in range(max(OCCUPANCIES)):
                    candidates = np.flatnonzero(state == 0)
                    tasks = [(np.where(np.arange(100) == site, 1, state), tuning) for site in candidates]
                    values = pool.map(rectified_reward_task, tasks, chunksize=2)
                    best = int(candidates[int(np.argmax(values))])
                    state[best] = 1
                    order.append(best); history.append(float(np.max(values)))
                    if (step + 1) % 10 == 0:
                        log(f"greedy f_r {tuning:.0f} Hz: {step + 1} sites, Jbar {history[-1]:+.3f} dB "
                            f"({(time.perf_counter() - start) / 60:.1f} min)")
                greedy_states = [np.isin(np.arange(100), order[:occupancy]).astype(int) for occupancy in OCCUPANCIES]
                outputs = pool.map(study.evaluate_full, [(greedy_state, tuning) for greedy_state in greedy_states])
                np.savez(path, order=np.array(order), greedy_reward=np.array(history), states=np.array(greedy_states),
                         energies=np.stack([item[0] for item in outputs]))
            path = RECTIFIED_DATA / f"leave_one_out_fr{tuning:.0f}.npz"
            if not path.exists():
                greedy = np.load(RECTIFIED_DATA / f"greedy_fr{tuning:.0f}.npz")
                records = []
                for occupancy_index, occupancy in enumerate(OCCUPANCIES):
                    with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                        matrix = per_drive_point(block["energies"], bare_radiated, tuning)[0]
                        top = np.argsort(matrix[:, sets["reward"]].mean(1))[::-1][:5]
                        layouts = [(f"random top {rank + 1}", block["states"][index].astype(int)) for rank, index in enumerate(top)]
                    layouts.append(("greedy", greedy["states"][occupancy_index]))
                    for name, state in layouts:
                        reward = rectified_reward_task((state, tuning))
                        occupied = np.flatnonzero(state)
                        reduced = pool.map(rectified_reward_task,
                                           [(np.where(np.arange(100) == site, 0, state), tuning) for site in occupied], chunksize=2)
                        records += [(occupancy, name, int(site), reward, reward - value) for site, value in zip(occupied, reduced)]
                    log(f"leave-one-out f_r {tuning:.0f} Hz, N_A {occupancy} done")
                np.savez(path, occupancy=np.array([r[0] for r in records]), layout=np.array([r[1] for r in records]),
                         site=np.array([r[2] for r in records]), reward=np.array([r[3] for r in records]),
                         importance=np.array([r[4] for r in records]))
            for occupancy in OCCUPANCIES:
                path = RECTIFIED_DATA / f"robustness_n{occupancy}_fr{tuning:.0f}.npz"
                if path.exists():
                    continue
                start = time.perf_counter()
                with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                    sample = np.random.default_rng(SEED + occupancy).choice(len(block["states"]), ROBUSTNESS_SAMPLE, replace=False)
                    states = block["states"][sample].astype(int)
                outputs = pool.map(robustness_task, [(state, tuning) for state in states], chunksize=4)
                np.savez(path, sample=sample, **{name: np.array([item[name] for item in outputs])
                                                  for name in ("default", "edges_up", "edges_down", "halves")})
                log(f"robustness f_r {tuning:.0f} Hz, N_A {occupancy}: {(time.perf_counter() - start) / 60:.1f} min")


# --- analysis ---

def analyze(sets, bare_file, radius, log):
    bare = (bare_file["energies_default"][0], bare_file["energies_default"][1])
    sites = bare_file["site_positions"]
    drive_points = bare_file["drive_points"]
    distance_to_reward = np.linalg.norm(sites[:, None, :] - drive_points[None, sets["reward"], :], axis=2).min(1)
    original_sets = dict(reward=REWARD_SET, second=SECOND_SET, held_out=HELD_OUT_SET)
    generator = np.random.default_rng(SEED)
    summary = dict(exclusion_radius_m=radius, drive_point_sets={name: sets[name].tolist()
                                                                for name in ("reward", "second", "held_out", "valid")},
                   tunings={})
    plots = {}
    for tuning in TUNINGS_HZ:
        rows = target_rows(tuning)
        tuning_radius = near_field_radius(tuning)
        result = dict(near_field_radius_m=tuning_radius, guard_bands_hz=[BAND_CENTERS[row] for row in guard_rows(tuning)],
                      occupancies={})
        special = np.load(DATA_DIR / f"special_fr{tuning:.0f}.npz")
        single_matrix = per_drive_point(special["energies"][:100], bare[0], tuning)[0]
        single = single_matrix[:, sets["reward"]].mean(1)
        full_matrix = per_drive_point(special["energies"][100:101], bare[0], tuning)[0][0]
        result["full_lattice"] = dict(reward=float(full_matrix[sets["reward"]].mean()),
                                      reward_held_out=float(full_matrix[sets["held_out"]].mean()),
                                      decomposition=decomposition(special["energies"][100], bare, rows, sets["reward"]))
        result["single_site"] = dict(best_site=int(np.argmax(single)), best_reward=float(single.max()),
                                     median_reward=float(np.median(single)), D3_best_single_le_1dB=bool(single.max() <= 1.0),
                                     rewards=single.tolist())
        greedy = np.load(RECTIFIED_DATA / f"greedy_fr{tuning:.0f}.npz")
        loo = np.load(RECTIFIED_DATA / f"leave_one_out_fr{tuning:.0f}.npz")
        plots[tuning] = dict(single=single, random={})
        for occupancy_index, occupancy in enumerate(OCCUPANCIES):
            with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                energies = block["energies"]
                states = block["states"]
            matrix, target, penalty = per_drive_point(energies, bare[0], tuning)
            reward = matrix[:, sets["reward"]].mean(1)
            reward_second = matrix[:, sets["second"]].mean(1)
            reward_both = matrix[:, np.concatenate([sets["reward"], sets["second"]])].mean(1)
            reward_held = matrix[:, sets["held_out"]].mean(1)
            checks = dict(C1=spearman(reward, reward_both), C2=spearman(reward, reward_second),
                          C3=top_overlap(reward, reward_held))
            checks.update(C1_pass=checks["C1"] >= 0.95, C2_pass=checks["C2"] >= 0.90, C3_pass=checks["C3"] >= 0.75)
            # which change matters: C2 and C3 for old / new penalty x all / filtered drive points
            variants = {}
            for penalty_name, guard_only in (("T_u_G", False), ("G_only", True)):
                variant_matrix = per_drive_point(energies, bare[0], tuning, guard_only=guard_only)[0]
                for set_name, chosen in (("all", original_sets), ("filtered", sets)):
                    first = variant_matrix[:, chosen["reward"]].mean(1)
                    variants[f"{penalty_name}, {set_name}"] = dict(
                        C2=spearman(first, variant_matrix[:, chosen["second"]].mean(1)),
                        C3=top_overlap(first, variant_matrix[:, chosen["held_out"]].mean(1)))
            noise = noise_measures(matrix, sets, generator)
            curve = agreement_curve(matrix, sets["valid"], generator)
            greedy_energies = greedy["energies"][occupancy_index]
            greedy_matrix = per_drive_point(greedy_energies[None], bare[0], tuning)[0][0]
            greedy_reward, greedy_held = float(greedy_matrix[sets["reward"]].mean()), float(greedy_matrix[sets["held_out"]].mean())
            percentile_99 = float(np.quantile(reward_held, 0.99))
            overfitting = dict(greedy_reward=greedy_reward, greedy_held_out=greedy_held, random_held_out_p99=percentile_99,
                               O1_pass=bool(greedy_held >= greedy_reward - 1.0 and greedy_held >= percentile_99))
            mask = loo["occupancy"] == occupancy
            importance, loo_sites, loo_layouts = loo["importance"][mask], loo["site"][mask], loo["layout"][mask]
            distance = distance_to_reward[loo_sites]
            top3 = []
            for layout_name in np.unique(loo_layouts):
                chosen = loo_layouts == layout_name
                for index in np.argsort(importance[chosen])[::-1][:3]:
                    top3.append(dict(layout=str(layout_name), site=int(loo_sites[chosen][index]),
                                     importance_db=float(importance[chosen][index]),
                                     distance_cm=float(100 * distance[chosen][index])))
            correlation = spearman(importance, -distance)
            drive_point = dict(D1=correlation, D1_pass=correlation <= 0.3,
                               D2_pass=all(item["distance_cm"] > 100 * tuning_radius for item in top3),
                               top3_within_5cm=[item for item in top3 if item["distance_cm"] <= 5.0],
                               top3_distance_cm_min=min(item["distance_cm"] for item in top3),
                               max_importance=float(importance.max()), median_importance=float(np.median(importance)))
            penalty_table = {}
            for weight in PENALTY_WEIGHTS:
                weighted, weighted_target, weighted_penalty = per_drive_point(energies, bare[0], tuning, weight)
                weighted_mean = weighted[:, sets["reward"]].mean(1)
                target_mean = weighted_target[:, sets["reward"]].mean(1)
                penalty_mean = weighted_penalty[:, sets["reward"]].mean(1)
                with_target, with_penalty = spearman(weighted_mean, target_mean), spearman(weighted_mean, -penalty_mean)
                penalty_table[str(weight)] = dict(active_share=float(np.mean(penalty_mean > 0)),
                                                  mean_penalty_db=float(penalty_mean.mean()),
                                                  spearman_with_IL_T=with_target, spearman_with_minus_penalty=with_penalty,
                                                  dominant=with_penalty > with_target)
            robust_file = np.load(RECTIFIED_DATA / f"robustness_n{occupancy}_fr{tuning:.0f}.npz")
            consistency = float(np.max(np.abs(robust_file["default"] - reward[robust_file["sample"]])))
            robustness = {name: spearman(robust_file["default"], robust_file[name]) for name in ("edges_up", "edges_down", "halves")}
            order = np.argsort(reward)
            result["occupancies"][occupancy] = dict(
                reward_quantiles={q: float(np.quantile(reward, q)) for q in (0.0, 0.05, 0.5, 0.95, 0.99, 1.0)},
                share_positive_reward=float(np.mean(reward > 0)),
                il_T_median=float(np.median(target[:, sets["reward"]].mean(1))),
                checks=checks, check_variants=variants, noise=noise, agreement_curve=curve, overfitting=overfitting,
                drive_point=drive_point, top3_leave_one_out=top3, penalty=penalty_table,
                robustness=robustness, robustness_pass=bool(min(robustness.values()) >= 0.95),
                robustness_consistency_db=consistency,
                best=dict(reward=float(reward[order[-1]]), sites=np.flatnonzero(states[order[-1]]).tolist(),
                          decomposition=decomposition(energies[order[-1]], bare, rows, sets["reward"])),
                greedy=dict(sites=np.flatnonzero(greedy["states"][occupancy_index]).tolist(),
                            decomposition=decomposition(greedy_energies, bare, rows, sets["reward"])))
            plots[tuning]["random"][occupancy] = dict(reward=reward, reward_second=reward_second, curve=curve,
                                                      importance=importance, distance=distance,
                                                      greedy_reward=greedy_reward, greedy_held=greedy_held,
                                                      penalty=penalty_table)
            log(f"analysis f_r {tuning:.0f} Hz, N_A {occupancy}: C2 {checks['C2']:.3f}, C3 {checks['C3']:.2f}, "
                f"resolved pairs {noise['pairwise_resolved_share']:.2f}, agreement {noise['pairwise_held_out_agreement_resolved']:.2f}")
        summary["tunings"][f"{tuning:.0f}"] = result
    with open(RECTIFIED_DIR / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    return summary, plots


def make_figures(summary, plots, sets, bare_file, radius):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    RECTIFIED_FIGURES.mkdir(parents=True, exist_ok=True)
    sites, drive_points = bare_file["site_positions"], bare_file["drive_points"]

    # 1. drive points with the exclusion circles
    figure, axis = plt.subplots(figsize=(5.5, 5.2), layout="constrained")
    for site in sites:
        axis.add_patch(plt.Circle(site, radius, color="#b0b0b0", alpha=0.35, lw=0))
    axis.scatter(sites[:, 0], sites[:, 1], s=8, color="#6b6b6b", label=f"sites (circles: {100 * radius:.1f} cm)")
    dropped = np.setdiff1d(np.arange(64), sets["valid"])
    axis.scatter(drive_points[dropped, 0], drive_points[dropped, 1], marker="x", color=COLORS["worst"], label="dropped")
    for name, color in (("reward", COLORS["full"]), ("second", COLORS["greedy"]), ("held_out", COLORS["best"])):
        axis.scatter(drive_points[sets[name], 0], drive_points[sets[name], 1], s=22, color=color,
                     label=f"{name.replace('_', '-')} ({len(sets[name])})")
    axis.set_xlim(0, 1); axis.set_ylim(0, 1); axis.set_aspect("equal"); axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, loc="upper right"); axis.set_title("Drive points after the r_nf exclusion", fontsize=9)
    figure.savefig(RECTIFIED_FIGURES / "drive_points.pdf"); plt.close(figure)

    # 2. reward distributions (rectified reward)
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.8), layout="constrained")
    for axis, tuning in zip(axes, TUNINGS_HZ):
        data = [plots[tuning]["random"][occupancy]["reward"] for occupancy in OCCUPANCIES]
        axis.boxplot(data, positions=range(len(OCCUPANCIES)), widths=0.5, showfliers=False)
        for position, occupancy in enumerate(OCCUPANCIES):
            entry = plots[tuning]["random"][occupancy]
            axis.plot(position, entry["greedy_reward"], marker="D", color=COLORS["greedy"], ls="none",
                      label="greedy (reward set)" if position == 0 else None)
            axis.plot(position, entry["greedy_held"], marker="o", mfc="none", color=COLORS["greedy"], ls="none",
                      label="greedy (held out)" if position == 0 else None)
            axis.plot(position, data[position].max(), marker="^", color=COLORS["best"], ls="none",
                      label="best random" if position == 0 else None)
        axis.axhline(summary["tunings"][f"{tuning:.0f}"]["full_lattice"]["reward"], color=COLORS["full"], lw=1.2,
                     label="full lattice")
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.set_xticks(range(len(OCCUPANCIES)), [f"{occupancy} %" for occupancy in OCCUPANCIES])
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9); axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Jbar rectified, reward set (dB)"); axes[0].legend(fontsize=6)
    figure.savefig(RECTIFIED_FIGURES / "reward_distributions.pdf"); plt.close(figure)

    # 3. convergence scatter (reward set vs second set)
    figure, axes = plt.subplots(len(TUNINGS_HZ), len(OCCUPANCIES), figsize=(9.5, 9), layout="constrained")
    for row, tuning in enumerate(TUNINGS_HZ):
        for column, occupancy in enumerate(OCCUPANCIES):
            entry = plots[tuning]["random"][occupancy]
            checks = summary["tunings"][f"{tuning:.0f}"]["occupancies"][occupancy]["checks"]
            axis = axes[row, column]
            axis.scatter(entry["reward"], entry["reward_second"], s=1, alpha=0.3, color=COLORS["full"])
            axis.set_title(f"{tuning / 1000:.1f} kHz, {occupancy} %: C2 {checks['C2']:.3f}, C3 {checks['C3']:.2f}", fontsize=7)
            axis.grid(True, alpha=0.3)
            if row == len(TUNINGS_HZ) - 1:
                axis.set_xlabel(f"Jbar reward set ({len(sets['reward'])}) (dB)")
            if column == 0:
                axis.set_ylabel(f"Jbar second set ({len(sets['second'])}) (dB)")
    figure.savefig(RECTIFIED_FIGURES / "convergence_disjoint_sets.pdf"); plt.close(figure)

    # 4. ranking agreement vs number of drive points
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        for occupancy, color in zip(OCCUPANCIES, (COLORS["best"], COLORS["greedy"], COLORS["full"])):
            curve = plots[tuning]["random"][occupancy]["curve"]
            sizes = sorted(curve)
            axis.errorbar(sizes, [curve[size]["mean"] for size in sizes], yerr=[curve[size]["std"] for size in sizes],
                          marker="o", ms=3, capsize=2, color=color, label=f"{occupancy} %")
        axis.axhline(0.9, color=COLORS["worst"], lw=0.8, ls="--", label="C2 threshold")
        axis.set_xlabel("drive points per set N_e"); axis.grid(True, alpha=0.3)
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9)
    axes[0].set_ylabel("Spearman between two disjoint sets"); axes[0].legend(fontsize=7)
    figure.savefig(RECTIFIED_FIGURES / "agreement_vs_drive_points.pdf"); plt.close(figure)

    # 5. leave-one-out importance vs distance
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        for occupancy, color in zip(OCCUPANCIES, (COLORS["best"], COLORS["greedy"], COLORS["full"])):
            entry = plots[tuning]["random"][occupancy]
            axis.scatter(100 * entry["distance"], entry["importance"], s=6, alpha=0.5, color=color, label=f"{occupancy} %")
        axis.axvline(100 * radius, color="#0b0b0b", lw=0.8, ls="--", label="exclusion radius")
        axis.axhline(0, color="#6b6b6b", lw=0.8); axis.grid(True, alpha=0.3)
        axis.set_xlabel("distance to nearest reward drive point (cm)")
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9)
    axes[0].set_ylabel("leave-one-out importance (dB)"); axes[0].legend(fontsize=7)
    figure.savefig(RECTIFIED_FIGURES / "leave_one_out_importance.pdf"); plt.close(figure)

    # 6. single-site maps
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained")
    limit = max(np.abs(plots[tuning]["single"]).max() for tuning in TUNINGS_HZ)
    edges = np.linspace(0, 1, 11)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        image = axis.pcolormesh(edges, edges, plots[tuning]["single"].reshape(10, 10).T, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.scatter(drive_points[sets["reward"], 0], drive_points[sets["reward"], 1], s=10, color="#0b0b0b")
        axis.set_aspect("equal"); axis.set_title(f"f_r = {tuning / 1000:.1f} kHz: single-site Jbar", fontsize=9)
    figure.colorbar(image, ax=list(axes), shrink=0.8, label="Jbar rectified (dB)")
    figure.savefig(RECTIFIED_FIGURES / "single_site_maps.pdf"); plt.close(figure)

    # 7. penalty weight
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    for tuning, marker in zip(TUNINGS_HZ, ("o", "s", "^")):
        for occupancy, color in zip(OCCUPANCIES, (COLORS["best"], COLORS["greedy"], COLORS["full"])):
            table = plots[tuning]["random"][occupancy]["penalty"]
            weights = [float(weight) for weight in table]
            axes[0].plot(weights, [table[key]["mean_penalty_db"] for key in table], marker=marker, color=color, lw=0.8)
            axes[1].plot(weights, [table[key]["spearman_with_IL_T"] for key in table], marker=marker, color=color, lw=0.8,
                         label=f"{tuning / 1000:.1f} kHz, {occupancy} %")
    axes[0].set_xlabel("lambda_h"); axes[0].set_ylabel("mean weighted penalty (dB)"); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("lambda_h"); axes[1].set_ylabel("Spearman(Jbar, IL_T)"); axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=6, ncol=3)
    figure.savefig(RECTIFIED_FIGURES / "penalty_weight.pdf"); plt.close(figure)


def main():
    RECTIFIED_DATA.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def log(message):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] (+{(time.perf_counter() - start) / 60:.1f} min) {message}"
        print(line, flush=True)
        with open(RECTIFIED_DIR / "progress.log", "a") as handle:
            handle.write(line + "\n")

    bare_file = np.load(DATA_DIR / "bare.npz")
    radius = near_field_radius(1200.0)
    sets = drive_point_filter(bare_file["drive_points"][:64], bare_file["site_positions"], radius)
    log(f"exclusion radius {100 * radius:.2f} cm: reward {len(sets['reward'])}, second {len(sets['second'])}, "
        f"held out {len(sets['held_out'])}, valid {len(sets['valid'])}")
    run_fast_path_parts(sets, log)
    summary, plots = analyze(sets, bare_file, radius, log)
    make_figures(summary, plots, sets, bare_file, radius)
    log("done")


if __name__ == "__main__":
    main()
