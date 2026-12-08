"""Analysis of reward_landscape_study.py: the pre-registered checks, figures and summary.json.

Checks per tuning and occupancy N_A in {10, 50, 90} (drive-point columns: 0-15 reward set, 16-31 second set,
32-63 held out):
  C1 Spearman(Jbar_1-16, Jbar_1-32) >= 0.95
  C2 Spearman(Jbar_1-16, Jbar_17-32) >= 0.90            (two disjoint draws)
  C3 of the top 1 % by Jbar_1-16, >= 75 % in the top 5 % by Jbar_33-64 (held out)
     if C1-C3 fail: the same with N_e = 32 (1-32 vs 1-64, 1-32 vs 33-64), reported
  O1 greedy layout: Jbar_33-64 >= Jbar_1-16 - 1 dB and >= 99th percentile of the random Jbar_33-64
  D1 leave-one-out importance dJbar_k vs distance d_k to the nearest reward drive point, pooled over the top-5 random
     and the greedy layout: Spearman(dJbar_k, -d_k) <= 0.3
  D2 no site within r_nf = 1/k_B(f_r) of a reward drive point among the 3 most important sites of any of those
     layouts (also reported for 5 cm)
  D3 (diagnostic) best single-site layout Jbar <= 1 dB
  P  per lambda_h in {0.5, 1, 2, 4}: share of layouts with a nonzero penalty, Spearman(Jbar, IL_T),
     Spearman(Jbar, -penalty), Kendall tau_b(Jbar, -penalty); flags 'irrelevant' (< 5 % active) and 'dominant'
     (Spearman(Jbar, -penalty) > Spearman(Jbar, IL_T))
  R  Spearman(Jbar default, Jbar with edges x1.05 / x0.95 / hinge on half bands) >= 0.95
  I  largest 2 x 2 identity residual <= 1e-10 dB"""
import json

import numpy as np
from scipy.optimize import brentq
from scipy.stats import spearmanr, kendalltau

from band_conventions import band_center_hz, band_edges_hz, target_band_indices
from band_reward import insertion_loss_decomposition, decibel_ratio
from reward_landscape_study import (OUTPUT_DIR, DATA_DIR, FIGURE_DIR, TUNINGS_HZ, OCCUPANCIES, REWARD_SET, SECOND_SET,
                                    HELD_OUT_SET, SHAKER_COLUMN, PENALTY_WEIGHTS, TOLERANCE_DB, BAND_RANGE,
                                    CANDIDATE_COUNT, reward_from_energies, target_rows, candidate_drive_points)

FIRST_32 = np.arange(0, 32)
ALL_64 = np.arange(0, 64)
COLORS = dict(full="#2a78d6", greedy="#1baf7a", best="#eb6834", median="#6b6b6b", worst="#e34948")
BAND_CENTERS = [float(band_center_hz(n)) for n in range(BAND_RANGE[0], BAND_RANGE[1] + 1)]


def near_field_radius(tuning_hz):
    """1 / k_B(f_r), k_B the Reissner-Mindlin bending wavenumber of the 5 mm steel plate."""
    from dispersion import plate_constants, plane_wave_bare_frequency_hz
    from validate_compliance_reward import build_setup
    from config import PlateConfig
    plate = PlateConfig(length=1.0, width=1.0, thickness=0.005, nx=10, ny=10, rho=7850, mu=77e9, lambda_=115e9)
    constants = plate_constants(plate)
    wavenumber = brentq(lambda k: plane_wave_bare_frequency_hz(k, constants, "reissner_mindlin") - tuning_hz, 1.0, 500.0)
    return 1.0 / wavenumber


def rewards(energies, bare_radiated, rows, subset, penalty_weight=1.0):
    """(Jbar, mean IL_T, mean penalty) per layout over the drive points of subset; energies (L, 4, n_b, n_e)."""
    reward, target, penalty = reward_from_energies(bare_radiated[None][:, :, subset],
                                                   energies[:, 0][:, :, subset].astype(float), rows, penalty_weight)
    return reward.mean(-1), target.mean(-1), penalty.mean(-1)


def decomposition(energies, bare, rows, subset):
    """Mean over the drive points of subset of the 2 x 2 table, for T and for T u G; energies (4, n_b, n_e)."""
    bare_radiated, bare_input = bare
    tables = {}
    for name, selector in (("T", rows), ("TuG", slice(None))):
        def pick(values):
            return values[selector][:, subset].sum(0)
        table = insertion_loss_decomposition(
            dict(radiated=pick(bare_radiated), input=pick(bare_input)),
            dict(radiated=pick(energies[0].astype(float)), input=pick(energies[1].astype(float))),
            dict(radiated=pick(energies[2].astype(float)), input=pick(energies[3].astype(float))))
        tables[name] = {key: float(np.mean(value)) for key, value in table.items() if key != "identity_residual_db"}
    per_band = insertion_loss_decomposition(
        dict(radiated=bare_radiated[:, subset], input=bare_input[:, subset]),
        dict(radiated=energies[0][:, subset].astype(float), input=energies[1][:, subset].astype(float)),
        dict(radiated=energies[2][:, subset].astype(float), input=energies[3][:, subset].astype(float)))
    target_per_drive_point = decibel_ratio(bare_radiated[rows][:, subset].sum(0),
                                           energies[0][rows][:, subset].astype(float).sum(0))
    tables["per_band_mean_il"] = per_band["il"].mean(1).tolist()
    tables["per_band_std_il"] = per_band["il"].std(1).tolist()
    tables["worst_drive_point_il_T"] = float(target_per_drive_point.min())
    tables["best_drive_point_il_T"] = float(target_per_drive_point.max())
    return tables


def spearman(a, b):
    return float(spearmanr(a, b).statistic)


def top_overlap(score_selection, score_held_out, top_fraction=0.01, held_fraction=0.05):
    count = max(1, int(round(top_fraction * len(score_selection))))
    top = np.argsort(score_selection)[::-1][:count]
    threshold = np.quantile(score_held_out, 1 - held_fraction)
    return float(np.mean(score_held_out[top] >= threshold))


def smoothed(frequencies, values, fraction_octave=12):
    """Average over a sliding 1/fraction_octave window (geometric), on the raw grid."""
    half_width = 2 ** (1 / (2 * fraction_octave))
    output = np.empty_like(values)
    for index, frequency in enumerate(frequencies):
        window = (frequencies >= frequency / half_width) & (frequencies <= frequency * half_width)
        output[index] = values[window].mean(0)
    return output


def run_analysis():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "preflight.json") as handle:
        preflight = json.load(handle)
    bare_file = np.load(DATA_DIR / "bare.npz")
    bare = (bare_file["energies_default"][0], bare_file["energies_default"][1])
    drive_points = bare_file["drive_points"]
    sites = bare_file["site_positions"]
    grid = bare_file["f_values"]
    summary = dict(preflight=preflight, tunings={})
    distances_to_reward_set = np.linalg.norm(sites[:, None, :] - drive_points[None, REWARD_SET, :], axis=2).min(1)

    loaded = {}
    for tuning in TUNINGS_HZ:
        rows = target_rows(tuning)
        radius = near_field_radius(tuning)
        result = dict(target_bands_hz=[float(band_center_hz(n)) for n in target_band_indices(tuning)],
                      near_field_radius_m=radius, occupancies={})
        special = np.load(DATA_DIR / f"special_fr{tuning:.0f}.npz")
        greedy = np.load(DATA_DIR / f"greedy_fr{tuning:.0f}.npz")
        loo = np.load(DATA_DIR / f"leave_one_out_fr{tuning:.0f}.npz")
        single_rewards = rewards(special["energies"][:100], bare[0], rows, REWARD_SET)[0]
        single_rewards_shaker = rewards(special["energies"][:100], bare[0], rows, np.array([SHAKER_COLUMN]))[0]
        full_energies = special["energies"][100]
        result["full_lattice"] = dict(
            reward=float(rewards(full_energies[None], bare[0], rows, REWARD_SET)[0][0]),
            reward_held_out=float(rewards(full_energies[None], bare[0], rows, HELD_OUT_SET)[0][0]),
            reward_old_shaker=float(rewards(full_energies[None], bare[0], rows, np.array([SHAKER_COLUMN]))[0][0]),
            decomposition=decomposition(full_energies, bare, rows, REWARD_SET),
            decomposition_old_shaker=decomposition(full_energies, bare, rows, np.array([SHAKER_COLUMN])))
        best_single = int(np.argmax(single_rewards))
        result["single_site"] = dict(best_site=best_single, best_reward=float(single_rewards[best_single]),
                                     D3_best_single_le_1dB=bool(single_rewards[best_single] <= 1.0),
                                     median_reward=float(np.median(single_rewards)),
                                     best_site_old_shaker=int(np.argmax(single_rewards_shaker)),
                                     best_reward_old_shaker=float(single_rewards_shaker.max()),
                                     rewards=single_rewards.tolist())
        identity_worst = float(np.max(special["identity_residual"]))
        loaded[tuning] = dict(single=single_rewards, special=special, greedy=greedy, loo=loo, random={})

        for occupancy_index, occupancy in enumerate(OCCUPANCIES):
            with np.load(DATA_DIR / f"random_n{occupancy}_fr{tuning:.0f}.npz") as block:
                energies = block["energies"]
                states = block["states"]
                robustness = {name: block[f"robustness_{name}"] for name in ("edges_up", "edges_down", "halves")}
                identity_worst = max(identity_worst, float(np.max(block["identity_residual"])))
            reward_16, target_16, penalty_16 = rewards(energies, bare[0], rows, REWARD_SET)
            reward_32 = rewards(energies, bare[0], rows, FIRST_32)[0]
            reward_second = rewards(energies, bare[0], rows, SECOND_SET)[0]
            reward_held = rewards(energies, bare[0], rows, HELD_OUT_SET)[0]
            checks = dict(C1=spearman(reward_16, reward_32), C2=spearman(reward_16, reward_second),
                          C3=top_overlap(reward_16, reward_held))
            checks.update(C1_pass=checks["C1"] >= 0.95, C2_pass=checks["C2"] >= 0.90, C3_pass=checks["C3"] >= 0.75)
            checks["N_e_16_stable"] = bool(checks["C1_pass"] and checks["C2_pass"] and checks["C3_pass"])
            if not checks["N_e_16_stable"]:
                reward_64 = rewards(energies, bare[0], rows, ALL_64)[0]
                checks["N_e_32"] = dict(C1=spearman(reward_32, reward_64), C2=spearman(reward_32, reward_held),
                                        C3_not_held_out=top_overlap(reward_32, reward_held))
            # greedy / overfitting
            greedy_energies = greedy["energies"][occupancy_index]
            greedy_reward = float(rewards(greedy_energies[None], bare[0], rows, REWARD_SET)[0][0])
            greedy_held = float(rewards(greedy_energies[None], bare[0], rows, HELD_OUT_SET)[0][0])
            percentile_99 = float(np.quantile(reward_held, 0.99))
            overfitting = dict(greedy_reward=greedy_reward, greedy_held_out=greedy_held, random_held_out_p99=percentile_99,
                               O1_pass=bool(greedy_held >= greedy_reward - 1.0 and greedy_held >= percentile_99))
            # drive-point effect
            mask = loo["occupancy"] == occupancy
            importance, loo_sites, loo_layouts = loo["importance"][mask], loo["site"][mask], loo["layout"][mask]
            distance = distances_to_reward_set[loo_sites]
            top3_near = {"r_nf": [], "5cm": []}
            for layout_name in np.unique(loo_layouts):
                chosen = loo_layouts == layout_name
                order = np.argsort(importance[chosen])[::-1][:3]
                for limit_name, limit in (("r_nf", radius), ("5cm", 0.05)):
                    top3_near[limit_name].extend(
                        [int(loo_sites[chosen][index]) for index in order if distance[chosen][index] <= limit])
            correlation = spearman(importance, -distance)
            drive_point = dict(D1=correlation, D1_pass=correlation <= 0.3,
                               D2_sites_within_r_nf_in_top3=top3_near["r_nf"], D2_pass=len(top3_near["r_nf"]) == 0,
                               sites_within_5cm_in_top3=top3_near["5cm"],
                               max_importance=float(importance.max()), median_importance=float(np.median(importance)))
            # penalty
            penalty = {}
            for weight in PENALTY_WEIGHTS:
                reward_weighted, target_weighted, penalty_weighted = rewards(energies, bare[0], rows, REWARD_SET, weight)
                active = float(np.mean(penalty_weighted > 0))
                with_target = spearman(reward_weighted, target_weighted)
                with_penalty = spearman(reward_weighted, -penalty_weighted)
                penalty[str(weight)] = dict(active_share=active, spearman_with_IL_T=with_target,
                                            spearman_with_minus_penalty=with_penalty,
                                            kendall_with_minus_penalty=float(kendalltau(reward_weighted, -penalty_weighted).statistic),
                                            irrelevant=active < 0.05, dominant=with_penalty > with_target)
            per_band_il = decibel_ratio(bare[0][None][:, :, REWARD_SET], energies[:, 0][:, :, REWARD_SET].astype(float))
            hinge_share = np.mean(-per_band_il - TOLERANCE_DB > 0, axis=(0, 2))   # share of (layout, e) per band
            robust = {name: spearman(reward_16, values) for name, values in robustness.items()}
            order = np.argsort(reward_16)
            best_index, median_index, worst_index = order[-1], order[len(order) // 2], order[0]
            result["occupancies"][occupancy] = dict(
                reward_quantiles={q: float(np.quantile(reward_16, q)) for q in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)},
                share_positive_reward=float(np.mean(reward_16 > 0)),
                il_T_quantiles={q: float(np.quantile(target_16, q)) for q in (0.05, 0.5, 0.95)},
                penalty_mean=float(penalty_16.mean()),
                checks=checks, overfitting=overfitting, drive_point=drive_point, penalty=penalty,
                hinge_activation_share_per_band=dict(zip([f"{c:.0f}" for c in BAND_CENTERS], hinge_share.tolist())),
                robustness=robust, robustness_pass=bool(min(robust.values()) >= 0.95),
                best=dict(reward=float(reward_16[best_index]), sites=np.flatnonzero(states[best_index]).tolist(),
                          decomposition=decomposition(energies[best_index], bare, rows, REWARD_SET)),
                median=dict(reward=float(reward_16[median_index]),
                            decomposition=decomposition(energies[median_index], bare, rows, REWARD_SET)),
                worst=dict(reward=float(reward_16[worst_index]),
                           decomposition=decomposition(energies[worst_index], bare, rows, REWARD_SET)),
                greedy=dict(sites=np.flatnonzero(greedy["states"][occupancy_index]).tolist(),
                            decomposition=decomposition(greedy_energies, bare, rows, REWARD_SET)))
            loaded[tuning]["random"][occupancy] = dict(reward_16=reward_16, reward_second=reward_second,
                                                       reward_held=reward_held, importance=importance,
                                                       distance=distance, greedy_reward=greedy_reward,
                                                       greedy_held=greedy_held)
        result["identity_residual_worst_db"] = identity_worst
        result["I_pass"] = identity_worst <= 1e-10
        summary["tunings"][f"{tuning:.0f}"] = result

    with open(OUTPUT_DIR / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, default=lambda value: value.item() if hasattr(value, "item") else str(value))
    make_figures(plt, summary, loaded, bare, bare_file, grid, drive_points, sites, preflight)
    print("analysis done", flush=True)


def make_figures(plt, summary, loaded, bare, bare_file, grid, drive_points, sites, preflight):
    # 1. drive points
    figure, axis = plt.subplots(figsize=(5.5, 5.2), layout="constrained")
    axis.scatter(sites[:, 0], sites[:, 1], s=12, color="#b0b0b0", label="resonator sites")
    candidates = candidate_drive_points(type("P", (), dict(length=1.0, width=1.0))())
    rejected = [int(index) for index in preflight["selection"]["rejected_bands"]]
    if rejected:
        axis.scatter(candidates[rejected, 0], candidates[rejected, 1], marker="x", color=COLORS["worst"],
                     label="rejected (nodal guard)")
    for subset, color, name in ((REWARD_SET, COLORS["full"], "reward set 1-16"),
                                (SECOND_SET, COLORS["greedy"], "second set 17-32"),
                                (HELD_OUT_SET, COLORS["best"], "held out 33-64")):
        axis.scatter(drive_points[subset, 0], drive_points[subset, 1], s=22, color=color, label=name)
    axis.plot(*drive_points[SHAKER_COLUMN], marker="*", ms=12, color="#0b0b0b", ls="none", label="old shaker")
    axis.set_xlim(0, 1); axis.set_ylim(0, 1); axis.set_aspect("equal"); axis.grid(True, alpha=0.3)
    axis.legend(fontsize=7, loc="upper right")
    axis.set_title("Drive points (fixed seed)", fontsize=9)
    figure.savefig(FIGURE_DIR / "drive_points.pdf"); plt.close(figure)

    # 2. reward distributions
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.8), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        data = [loaded[tuning]["random"][occupancy]["reward_16"] for occupancy in OCCUPANCIES]
        axis.boxplot(data, positions=range(len(OCCUPANCIES)), widths=0.5, showfliers=False)
        for position, occupancy in enumerate(OCCUPANCIES):
            axis.plot(position, loaded[tuning]["random"][occupancy]["greedy_reward"], marker="D", color=COLORS["greedy"],
                      ls="none", label="greedy" if position == 0 else None)
            axis.plot(position, data[position].max(), marker="^", color=COLORS["best"], ls="none",
                      label="best random" if position == 0 else None)
        axis.axhline(summary["tunings"][f"{tuning:.0f}"]["full_lattice"]["reward"], color=COLORS["full"], lw=1.2,
                     label="full lattice")
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.set_xticks(range(len(OCCUPANCIES)), [f"{occupancy} %" for occupancy in OCCUPANCIES])
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9)
        axis.grid(True, alpha=0.3)
    axes[0].set_ylabel("Jbar, drive points 1-16 (dB)")
    axes[0].legend(fontsize=7)
    figure.savefig(FIGURE_DIR / "reward_distributions.pdf"); plt.close(figure)

    # 3. convergence scatter
    figure, axes = plt.subplots(len(TUNINGS_HZ), len(OCCUPANCIES), figsize=(9.5, 9), layout="constrained")
    for row, tuning in enumerate(TUNINGS_HZ):
        for column, occupancy in enumerate(OCCUPANCIES):
            data = loaded[tuning]["random"][occupancy]
            axis = axes[row, column]
            axis.scatter(data["reward_16"], data["reward_second"], s=1, alpha=0.3, color=COLORS["full"])
            checks = summary["tunings"][f"{tuning:.0f}"]["occupancies"][occupancy]["checks"]
            axis.set_title(f"{tuning / 1000:.1f} kHz, {occupancy} %: C1 {checks['C1']:.3f}, C2 {checks['C2']:.3f}, "
                           f"C3 {checks['C3']:.2f}", fontsize=7)
            axis.grid(True, alpha=0.3)
            if row == len(TUNINGS_HZ) - 1:
                axis.set_xlabel("Jbar 1-16 (dB)")
            if column == 0:
                axis.set_ylabel("Jbar 17-32 (dB)")
    figure.savefig(FIGURE_DIR / "convergence_disjoint_sets.pdf"); plt.close(figure)

    # 4. decomposition bars (T band)
    keys = ("il_mass_in", "il_mass_rad", "dil_res_in", "dil_res_rad")
    labels = ("mass, input", "mass, radiated", "resonance, input", "resonance, radiated")
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 4.2), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        result = summary["tunings"][f"{tuning:.0f}"]
        entries = [("full", result["full_lattice"]["decomposition"]["T"])]
        for occupancy in OCCUPANCIES:
            entries.append((f"greedy {occupancy}", result["occupancies"][occupancy]["greedy"]["decomposition"]["T"]))
            entries.append((f"median {occupancy}", result["occupancies"][occupancy]["median"]["decomposition"]["T"]))
        positions = np.arange(len(entries))
        for offset, (key, label, color) in enumerate(zip(keys, labels, ("#9ab8de", "#2a78d6", "#f2b27e", "#eb6834"))):
            axis.bar(positions + (offset - 1.5) * 0.2, [entry[1][key] for entry in entries], width=0.2, color=color,
                     label=label)
        axis.plot(positions, [entry[1]["il"] for entry in entries], "k_", ms=12, mew=2, label="IL_T")
        axis.set_xticks(positions, [entry[0] for entry in entries], rotation=60, fontsize=7)
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.grid(True, alpha=0.3)
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz, band T", fontsize=9)
    axes[0].set_ylabel("dB (mean over drive points 1-16)")
    axes[0].legend(fontsize=7)
    figure.savefig(FIGURE_DIR / "decomposition_target_band.pdf"); plt.close(figure)

    # 5. per-band IL spectra
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.8), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        result = summary["tunings"][f"{tuning:.0f}"]
        rows = target_rows(tuning)
        axis.axvspan(rows[0] - 0.5, rows[-1] + 0.5, color=COLORS["full"], alpha=0.08)
        axis.errorbar(range(len(BAND_CENTERS)), result["full_lattice"]["decomposition"]["per_band_mean_il"],
                      yerr=result["full_lattice"]["decomposition"]["per_band_std_il"], color=COLORS["full"],
                      marker="o", ms=3, capsize=2, label="full lattice")
        for occupancy, style in zip(OCCUPANCIES, (":", "--", "-")):
            axis.plot(range(len(BAND_CENTERS)), result["occupancies"][occupancy]["greedy"]["decomposition"]["per_band_mean_il"],
                      color=COLORS["greedy"], ls=style, marker=".", label=f"greedy {occupancy}")
        axis.axhline(0, color="#6b6b6b", lw=0.8); axis.axhline(-TOLERANCE_DB, color=COLORS["worst"], lw=0.8, ls="--")
        axis.set_xticks(range(len(BAND_CENTERS)), [f"{c:.0f}" for c in BAND_CENTERS], rotation=60, fontsize=7)
        axis.grid(True, alpha=0.3)
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz (T shaded)", fontsize=9)
    axes[0].set_ylabel("band IL, mean over e (+- std) (dB)")
    axes[0].legend(fontsize=7)
    figure.savefig(FIGURE_DIR / "per_band_il.pdf"); plt.close(figure)

    # 6. narrowband IL, IL_in, IL_rad (full lattice and greedy 90), mean over the reward set
    figure, axes = plt.subplots(len(TUNINGS_HZ), 1, figsize=(9.5, 9), layout="constrained")
    bare_radiated, bare_input = bare_file["radiated_power"], bare_file["input_power"]
    for axis, tuning in zip(axes, TUNINGS_HZ):
        for name, path, color in (("full lattice", DATA_DIR / f"narrowband_full_fr{tuning:.0f}.npz", COLORS["full"]),
                                  ("greedy 90", DATA_DIR / f"narrowband_greedy_n90_fr{tuning:.0f}.npz", COLORS["greedy"]),
                                  ("greedy 10", DATA_DIR / f"narrowband_greedy_n10_fr{tuning:.0f}.npz", COLORS["best"])):
            data = np.load(path)
            il = (10 * np.log10(bare_radiated / data["resonator_radiated_power"]))[:, REWARD_SET].mean(1)
            il_in = (10 * np.log10(bare_input / data["resonator_input_power"]))[:, REWARD_SET].mean(1)
            axis.semilogx(grid, il, color=color, lw=0.6, alpha=0.5)
            axis.semilogx(grid, smoothed(grid, il), color=color, lw=1.4, label=f"{name}: IL (1/12 oct.)")
            axis.semilogx(grid, smoothed(grid, il_in), color=color, lw=1.0, ls="--", label=f"{name}: IL_in")
        for n in target_band_indices(tuning):
            axis.axvspan(*band_edges_hz(n), color=COLORS["full"], alpha=0.06)
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.grid(True, which="both", alpha=0.3)
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz (thin: raw grid; T shaded)", fontsize=9)
        axis.set_ylabel("dB, mean over e 1-16")
        axis.legend(fontsize=6, ncol=3)
    axes[-1].set_xlabel("frequency (Hz)")
    figure.savefig(FIGURE_DIR / "narrowband_il.pdf"); plt.close(figure)

    # 7. leave-one-out importance vs distance
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained", sharey=True)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        for occupancy, color in zip(OCCUPANCIES, (COLORS["best"], COLORS["greedy"], COLORS["full"])):
            data = loaded[tuning]["random"][occupancy]
            axis.scatter(100 * data["distance"], data["importance"], s=6, alpha=0.5, color=color, label=f"{occupancy} %")
        axis.axvline(100 * summary["tunings"][f"{tuning:.0f}"]["near_field_radius_m"], color="#0b0b0b", lw=0.8,
                     ls="--", label="r_nf")
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.grid(True, alpha=0.3)
        axis.set_xlabel("distance to nearest reward drive point (cm)")
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz", fontsize=9)
    axes[0].set_ylabel("leave-one-out importance (dB)")
    axes[0].legend(fontsize=7)
    figure.savefig(FIGURE_DIR / "leave_one_out_importance.pdf"); plt.close(figure)

    # 8. single-site maps
    figure, axes = plt.subplots(1, len(TUNINGS_HZ), figsize=(9.5, 3.6), layout="constrained")
    limit = max(np.abs(loaded[tuning]["single"]).max() for tuning in TUNINGS_HZ)
    edges = np.linspace(0, 1, 11)
    for axis, tuning in zip(axes, TUNINGS_HZ):
        image = axis.pcolormesh(edges, edges, loaded[tuning]["single"].reshape(10, 10).T, cmap="RdBu_r",
                                vmin=-limit, vmax=limit)
        axis.scatter(drive_points[REWARD_SET, 0], drive_points[REWARD_SET, 1], s=10, color="#0b0b0b")
        axis.set_aspect("equal")
        axis.set_title(f"f_r = {tuning / 1000:.1f} kHz: single-site Jbar", fontsize=9)
    figure.colorbar(image, ax=list(axes), shrink=0.8, label="Jbar (dB)")
    figure.savefig(FIGURE_DIR / "single_site_maps.pdf"); plt.close(figure)

    # 9. penalty weight
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    for tuning, marker in zip(TUNINGS_HZ, ("o", "s", "^")):
        for occupancy, color in zip(OCCUPANCIES, (COLORS["best"], COLORS["greedy"], COLORS["full"])):
            penalty = summary["tunings"][f"{tuning:.0f}"]["occupancies"][occupancy]["penalty"]
            weights = [float(weight) for weight in penalty]
            axes[0].plot(weights, [penalty[key]["active_share"] for key in penalty], marker=marker, color=color, lw=0.8)
            axes[1].plot(weights, [penalty[key]["spearman_with_IL_T"] for key in penalty], marker=marker, color=color,
                         lw=0.8, label=f"{tuning / 1000:.1f} kHz, {occupancy} %")
    axes[0].set_xlabel("lambda_h"); axes[0].set_ylabel("share of layouts with penalty > 0"); axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("lambda_h"); axes[1].set_ylabel("Spearman(Jbar, IL_T)"); axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=6, ncol=3)
    figure.savefig(FIGURE_DIR / "penalty_weight.pdf"); plt.close(figure)


if __name__ == "__main__":
    run_analysis()
