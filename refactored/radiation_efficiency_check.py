"""Check of the interpretation of line_load_layout_study.py: does the full resonator lattice reduce the VIBRATION of
the line-driven plate in the Bloch gap, while the radiation efficiency rises (so the radiated power hardly drops)?

Decomposition (radiation points = mesh cell centers, equal areas dS, plate area S):
    P = rho c S sigma <|v|^2> / 2,   <|v|^2> = mean over the points of |v|^2   (sigma = radiation efficiency)
    IL_P = 10 log10(P_bare / P) = IL_v + 10 log10(sigma_bare / sigma),   IL_v = 10 log10(<|v|^2>_bare / <|v|^2>)
Band values use the band integrals of P and <|v|^2> (same trapezoid rule as the band IL of the reward).
Also: the share of <|v|^2> in the strip between the loaded edge and the first resonator column (x < 0.05 m for x = 0)
and in the first lattice column (x < 0.1 m).

Inputs are the FE sweeps that already exist in the cache (no new solves; the script refuses to run a sweep):
  line force x = 0: validate_line_load.py, 17 points 1000-1300 Hz, bare and all 100
  point shaker:     validate_compliance_reward.py, reward grid 1000-1300 Hz (69 points), bare and all 100
Outputs: results/line_load_excitation/radiation_efficiency_check.{pdf,txt}

Run in fenicsx-env-complex:  MPLBACKEND=Agg python -u radiation_efficiency_check.py   (~2 min, Rayleigh sums)"""
import numpy as np

from insertion_loss import band_integral
from line_load import LineLoadParameters
from parameter_study import sweep_cache_settings
from probe import mobility_at_probes
from radiation import build_radiation_points, radiated_power, rho_air, c_air
from sweep_cache import CACHE_DIR, make_cache_key, get_or_compute_sweep
from validate_compliance_reward import (build_setup, build_fine_grid, resonator_parameters, vamm_list_from_parameters,
                                        BAND_HZ, RESONATOR_GAMMA, FINE_POINTS_PER_WIDTH, STRIDES, REWARD_STRIDE)
from validate_line_load import OUTPUT_DIR, VALIDATION_BAND_HZ
from vamm_grid import cell_center_positions

GAP_HZ = (1031.4, 1195.3)
SITES_PER_SIDE = 10
CELL_LENGTH = 0.1


def refuse_to_compute():
    raise RuntimeError("expected a cached sweep; this check must not start new FE sweeps")


def cached_point_sweep(setup, frequency_grid, vamm_list):
    """Sweep of validate_compliance_reward.fe_radiated_power (main.py's key scheme), cache only."""
    key, _ = make_cache_key(vamm_list=vamm_list, **sweep_cache_settings(setup, frequency_grid))
    kind = "bare" if vamm_list is None else "vamm"
    return get_or_compute_sweep(CACHE_DIR / f"sweep_{kind}_{key}.npz", compute=refuse_to_compute)


def cached_line_sweep(setup, frequency_grid, vamm_list, line_load):
    """Sweep of validate_line_load.fe_radiated_power_line_load, cache only (same key)."""
    settings = dict(plate_config=setup.plate_config, excitation="line_force", line_load=line_load,
                    grid=np.asarray(frequency_grid), gamma_plate=setup.gamma_plate, free_plate=True, deg=2,
                    el_type="Lagrange", shear_quadrature_degree=setup.shear_quadrature_degree, code_version="v2")
    key, _ = make_cache_key(vamm_list=vamm_list, **settings)
    kind = "bare" if vamm_list is None else "vamm"
    return get_or_compute_sweep(CACHE_DIR / f"sweep_lineload_{kind}_{key}.npz", compute=refuse_to_compute)


def power_and_mean_square_velocity(sweep, radiation_points):
    """P (W) and <|v|^2> (m^2/s^2) over the radiation points, for a total force of 1 N, plus |v|^2 per point."""
    probes, piston_area, distances = radiation_points
    velocity = mobility_at_probes(sweep, probes, 1.0)                       # (n_points, n_freq), v for F = 1 N
    power = radiated_power(velocity, distances, piston_area, sweep.f_values, force_amplitude=1.0)
    squared = np.abs(velocity) ** 2
    return power, squared.mean(axis=0), squared


def decompose(f_values, power_bare, power, mean_square_bare, mean_square, band):
    il_power = 10 * np.log10(band_integral(f_values, power_bare, *band) / band_integral(f_values, power, *band))
    il_velocity = 10 * np.log10(band_integral(f_values, mean_square_bare, *band)
                                / band_integral(f_values, mean_square, *band))
    return il_power, il_velocity, il_power - il_velocity


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reward_grid = build_fine_grid(BAND_HZ, RESONATOR_GAMMA, FINE_POINTS_PER_WIDTH, max(STRIDES))[::REWARD_STRIDE]
    line_grid = np.linspace(*VALIDATION_BAND_HZ, 17)
    setup = build_setup(100, reward_grid)
    plate_config = setup.plate_config
    plate_area = plate_config.length * plate_config.width
    site_positions = np.array(cell_center_positions(plate_config.length, plate_config.width,
                                                    SITES_PER_SIDE, SITES_PER_SIDE))
    stiffness, mass = resonator_parameters(plate_config, CELL_LENGTH, 1200.0, 0.25)
    full_lattice = vamm_list_from_parameters(np.ones(len(site_positions), dtype=int), site_positions, stiffness,
                                             mass, RESONATOR_GAMMA)
    radiation_points = build_radiation_points(setup.domain, setup.function_space, plate_config)
    point_x = np.array([probe.x for probe in radiation_points[0]])
    line_load = LineLoadParameters(edge="x=0", total_force=1.0)

    cases = {}
    for name, grid, get_sweep in (
            ("point shaker", reward_grid, lambda vamms: cached_point_sweep(setup, reward_grid, vamms)),
            ("line force x=0", line_grid, lambda vamms: cached_line_sweep(setup, line_grid, vamms, line_load))):
        print(f"--- {name} ---", flush=True)
        bare = power_and_mean_square_velocity(get_sweep(None), radiation_points)
        lattice = power_and_mean_square_velocity(get_sweep(full_lattice), radiation_points)
        cases[name] = dict(f_values=np.asarray(grid), bare=bare, lattice=lattice)

    # cross-check: the powers equal the ones of the validations (same sweeps, same Rayleigh sum)
    lines = ["Decomposition IL_P = IL_v + 10 log10(sigma_bare / sigma), full lattice (f_r 1.2 kHz, mu 0.25)", ""]
    for name, case in cases.items():
        f_values = case["f_values"]
        power_bare, mean_square_bare, squared_bare = case["bare"]
        power, mean_square, squared = case["lattice"]
        sigma_bare = power_bare / (rho_air * c_air * plate_area * mean_square_bare / 2)
        sigma = power / (rho_air * c_air * plate_area * mean_square / 2)
        case.update(sigma_bare=sigma_bare, sigma=sigma)
        lines.append(f"{name} ({len(f_values)} frequencies)")
        for band_name, band in (("band 1000-1300 Hz", VALIDATION_BAND_HZ), ("Bloch gap", GAP_HZ)):
            il_power, il_velocity, efficiency_term = decompose(f_values, power_bare, power, mean_square_bare,
                                                               mean_square, band)
            lines.append(f"  {band_name:18s}: IL_P {il_power:+6.2f} dB = IL_v {il_velocity:+6.2f} dB "
                         f"+ efficiency term {efficiency_term:+6.2f} dB")
        in_gap = (f_values >= GAP_HZ[0]) & (f_values <= GAP_HZ[1])
        lines.append(f"  sigma in the gap: bare {sigma_bare[in_gap].min():.3f}-{sigma_bare[in_gap].max():.3f}, "
                     f"lattice {sigma[in_gap].min():.3f}-{sigma[in_gap].max():.3f}")
        for strip in (0.05, 0.10):
            in_strip = point_x < strip
            share_bare = band_integral(f_values, squared_bare[in_strip].sum(axis=0), *GAP_HZ) / band_integral(
                f_values, squared_bare.sum(axis=0), *GAP_HZ)
            share = band_integral(f_values, squared[in_strip].sum(axis=0), *GAP_HZ) / band_integral(
                f_values, squared.sum(axis=0), *GAP_HZ)
            lines.append(f"  share of sum |v|^2 in x < {strip:.2f} m ({in_strip.mean():.0%} of the area), gap-band "
                         f"integral: bare {share_bare:.1%}, lattice {share:.1%}")
        lines.append("")
    text = "\n".join(lines)
    print(text, flush=True)
    (OUTPUT_DIR / "radiation_efficiency_check.txt").write_text(text + "\n")

    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.5), layout="constrained", sharex=True)
    for column, (name, case) in enumerate(cases.items()):
        f_values = case["f_values"]
        power_bare, mean_square_bare, _ = case["bare"]
        power, mean_square, _ = case["lattice"]
        axis = axes[0, column]
        il_power = 10 * np.log10(power_bare / power)
        il_velocity = 10 * np.log10(mean_square_bare / mean_square)
        axis.plot(f_values, il_power, color="#2a78d6", lw=1.5, label="IL of radiated power")
        axis.plot(f_values, il_velocity, color="#1baf7a", lw=1.5, label="IL of mean-square velocity")
        axis.plot(f_values, il_power - il_velocity, color="#eb6834", lw=1.5, ls="--",
                  label="10 log10(sigma_bare / sigma)")
        axis.axhline(0, color="#6b6b6b", lw=0.8)
        axis.set_title(f"{name}, full lattice", fontsize=9)
        axis.set_ylabel("dB")
        axis = axes[1, column]
        axis.semilogy(f_values, case["sigma_bare"], color="#6b6b6b", lw=1.5, label="sigma, bare plate")
        axis.semilogy(f_values, case["sigma"], color="#2a78d6", lw=1.5, label="sigma, full lattice")
        axis.set_xlabel("frequency (Hz)")
        axis.set_ylabel("radiation efficiency")
        for axis in axes[:, column]:
            axis.axvspan(*GAP_HZ, color="#2a78d6", alpha=0.10, lw=0, label="Bloch gap")
            axis.grid(True, alpha=0.3)
            axis.legend(fontsize=8)
    figure.suptitle("Radiated-power IL split into vibration (mean-square velocity) and radiation efficiency",
                    fontsize=10)
    figure.savefig(OUTPUT_DIR / "radiation_efficiency_check.pdf")
    plt.close(figure)
    print(f"Saved to {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
