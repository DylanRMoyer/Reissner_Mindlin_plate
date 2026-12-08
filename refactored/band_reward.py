"""Per-excitation band reward and its diagnostics (Gap_Mechanisms.pdf, Sections 5.3.1-5.3.3).

Inputs are band energies E (n_bands, n_e): band_conventions.band_weight_matrix W (n_bands, n_f) applied to the
radiated or input power (n_f, n_e) of multi_excitation_reward.evaluate_layout.

Reward per drive point e:  J^(e) = IL_T^(e) - lambda_h * sum_{b in T u G} max(0, -IL_b^(e) - tau),
Jbar = mean over e. Defaults tau = 1 dB, lambda_h = 1 (both can be passed).

Diagnostics: the 2 x 2 decomposition of IL into {mass loading, resonance} x {input power, radiated fraction}:
    IL^M     = IL^M_in + IL^M_rad           (rigid-mass twin (A, M) vs bare)
    dIL_res  = dIL_res_in + dIL_res_rad     (layout A vs its rigid-mass twin)
    IL_in = IL^M_in + dIL_res_in,  IL_rad = IL^M_rad + dIL_res_rad,  IL = IL^M + dIL_res = IL_in + IL_rad.
Every entry is computed from the energies on its own (not by subtraction), so the identities are a real check."""
import numpy as np

DEFAULT_TOLERANCE_DB = 1.0
DEFAULT_PENALTY_WEIGHT = 1.0


def band_energies(weight_matrix, power):
    """E (n_bands, n_e) = W (n_bands, n_f) @ P (n_f, n_e)."""
    return weight_matrix @ power


def decibel_ratio(numerator, denominator):
    return 10 * np.log10(numerator / denominator)


def reward_per_excitation(target_insertion_loss_db, band_insertion_loss_db, penalty_weight=DEFAULT_PENALTY_WEIGHT,
                          tolerance_db=DEFAULT_TOLERANCE_DB):
    """target_insertion_loss_db: IL_T^(e) (..., n_e); band_insertion_loss_db: IL_b^(e) (n_bands of T u G, ..., n_e).
    Returns (J^(e), penalty^(e)) with penalty = sum_b max(0, -IL_b - tau) (unweighted, w_b = 1)."""
    penalty = np.maximum(0.0, -np.asarray(band_insertion_loss_db) - tolerance_db).sum(axis=0)
    return target_insertion_loss_db - penalty_weight * penalty, penalty


def insertion_loss_decomposition(bare, layout, rigid):
    """bare, layout, rigid: dicts with band energies 'radiated' and 'input' (same shapes). Returns the nine dB
    arrays of the 2 x 2 table plus 'identity_residual_db' (largest violation of the five identities)."""
    efficiency = {name: energies["radiated"] / energies["input"]
                  for name, energies in (("bare", bare), ("layout", layout), ("rigid", rigid))}
    table = dict(
        il=decibel_ratio(bare["radiated"], layout["radiated"]),
        il_in=decibel_ratio(bare["input"], layout["input"]),
        il_rad=decibel_ratio(efficiency["bare"], efficiency["layout"]),
        il_mass=decibel_ratio(bare["radiated"], rigid["radiated"]),
        il_mass_in=decibel_ratio(bare["input"], rigid["input"]),
        il_mass_rad=decibel_ratio(efficiency["bare"], efficiency["rigid"]),
        dil_res=decibel_ratio(rigid["radiated"], layout["radiated"]),
        dil_res_in=decibel_ratio(rigid["input"], layout["input"]),
        dil_res_rad=decibel_ratio(efficiency["rigid"], efficiency["layout"]),
    )
    residuals = [table["il"] - table["il_in"] - table["il_rad"],
                 table["il"] - table["il_mass"] - table["dil_res"],
                 table["il_mass"] - table["il_mass_in"] - table["il_mass_rad"],
                 table["dil_res"] - table["dil_res_in"] - table["dil_res_rad"],
                 table["il_in"] - table["il_mass_in"] - table["dil_res_in"]]
    table["identity_residual_db"] = float(max(np.max(np.abs(residual)) for residual in residuals))
    return table


def summarize_layout(weight_matrix, target_rows, bare_powers, layout_powers, rigid_powers,
                     penalty_weight=DEFAULT_PENALTY_WEIGHT, tolerance_db=DEFAULT_TOLERANCE_DB):
    """Everything for one layout and one tuning. weight_matrix: rows = bands of T u G; target_rows: row indices of
    T. *_powers: dicts with 'radiated_power' and 'input_power' (n_f, n_e). Returns per-drive-point arrays:
    reward, penalty, the 2 x 2 table over T, over T u G and per band (n_bands, n_e)."""
    def energies(powers):
        radiated = band_energies(weight_matrix, powers["radiated_power"])
        supplied = band_energies(weight_matrix, powers["input_power"])
        return dict(bands=dict(radiated=radiated, input=supplied),
                    target=dict(radiated=radiated[target_rows].sum(0), input=supplied[target_rows].sum(0)),
                    all=dict(radiated=radiated.sum(0), input=supplied.sum(0)))
    bare, layout, rigid = energies(bare_powers), energies(layout_powers), energies(rigid_powers)
    per_band = insertion_loss_decomposition(bare["bands"], layout["bands"], rigid["bands"])
    target = insertion_loss_decomposition(bare["target"], layout["target"], rigid["target"])
    union = insertion_loss_decomposition(bare["all"], layout["all"], rigid["all"])
    reward, penalty = reward_per_excitation(target["il"], per_band["il"], penalty_weight, tolerance_db)
    return dict(reward=reward, penalty=penalty, target=target, union=union, per_band=per_band,
                mean_reward=float(reward.mean()))
