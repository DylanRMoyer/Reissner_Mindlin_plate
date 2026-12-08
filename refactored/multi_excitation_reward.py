"""Compliance reward with many drive points, input power, rigid-mass twin and energy balance (AP2, Gap_Mechanisms.pdf
Section 5.3). Extends compliance_reward.py without changing it: same factorization, point-load vectors, radiation
points and resonator impedance; the old single-shaker path stays as it was.

Per frequency, with K_d = K (1 + i gamma_p) - lambda M of the bare plate and unit point loads c_e (drive points e)
and c_k (sites k), one factorization gives
    w0_e = K_d^-1 c_e  (bare field of drive point e),   g_k = K_d^-1 c_k  (field of a unit force at site k).
Stored (n_e drive points, n_s sites):
    bare_deflection_at_sites[e, k] = c_k^T w0_e       (= C_ek by reciprocity, K_d complex symmetric)
    bare_drive_point_deflection[e] = c_e^T w0_e
    compliance_matrix[j, k]        = c_j^T g_k
    radiated_power_bare[e]         = v0_e^H R v0_e,  radiation_cross_term[e, k] = Vhat_k^H R v0_e,
    radiation_coupling_matrix      = Vhat^H R Vhat          (v = i omega I_rad w, R radiation resistance)
    optional (energy balance): stiffness_energy_bare[e] = w0_e^H K w0_e, stiffness_cross[e, k] = g_k^H K w0_e,
    stiffness_coupling = g^H K g, with the undamped real K.
Layout A, drive point e: (I - C_AA Z_A) w_A = w0_A(e), F_A = Z_A w_A,
    P = P_bare + 2 Re(F^H r) + F^H Q F,   w_e = w0_e(e) + sum_k C_ek F_k,   P_in = 1/2 Re(i omega w_e) (F = 1 N),
    resonators: Z_k = m_k lambda / (1 - lambda / lambda_r~),  rigid-mass twin: Z_k = m_k lambda.
Energy balance (radiation does not load the plate): P_in = 1/2 omega gamma_p w^H K w
    + sum_k 1/2 omega gamma_r,k k_s,k |w_k - u_k|^2,  u_k = w_k / (1 - lambda / lambda_r~,k).

Run in fenicsx-env-complex. Layout evaluation: OMP_NUM_THREADS=1 (see compliance_reward.py)."""
import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from petsc4py import PETSc
from scipy.sparse import csr_matrix

from compliance_reward import (build_point_load_matrix, build_radiation_interpolation, solve_many_right_hand_sides,
                               real_times_complex, per_site_values)
from frequency_sweep import assemble_dynamic_operators
from radiation import radiation_resistance_matrix
from weak_form import define_weak_form


@dataclass
class MultiExcitationPrecompute:
    """Layout-independent quantities; axis 0 = frequency, then drive point e, then site k."""
    f_values: np.ndarray                     # (n_f,)
    site_positions: np.ndarray               # (n_s, 2)
    excitation_positions: np.ndarray         # (n_e, 2)
    gamma_plate: np.ndarray                  # () plate loss factor
    radiated_power_bare: np.ndarray          # (n_f, n_e)
    bare_deflection_at_sites: np.ndarray     # (n_f, n_e, n_s)  w0_k(e) = C_ek
    bare_drive_point_deflection: np.ndarray  # (n_f, n_e)
    radiation_cross_term: np.ndarray         # (n_f, n_e, n_s)
    compliance_matrix: np.ndarray            # (n_f, n_s, n_s)
    radiation_coupling_matrix: np.ndarray    # (n_f, n_s, n_s)
    stiffness_energy_bare: np.ndarray        # (n_f, n_e) or (0,) without dissipation data
    stiffness_cross: np.ndarray              # (n_f, n_e, n_s) or (0,)
    stiffness_coupling: np.ndarray           # (n_f, n_s, n_s) or (0,)

    @property
    def has_dissipation(self):
        return self.stiffness_coupling.ndim == 3


def petsc_to_scipy(matrix):
    row_pointer, column_indices, values = matrix.getValuesCSR()
    return csr_matrix((values, column_indices, row_pointer), shape=matrix.getSize())


def site_load_matrix_rows(function_space):
    """Number of plate DOFs (rows of the point-load matrices)."""
    return function_space.dofmap.index_map.size_local * function_space.dofmap.index_map_bs


def precompute_multi_excitation(setup, frequency_grid, site_positions, excitation_positions,
                                factorization_package="mumps", include_dissipation=True, verbose=True,
                                reciprocity_tolerance=1e-8, excitation_load_vectors=None):
    """Precompute for all drive points at once (one factorization per frequency, n_e + n_s right-hand sides).
    setup: parameter_study.FinitePlateSetup (free, force-driven plate). Returns (MultiExcitationPrecompute, timings).
    excitation_load_vectors: optional (n_plate, m) real load vectors (e.g. line_load.build_line_load_vector) appended
    as m further excitations after the point drive points; their excitation_positions are NaN and their
    "drive-point deflection" is f^T w (so the input power is -1/2 omega Im(f^T w), as for a unit point force).
    Default None: point drive points only (unchanged)."""
    if not setup.free_plate or setup.excitation != "force":
        raise NotImplementedError("free, force-driven plate only")
    start = time.perf_counter()
    frequency_grid = np.asarray(frequency_grid, dtype=float)
    site_positions = np.asarray(site_positions, dtype=float)
    excitation_positions = np.asarray(excitation_positions, dtype=float)
    number_of_frequencies, number_of_sites = len(frequency_grid), len(site_positions)
    number_of_excitations = len(excitation_positions)

    mass_form, _, stiffness_form = define_weak_form(setup.function_space, setup.problem,
                                                    shear_quadrature_degree=setup.shear_quadrature_degree)
    stiffness_plate, mass_plate = assemble_dynamic_operators(a=stiffness_form, m=mass_form, bcs=[],
                                                             domain=setup.domain, gamma=setup.gamma_plate)
    stiffness_undamped = None
    if include_dissipation:
        stiffness_petsc, unused_mass = assemble_dynamic_operators(a=stiffness_form, m=mass_form, bcs=[],
                                                                  domain=setup.domain, gamma=0.0)
        stiffness_undamped = petsc_to_scipy(stiffness_petsc)
        stiffness_petsc.destroy(); unused_mass.destroy()
    site_load_matrix = build_point_load_matrix(setup.domain, setup.function_space, site_positions)
    if len(excitation_positions):
        excitation_load_matrix = build_point_load_matrix(setup.domain, setup.function_space, excitation_positions)
    else:
        excitation_load_matrix = csr_matrix((site_load_matrix_rows(setup.function_space), 0))
    if excitation_load_vectors is not None:
        from scipy.sparse import hstack as sparse_hstack
        extra = csr_matrix(np.asarray(excitation_load_vectors, dtype=float).reshape(excitation_load_matrix.shape[0], -1))
        excitation_load_matrix = sparse_hstack([excitation_load_matrix, extra]).tocsr()
        excitation_positions = np.vstack([excitation_positions.reshape(-1, 2), np.full((extra.shape[1], 2), np.nan)])
        number_of_excitations = len(excitation_positions)
    right_hand_sides = np.hstack([excitation_load_matrix.toarray(), site_load_matrix.toarray()]).astype(complex)
    interpolation, piston_area, distances = build_radiation_interpolation(
        setup.domain, setup.function_space, setup.plate_config)
    timings = dict(setup_s=time.perf_counter() - start)

    shape_e, shape_es, shape_ss = ((number_of_frequencies, number_of_excitations),
                                   (number_of_frequencies, number_of_excitations, number_of_sites),
                                   (number_of_frequencies, number_of_sites, number_of_sites))
    radiated_power_bare = np.empty(shape_e)
    bare_deflection_at_sites = np.empty(shape_es, dtype=complex)
    bare_drive_point_deflection = np.empty(shape_e, dtype=complex)
    radiation_cross_term = np.empty(shape_es, dtype=complex)
    compliance_matrix = np.empty(shape_ss, dtype=complex)
    radiation_coupling_matrix = np.empty(shape_ss, dtype=complex)
    if include_dissipation:
        stiffness_energy_bare = np.empty(shape_e)
        stiffness_cross = np.empty(shape_es, dtype=complex)
        stiffness_coupling = np.empty(shape_ss, dtype=complex)
    else:
        stiffness_energy_bare = stiffness_cross = stiffness_coupling = np.empty(0)
    solve_time = radiation_time = dissipation_time = 0.0
    worst_reciprocity = 0.0
    n_e = number_of_excitations

    for index, frequency in enumerate(frequency_grid):
        omega = 2 * np.pi * frequency
        step_start = time.perf_counter()
        dynamic_stiffness = stiffness_plate.copy()
        dynamic_stiffness.axpy(-omega ** 2, mass_plate, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        solutions = solve_many_right_hand_sides(dynamic_stiffness, right_hand_sides, factorization_package)
        dynamic_stiffness.destroy()
        at_sites = site_load_matrix.T @ solutions                          # (n_s, n_e + n_s)
        at_excitations = excitation_load_matrix.T @ solutions              # (n_e, n_e + n_s)
        bare_deflection_at_sites[index] = at_sites[:, :n_e].T
        compliance_matrix[index] = at_sites[:, n_e:]
        bare_drive_point_deflection[index] = np.diag(at_excitations[:, :n_e])
        # reciprocity: c_e^T g_k must equal c_k^T w0_e
        reciprocity = np.max(np.abs(at_excitations[:, n_e:] - at_sites[:, :n_e].T)) / np.max(np.abs(at_sites[:, :n_e]))
        worst_reciprocity = max(worst_reciprocity, reciprocity)
        solve_end = time.perf_counter()

        velocities = 1j * omega * (interpolation @ solutions)
        resistance = radiation_resistance_matrix(distances, piston_area, omega)
        resistance_times_velocities = real_times_complex(resistance, velocities)
        del resistance
        projected = velocities.conj().T @ resistance_times_velocities      # Hermitian (n_e + n_s)^2
        radiated_power_bare[index] = np.diag(projected[:n_e, :n_e]).real
        radiation_cross_term[index] = projected[n_e:, :n_e].T              # [e, k] = Vhat_k^H R v0_e
        radiation_coupling_matrix[index] = projected[n_e:, n_e:]
        radiation_end = time.perf_counter()

        if include_dissipation:
            stiffness_times_solutions = real_times_complex(stiffness_undamped, solutions)
            stiffness_energy_bare[index] = np.einsum("ne,ne->e", solutions[:, :n_e].conj(),
                                                     stiffness_times_solutions[:, :n_e]).real
            site_fields_conjugate = solutions[:, n_e:].conj().T
            stiffness_cross[index] = (site_fields_conjugate @ stiffness_times_solutions[:, :n_e]).T
            stiffness_coupling[index] = site_fields_conjugate @ stiffness_times_solutions[:, n_e:]
        dissipation_end = time.perf_counter()

        solve_time += solve_end - step_start
        radiation_time += radiation_end - solve_end
        dissipation_time += dissipation_end - radiation_end
        if verbose and (index == 0 or (index + 1) % 10 == 0 or index + 1 == number_of_frequencies):
            print(f"  multi-excitation precompute {index + 1}/{number_of_frequencies} ({frequency:.1f} Hz): solves "
                  f"{solve_end - step_start:.2f} s, radiation {radiation_end - solve_end:.2f} s, dissipation "
                  f"{dissipation_end - radiation_end:.2f} s", flush=True)

    if worst_reciprocity > reciprocity_tolerance:
        raise RuntimeError(f"reciprocity C_ek = C_ke violated: {worst_reciprocity:.2e}")
    timings.update(solve_total_s=solve_time, radiation_total_s=radiation_time, dissipation_total_s=dissipation_time,
                   total_s=time.perf_counter() - start, number_of_frequencies=number_of_frequencies,
                   per_frequency_s=(solve_time + radiation_time + dissipation_time) / number_of_frequencies,
                   worst_reciprocity=worst_reciprocity)
    precompute = MultiExcitationPrecompute(
        f_values=frequency_grid, site_positions=site_positions, excitation_positions=excitation_positions,
        gamma_plate=np.asarray(setup.gamma_plate, dtype=float), radiated_power_bare=radiated_power_bare,
        bare_deflection_at_sites=bare_deflection_at_sites, bare_drive_point_deflection=bare_drive_point_deflection,
        radiation_cross_term=radiation_cross_term, compliance_matrix=compliance_matrix,
        radiation_coupling_matrix=radiation_coupling_matrix, stiffness_energy_bare=stiffness_energy_bare,
        stiffness_cross=stiffness_cross, stiffness_coupling=stiffness_coupling)
    return precompute, timings


# --- storage ---

def save_precompute(path, precompute, settings_blob=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + "_partial.npz")
    np.savez(temporary, settings=np.array(settings_blob), **dataclasses.asdict(precompute))
    temporary.replace(path)


def load_precompute(path):
    with np.load(path, allow_pickle=False) as data:
        return MultiExcitationPrecompute(**{field.name: data[field.name]
                                            for field in dataclasses.fields(MultiExcitationPrecompute)})


def concatenate_frequency_chunks(chunks):
    """Join precomputes of consecutive frequency chunks (same sites and drive points)."""
    first = chunks[0]
    values = {}
    for field in dataclasses.fields(MultiExcitationPrecompute):
        name = field.name
        if name in ("site_positions", "excitation_positions", "gamma_plate"):
            values[name] = getattr(first, name)
        elif getattr(first, name).ndim == 1 and name != "f_values" and getattr(first, name).size == 0:
            values[name] = getattr(first, name)
        else:
            values[name] = np.concatenate([getattr(chunk, name) for chunk in chunks], axis=0)
    return MultiExcitationPrecompute(**values)


def select_excitations(precompute, excitation_indices):
    """The same precompute restricted to a subset of drive points (copies the per-drive-point arrays)."""
    excitation_indices = np.asarray(excitation_indices)
    values = dataclasses.asdict(precompute)
    values["excitation_positions"] = precompute.excitation_positions[excitation_indices]
    for name in ("radiated_power_bare", "bare_deflection_at_sites", "bare_drive_point_deflection",
                 "radiation_cross_term"):
        values[name] = getattr(precompute, name)[:, excitation_indices]
    if precompute.has_dissipation:
        for name in ("stiffness_energy_bare", "stiffness_cross"):
            values[name] = getattr(precompute, name)[:, excitation_indices]
    return MultiExcitationPrecompute(**values)


# --- per layout ---

def resonator_impedance(eigenvalue, stiffness, mass, gamma, rigid):
    """Z (n_f, n_A): resonator m lambda / (1 - lambda / lambda_r~) or rigid mass m lambda."""
    if rigid:
        return mass[None, :] * eigenvalue[:, None]
    resonator_eigenvalue = (stiffness / mass) * (1 + 1j * gamma)
    return mass[None, :] * eigenvalue[:, None] / (1 - eigenvalue[:, None] / resonator_eigenvalue[None, :])


def evaluate_layout(precompute, state, stiffness, mass, gamma=0.0, variants=("resonator", "rigid"),
                    include_dissipation=False):
    """Radiated and input power of layout state for every drive point of the precompute, for each variant
    ('resonator' = the layout A, 'rigid' = the rigid-mass twin (A, M)). Returns {variant: dict(radiated_power,
    input_power[, plate_dissipation, resonator_dissipation]) with arrays (n_f, n_e)}. The empty layout returns
    the bare values for every variant."""
    state = np.asarray(state)
    number_of_sites = len(precompute.site_positions)
    if state.shape != (number_of_sites,) or not np.isin(state, (0, 1)).all():
        raise ValueError(f"state must be a bit string of length {number_of_sites}")
    if include_dissipation and not precompute.has_dissipation:
        raise ValueError("this precompute has no dissipation data (include_dissipation=False at precompute time)")
    occupied = np.flatnonzero(state)
    stiffness = per_site_values(stiffness, number_of_sites, "stiffness")[occupied]
    mass = per_site_values(mass, number_of_sites, "mass")[occupied]
    gamma = per_site_values(gamma, number_of_sites, "gamma")[occupied]
    omega = 2 * np.pi * precompute.f_values
    eigenvalue = omega ** 2
    gamma_plate = float(precompute.gamma_plate)
    bare_input = -0.5 * omega[:, None] * precompute.bare_drive_point_deflection.imag

    if len(occupied) == 0:
        bare = dict(radiated_power=precompute.radiated_power_bare.copy(), input_power=bare_input)
        if include_dissipation:
            bare.update(plate_dissipation=0.5 * omega[:, None] * gamma_plate * precompute.stiffness_energy_bare,
                        resonator_dissipation=np.zeros_like(bare_input))
        return {variant: dict(bare) for variant in variants}

    index_rows, index_columns = occupied[:, None], occupied[None, :]
    compliance_occupied = precompute.compliance_matrix[:, index_rows, index_columns]           # (n_f, n_A, n_A)
    coupling_occupied = precompute.radiation_coupling_matrix[:, index_rows, index_columns]
    bare_at_occupied = precompute.bare_deflection_at_sites[:, :, occupied]                      # (n_f, n_e, n_A)
    cross_occupied = precompute.radiation_cross_term[:, :, occupied]
    identity = np.eye(len(occupied))[None]
    results = {}
    for variant in variants:
        rigid = variant == "rigid"
        impedance = resonator_impedance(eigenvalue, stiffness, mass, gamma, rigid)                # (n_f, n_A)
        system = identity - compliance_occupied * impedance[:, None, :]
        deflection = np.linalg.solve(system, bare_at_occupied.transpose(0, 2, 1))              # (n_f, n_A, n_e)
        forces = impedance[:, :, None] * deflection
        cross = np.einsum("fae,fea->fe", forces.conj(), cross_occupied).real
        quadratic = np.einsum("fae,fae->fe", forces.conj(), coupling_occupied @ forces).real
        radiated_power = precompute.radiated_power_bare + 2 * cross + quadratic
        drive_point_deflection = precompute.bare_drive_point_deflection + np.einsum("fea,fae->fe", bare_at_occupied,
                                                                                    forces)
        result = dict(radiated_power=radiated_power, input_power=-0.5 * omega[:, None] * drive_point_deflection.imag)
        if include_dissipation:
            stiffness_cross_occupied = precompute.stiffness_cross[:, :, occupied]
            stiffness_coupling_occupied = precompute.stiffness_coupling[:, index_rows, index_columns]
            strain_energy = (precompute.stiffness_energy_bare
                             + 2 * np.einsum("fae,fea->fe", forces.conj(), stiffness_cross_occupied).real
                             + np.einsum("fae,fae->fe", forces.conj(), stiffness_coupling_occupied @ forces).real)
            result["plate_dissipation"] = 0.5 * omega[:, None] * gamma_plate * strain_energy
            if rigid:
                result["resonator_dissipation"] = np.zeros_like(radiated_power)
            else:
                resonator_eigenvalue = (stiffness / mass) * (1 + 1j * gamma)
                ratio = eigenvalue[:, None] / resonator_eigenvalue[None, :]                     # (n_f, n_A)
                relative_factor = -ratio / (1 - ratio)                                         # (w - u) / w
                relative = deflection * relative_factor[:, :, None]
                result["resonator_dissipation"] = 0.5 * omega[:, None] * np.einsum(
                    "a,fae->fe", gamma * stiffness, np.abs(relative) ** 2)
        results[variant] = result
    return results
