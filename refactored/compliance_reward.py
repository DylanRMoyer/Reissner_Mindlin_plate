"""Fast, exact band insertion loss of a resonator layout on the finite plate (AP2 reward), via the multi-resonator
compliance formulation (notation of Gap_Mechanisms.pdf, Section 2).

Idea: the resonators only act on the plate through point forces at their sites. Per frequency, with the damped
dynamic stiffness of the BARE plate K_d = K (1 + i gamma_p) - lambda M (lambda = omega^2), every site k gets a
point-load vector c_k (same basis weights and DOFs as point_coupling.py), and one factorization of K_d gives
    g_k = K_d^-1 c_k (one solve per site),   w0 = K_d^-1 f_s (shaker),
    C_jk = c_j^T g_k   (plate compliance between sites, complex symmetric),   w0_k = c_k^T w0.
A resonator on site k pushes the plate with F_k = Z_k w_k, Z_k = m_k lambda / (1 - lambda / lambda_r,k~),
lambda_r,k~ = (k_s,k / m_k)(1 + i gamma_r,k) (spring-only coupling, as in augmented_system.py). For the occupied
sites A (the 1-bits): (I - C_AA Z_A) w_A = w0_A and F_A = Z_A w_A. The plate velocity at the radiation points is
v = v0 + Vhat F with v0 = i omega I_rad w0, Vhat_k = i omega I_rad g_k (I_rad = interpolation
to the radiation points; not the Bloch reduction matrix T(k)), so with the radiation resistance matrix R
    P = P_bare + 2 Re(F_A^H r_A) + F_A^H Q_AA F_A,   P_bare = v0^H R v0,  r = Vhat^H R v0,  Q = Vhat^H R Vhat.
Everything that does not depend on the layout or on the resonator parameters (P_bare, w0_k, r, C, Q) is precomputed
once per frequency; a layout then costs one small dense solve per frequency.

Only the free, force-driven plate is supported (the case of main.py). Run in fenicsx-env-complex.

Performance: the per-layout path is many small (<= 100 x 100) batched solves; multithreaded OpenBLAS makes it ~20x
slower at full occupation (475 ms vs 25 ms with 16 vs 1 thread). Run reward evaluation with OMP_NUM_THREADS=1 (this OpenBLAS is OpenMP-threaded;
OPENBLAS_NUM_THREADS alone does not help, measured)
(set before numpy is imported) and parallelize over layouts or environments instead."""
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from petsc4py import PETSc
from scipy.sparse import csr_matrix

from frequency_sweep import assemble_dynamic_operators
from insertion_loss import band_insertion_loss_radiated_db, penalized_power_reduction
from point_coupling import locate_target_cell_degrees_of_freedom
from probe import build_interpolation_matrix
from radiation import build_radiation_points, radiation_resistance_matrix
from weak_form import define_weak_form, collapse_w_subspace


@dataclass
class CompliancePrecompute:
    """Layout-independent quantities per frequency (index 0 of every array = frequency).
    site_positions: (number_of_sites, 2), in the bit-string order of vamm_grid (index = i * n_y + j)."""
    f_values: np.ndarray                    # (n_f,) Hz
    site_positions: np.ndarray              # (n_s, 2) m
    radiated_power_bare: np.ndarray         # (n_f,) W, P_bare
    bare_deflection_at_sites: np.ndarray    # (n_f, n_s) complex, w0_k
    radiation_cross_term: np.ndarray        # (n_f, n_s) complex, r_k
    compliance_matrix: np.ndarray           # (n_f, n_s, n_s) complex symmetric, C
    radiation_coupling_matrix: np.ndarray   # (n_f, n_s, n_s) complex Hermitian, Q


# --- Building blocks (all on the plate's mixed-space DOF numbering, "parent" numbering) ---

def build_point_load_matrix(domain, function_space, positions, amplitudes=None):
    """Sparse (n_plate, n_points) matrix whose column p is the consistent point-load vector of a unit force at
    positions[p] (basis weights phi on the w DOFs of the containing cell, exactly as point_coupling.py and
    shaker_force.py build them). amplitudes scales the columns (default 1)."""
    number_of_plate_dofs = function_space.dofmap.index_map.size_local * function_space.dofmap.index_map_bs
    rows, columns, values = [], [], []
    for column, (x, y) in enumerate(positions):
        phi, global_dofs_parent, _ = locate_target_cell_degrees_of_freedom(
            domain, function_space, SimpleNamespace(x=float(x), y=float(y)))
        amplitude = 1.0 if amplitudes is None else amplitudes[column]
        rows.extend(global_dofs_parent)
        columns.extend([column] * len(phi))
        values.extend(amplitude * np.asarray(phi))
    # duplicates (none expected within one column) would be summed, as ADD_VALUES does in the FE pipeline
    return csr_matrix((values, (rows, columns)), shape=(number_of_plate_dofs, len(positions)))


def build_radiation_interpolation(domain, function_space, plate_config):
    """Interpolation I_rad from the mixed-space solution vector to the radiation points (one per mesh cell, as in
    radiation.build_radiation_points), plus the piston area dS and the distance matrix r."""
    probes, piston_area, distances = build_radiation_points(domain, function_space, plate_config)
    function_space_w, w_to_parent = collapse_w_subspace(function_space)
    number_of_w_dofs = function_space_w.dofmap.index_map.size_local * function_space_w.dofmap.index_map_bs
    interpolation_w = build_interpolation_matrix(probes, number_of_w_dofs).tocoo()
    number_of_plate_dofs = function_space.dofmap.index_map.size_local * function_space.dofmap.index_map_bs
    interpolation_parent = csr_matrix(
        (interpolation_w.data, (interpolation_w.row, np.asarray(w_to_parent)[interpolation_w.col])),
        shape=(interpolation_w.shape[0], number_of_plate_dofs))
    return interpolation_parent, piston_area, distances


def solve_many_right_hand_sides(dynamic_stiffness, right_hand_sides, factorization_package="mumps"):
    """One LU factorization of dynamic_stiffness, then all columns of the dense (n, m) array right_hand_sides
    (KSPMatSolve: MUMPS solves the block of right-hand sides in one call). Returns the (n, m) complex solution."""
    solver = PETSc.KSP().create(PETSc.COMM_SELF)
    solver.setOperators(dynamic_stiffness)
    solver.setType("preonly")
    solver.getPC().setType("lu")
    if factorization_package is not None:
        solver.getPC().setFactorSolverType(factorization_package)
    solver.setUp()
    number_of_rows, number_of_columns = right_hand_sides.shape
    rhs_matrix = PETSc.Mat().createDense((number_of_rows, number_of_columns), comm=PETSc.COMM_SELF,
                                         array=np.asfortranarray(right_hand_sides, dtype=PETSc.ScalarType))
    solution_matrix = PETSc.Mat().createDense((number_of_rows, number_of_columns), comm=PETSc.COMM_SELF)
    solution_matrix.setUp()
    solver.matSolve(rhs_matrix, solution_matrix)
    solution = solution_matrix.getDenseArray().copy()
    solver.destroy(); rhs_matrix.destroy(); solution_matrix.destroy()
    return solution


def real_times_complex(real_matrix, complex_matrix):
    """real_matrix @ complex_matrix with two real BLAS products (avoids promoting the large real matrix)."""
    return real_matrix @ complex_matrix.real + 1j * (real_matrix @ complex_matrix.imag)


# --- Precompute ---

def precompute_compliance(setup, frequency_grid, site_positions, factorization_package="mumps", verbose=True,
                          excitation_load_vector=None):
    """Per frequency of frequency_grid: P_bare, w0_k, r, C, Q for the given sites (see the module docstring).
    setup: parameter_study.FinitePlateSetup (plate, mesh, shaker, gamma_plate, shear rule); free plate only.
    excitation_load_vector: optional plate-sized load vector f_s (parent numbering) replacing the point shaker, e.g.
    line_load.build_line_load_vector; None keeps the shaker of setup.shaker_config (old results unchanged). Only
    w0, r and P_bare depend on it; C and Q do not.
    Returns (CompliancePrecompute, timings dict)."""
    if not setup.free_plate or setup.excitation != "force":
        raise NotImplementedError("compliance precompute supports the free, force-driven plate only")
    timings = {}
    start = time.perf_counter()
    frequency_grid = np.asarray(frequency_grid, dtype=float)
    site_positions = np.asarray(site_positions, dtype=float)
    number_of_sites = len(site_positions)

    mass_form, _, stiffness_form = define_weak_form(setup.function_space, setup.problem,
                                                    shear_quadrature_degree=setup.shear_quadrature_degree)
    stiffness_plate, mass_plate = assemble_dynamic_operators(a=stiffness_form, m=mass_form, bcs=[],
                                                             domain=setup.domain, gamma=setup.gamma_plate)
    site_load_matrix = build_point_load_matrix(setup.domain, setup.function_space, site_positions)
    if excitation_load_vector is None:
        excitation_column = build_point_load_matrix(setup.domain, setup.function_space,
                                                    [(setup.shaker_config.x, setup.shaker_config.y)],
                                                    amplitudes=[setup.shaker_config.force_amplitude]).toarray()
    else:
        excitation_column = np.asarray(excitation_load_vector, dtype=complex).reshape(-1, 1)
        if excitation_column.shape[0] != site_load_matrix.shape[0]:
            raise ValueError(f"excitation_load_vector has {excitation_column.shape[0]} entries, the plate "
                             f"{site_load_matrix.shape[0]} DOFs")
    # column 0 = excitation (shaker or e.g. line load), columns 1.. = sites
    right_hand_sides = np.hstack([excitation_column, site_load_matrix.toarray()]).astype(complex)
    interpolation, piston_area, distances = build_radiation_interpolation(
        setup.domain, setup.function_space, setup.plate_config)
    timings["setup_s"] = time.perf_counter() - start

    number_of_frequencies = len(frequency_grid)
    radiated_power_bare = np.empty(number_of_frequencies)
    bare_deflection_at_sites = np.empty((number_of_frequencies, number_of_sites), dtype=complex)
    radiation_cross_term = np.empty((number_of_frequencies, number_of_sites), dtype=complex)
    compliance_matrix = np.empty((number_of_frequencies, number_of_sites, number_of_sites), dtype=complex)
    radiation_coupling_matrix = np.empty((number_of_frequencies, number_of_sites, number_of_sites), dtype=complex)
    solve_time = radiation_time = 0.0

    for index, frequency in enumerate(frequency_grid):
        omega = 2 * np.pi * frequency
        step_start = time.perf_counter()
        dynamic_stiffness = stiffness_plate.copy()
        dynamic_stiffness.axpy(-omega ** 2, mass_plate, structure=PETSc.Mat.Structure.SAME_NONZERO_PATTERN)
        solutions = solve_many_right_hand_sides(dynamic_stiffness, right_hand_sides, factorization_package)
        dynamic_stiffness.destroy()
        at_sites = site_load_matrix.T @ solutions                        # (n_s, 1 + n_s): c_j^T [w0, g_k]
        bare_deflection_at_sites[index] = at_sites[:, 0]
        compliance_matrix[index] = at_sites[:, 1:]
        solve_end = time.perf_counter()

        velocities = 1j * omega * (interpolation @ solutions)            # (n_points, 1 + n_s): [v0, Vhat]
        resistance = radiation_resistance_matrix(distances, piston_area, omega)
        resistance_times_velocities = real_times_complex(resistance, velocities)
        del resistance
        projected = velocities.conj().T @ resistance_times_velocities    # (1 + n_s)^2, Hermitian
        radiated_power_bare[index] = projected[0, 0].real
        radiation_cross_term[index] = projected[1:, 0]
        radiation_coupling_matrix[index] = projected[1:, 1:]
        radiation_end = time.perf_counter()

        solve_time += solve_end - step_start
        radiation_time += radiation_end - solve_end
        if verbose and (index == 0 or (index + 1) % 10 == 0 or index + 1 == number_of_frequencies):
            print(f"  precompute {index + 1}/{number_of_frequencies} ({frequency:.1f} Hz): "
                  f"solves {solve_end - step_start:.2f} s, radiation {radiation_end - solve_end:.2f} s", flush=True)

    timings.update(solve_total_s=solve_time, radiation_total_s=radiation_time,
                   total_s=time.perf_counter() - start, number_of_frequencies=number_of_frequencies,
                   per_frequency_s=(solve_time + radiation_time) / number_of_frequencies)
    precompute = CompliancePrecompute(
        f_values=frequency_grid, site_positions=site_positions, radiated_power_bare=radiated_power_bare,
        bare_deflection_at_sites=bare_deflection_at_sites, radiation_cross_term=radiation_cross_term,
        compliance_matrix=compliance_matrix, radiation_coupling_matrix=radiation_coupling_matrix)
    return precompute, timings


def restrict_to_frequencies(precompute, frequency_indices):
    """The same precompute on a subset of its frequencies (e.g. every 4th point of a fine grid)."""
    frequency_indices = np.asarray(frequency_indices)
    return CompliancePrecompute(
        f_values=precompute.f_values[frequency_indices], site_positions=precompute.site_positions,
        radiated_power_bare=precompute.radiated_power_bare[frequency_indices],
        bare_deflection_at_sites=precompute.bare_deflection_at_sites[frequency_indices],
        radiation_cross_term=precompute.radiation_cross_term[frequency_indices],
        compliance_matrix=precompute.compliance_matrix[frequency_indices],
        radiation_coupling_matrix=precompute.radiation_coupling_matrix[frequency_indices])


# --- Per layout ---

def per_site_values(value, number_of_sites, name):
    """A scalar or an array of length number_of_sites -> array of length number_of_sites."""
    values = np.broadcast_to(np.asarray(value, dtype=float), (number_of_sites,)) if np.ndim(value) == 0 \
        else np.asarray(value, dtype=float)
    if values.shape != (number_of_sites,):
        raise ValueError(f"{name} must be a scalar or have one entry per site ({number_of_sites}), got {values.shape}")
    return values


def resonator_forces(precompute, state, stiffness, mass, gamma=0.0):
    """Forces F_A (n_f, n_A) of the occupied sites on the plate, and the occupied site indices A.
    state: bit string over the sites; stiffness, mass, gamma: scalars or one value per site (entries of empty
    sites are ignored), so per-resonator tuning works without a new precompute."""
    state = np.asarray(state)
    number_of_sites = len(precompute.site_positions)
    if state.shape != (number_of_sites,) or not np.isin(state, (0, 1)).all():
        raise ValueError(f"state must be a bit string of length {number_of_sites}")
    occupied = np.flatnonzero(state)
    stiffness = per_site_values(stiffness, number_of_sites, "stiffness")[occupied]
    mass = per_site_values(mass, number_of_sites, "mass")[occupied]
    gamma = per_site_values(gamma, number_of_sites, "gamma")[occupied]
    if (stiffness <= 0).any() or (mass <= 0).any() or (gamma < 0).any():
        raise ValueError("stiffness and mass must be positive and gamma non-negative")

    eigenvalue = (2 * np.pi * precompute.f_values) ** 2                           # lambda = omega^2, (n_f,)
    resonator_eigenvalue = (stiffness / mass) * (1 + 1j * gamma)                   # lambda_r~, (n_A,)
    impedance = mass[None, :] * eigenvalue[:, None] / (1 - eigenvalue[:, None] / resonator_eigenvalue[None, :])
    compliance_occupied = precompute.compliance_matrix[:, occupied[:, None], occupied[None, :]]   # (n_f, n_A, n_A)
    system = np.eye(len(occupied))[None] - compliance_occupied * impedance[:, None, :]           # I - C_AA Z_A
    deflection_occupied = np.linalg.solve(system, precompute.bare_deflection_at_sites[:, occupied][..., None])[..., 0]
    return impedance * deflection_occupied, occupied


def radiated_power_of_layout(precompute, state, stiffness, mass, gamma=0.0):
    """Radiated power P(f) (n_f,) of the plate with resonators on the 1-bits of state (all frequencies at once).
    The empty layout returns P_bare exactly."""
    forces, occupied = resonator_forces(precompute, state, stiffness, mass, gamma)
    if len(occupied) == 0:
        return precompute.radiated_power_bare.copy()
    cross = precompute.radiation_cross_term[:, occupied]
    coupling = precompute.radiation_coupling_matrix[:, occupied[:, None], occupied[None, :]]
    quadratic = np.einsum("fa,fa->f", forces.conj(), np.matmul(coupling, forces[..., None])[..., 0])
    return precompute.radiated_power_bare + 2 * np.einsum("fa,fa->f", forces.conj(), cross).real + quadratic.real


def band_insertion_loss_of_layout(precompute, state, stiffness, mass, gamma=0.0, band_hz=(1000.0, 1300.0)):
    """Band insertion loss 10 log10(int P_bare / int P) over band_hz (insertion_loss.band_insertion_loss_radiated_db,
    trapezoidal on the precompute's grid). Returns (IL in dB, P(f))."""
    radiated_power = radiated_power_of_layout(precompute, state, stiffness, mass, gamma)
    insertion_loss_db = band_insertion_loss_radiated_db(precompute.f_values, precompute.radiated_power_bare,
                                                        radiated_power, band_hz[0], band_hz[1])
    return insertion_loss_db, radiated_power


def penalized_reduction_of_layout(precompute, state, stiffness, mass, gamma=0.0, band_hz=(1000.0, 1300.0),
                                  harm_weight=1.0, normalize_full=False):
    """Dylan's sign-aware reward insertion_loss.penalized_power_reduction on the fast-path P(f):
    R = (int max(Delta, 0) df - harm_weight * int max(-Delta, 0) df) / int P_bare df over band_hz,
    Delta = P_bare - P. harm_weight (lam in insertion_loss.py, >= 1) weights the frequencies where the
    resonators increase the power; harm_weight = 1 gives R = 1 - int P / int P_bare, the linear form of the band
    IL (IL = -10 log10(1 - R)). Default 1 here (insertion_loss.py defaults to 2) until the reward is settled.
    normalize_full: normalize by int P_bare over the whole precompute grid instead of the band.
    Returns (R, P(f))."""
    radiated_power = radiated_power_of_layout(precompute, state, stiffness, mass, gamma)
    reward = penalized_power_reduction(precompute.f_values, precompute.radiated_power_bare, radiated_power,
                                       band_hz[0], band_hz[1], lam=harm_weight, normalize_full=normalize_full)
    return reward, radiated_power
