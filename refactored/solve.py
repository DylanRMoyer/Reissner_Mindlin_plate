import numpy as np
from dolfinx import fem
from slepc4py import SLEPc
from weak_form import define_weak_form
from dolfinx.fem.petsc import LinearProblem
from augmented_system import augment_stiffness_matrix, augment_mass_matrix, validate_augmented_system

def assemble_plate_matrix(a, bcs, diag_value=1.0):
    """Assemble a plate system matrix (K or M) with Dirichlet BCs applied.

    diag_value: value placed on the diagonal for constrained DOFs.
    Use the default 1.0 for a normal, well-scaled matrix (e.g. M).
    Use a large value (e.g. 1e10) for K specifically, to push
    constrained-DOF eigenmodes far outside the eigenvalue range of
    interest and avoid spurious eigenvalue clusters in the SLEPc solve.
    """
    assembled_matrix = fem.petsc.assemble_matrix(fem.form(a), bcs=bcs, diag=diag_value)
    assembled_matrix.assemble()

    return assembled_matrix

def solve_evp(
        domain, function_space, problem, bcs, vamm_list=None,
        phi_list=None, global_dofs_parent_list=None, eigenmode_number: int = 6, target_hz: float = 0.0,
        validate_augmentation=True, ncv_factor: int = 2, shear_quadrature_degree: int | None = None,
        shift_at_target: bool = False):
    # shear_quadrature_degree: None keeps the reduced 2x2 shear rule (old results); 4 = full 3x3 Gauss, which removes
    # the spurious hourglass mode of Lagrange Q2 (see theory_notes_tex/hourglass_mode.tex)
    m, _, a = define_weak_form(function_space, problem, shear_quadrature_degree=shear_quadrature_degree)
    K = assemble_plate_matrix(a, bcs, diag_value=1e10)
    M = assemble_plate_matrix(m, bcs)

    if vamm_list is not None:
        if phi_list is None or global_dofs_parent_list is None:
            raise TypeError("phi_list and global_dofs_parent_list are required when vamm_config_list is provided")
        K_aug, n_plate = augment_stiffness_matrix(
            K=K, vamm_list=vamm_list, phi_list=phi_list, global_dofs_parent_list=global_dofs_parent_list)
        M_aug = augment_mass_matrix(M=M, vamm_list=vamm_list)

        # Validate augmentation
        if validate_augmentation:
            validate_augmented_system(
                K_aug=K_aug, M_aug=M_aug, K=K, n_plate=n_plate,
                vamm_list=vamm_list, phi_list=phi_list, global_dofs_parent_list=global_dofs_parent_list)

    else:
        K_aug, M_aug, n_plate = K, M, K.getSize()[0]

    eps = SLEPc.EPS().create(domain.comm)
    eps.setOperators(K_aug, M_aug)
    eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)

    st = eps.getST()
    st.setType(SLEPc.ST.Type.SINVERT)
    # target near zero -- lowest frequencies. The explicit shift overrides the target for the shift-invert, so a
    # nonzero target_hz only reorders the result. shift_at_target=True puts the shift at the target instead
    # (modes around target_hz); the default keeps the old behavior and results.
    st.setShift((2 * np.pi * target_hz) ** 2 if shift_at_target else 0.0)

    eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
    eps.setTarget((2*np.pi*target_hz)**2)
    eps.setDimensions(nev=eigenmode_number, ncv = ncv_factor * eigenmode_number)  # how many eigenpairs to converge
    eps.solve()

    n_converged = eps.getConverged()
    if n_converged < eigenmode_number:
        raise RuntimeError(
            f"SLEPc converged only {n_converged} of {eigenmode_number} requested eigenpairs "
            f"(reason={eps.getConvergedReason()}); increase ncv or check the problem setup."
        )

    # create PETSc vectors matching K's layout (real and imaginary parts)
    vr, vi = K_aug.createVecs()

    eigenfrequencies = []
    eigenmodes = []

    # Rigid-body modes of a free plate come out as omega^2 ~ 0 with round-off of either sign; the round-off grows
    # with the mesh (100x100 on 1x1 m gave -1.4e-3). Treat them as zero relative to the largest computed eigenvalue,
    # keeping the old absolute 1e-3 as the lower bound so earlier results are unchanged.
    largest_omega_sq = max(abs(eps.getEigenvalue(i).real) for i in range(eigenmode_number))
    tolerance = max(1.0e-3, 1.0e-8 * largest_omega_sq)

    for i in range(eigenmode_number):
        eigval = eps.getEigenpair(i, vr, vi)  # fills vr, vi; returns eigenvalue
        omega_sq = eigval.real
        if -tolerance < omega_sq < tolerance:
            omega_sq = 0.0
        if omega_sq < 0.0:
            raise ValueError(f"omega_sq={omega_sq} < 0.0")
        freq_hz = np.sqrt(omega_sq) / (2 * np.pi)

        plate_part = vr.getArray()[:n_plate].real  # undamped EVP: eigenvectors are real; explicit cast
        q_r_values = (
            [vr.getArray()[n_plate + vamm.index].real for vamm in vamm_list]
            if vamm_list is not None else None
        )

        mode_function = fem.Function(function_space)
        mode_function.x.petsc_vec.setArray(plate_part.real)  # Revisit for damped eigenproblems!
        mode_function.x.scatter_forward()  # sync ghost values (matters in parallel)

        eigenfrequencies.append(freq_hz)
        eigenmodes.append((mode_function, q_r_values))

    return eigenfrequencies, eigenmodes
