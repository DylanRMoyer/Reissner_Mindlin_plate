"""Uniform, in-phase transverse line force along one edge of the rectangular plate (alternative to the point
shaker). The load vector is the consistent one of the weak form,
    f_i = integral over the edge of p * phi_i^w ds,   p = total_force / edge length   (N/m),
assembled with a facet integral on the mixed (w, theta) space, so it lives in the same "parent" DOF numbering as the
point-load vectors of compliance_reward.build_point_load_matrix and shaker_force. Only the w rows are nonzero
(transverse force, no edge moment).

Use:
  compliance_reward.precompute_compliance(..., excitation_load_vector=build_line_load_vector(...))
  frequency_sweep.frequency_sweep_plate(..., rhs_builder=make_line_load_rhs_builder(load_vector))
"""
from dataclasses import dataclass

import numpy as np
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import assemble_vector
from petsc4py import PETSc

EDGES = ("x=0", "x=L", "y=0", "y=W")


@dataclass
class LineLoadParameters:
    """edge: one of EDGES (L = plate length along x, W = width along y). total_force: resultant in N, so the
    line density is total_force / edge length. Default edge x = 0 (on the free square plate with the symmetric
    10 x 10 site grid all four edges are equivalent up to relabeling the sites)."""
    edge: str = "x=0"
    total_force: float = 1.0


def edge_segment(plate_config, edge):
    """End points ((x0, y0), (x1, y1)) of the loaded edge, and its length."""
    length, width = plate_config.length, plate_config.width
    segments = {"x=0": ((0.0, 0.0), (0.0, width)), "x=L": ((length, 0.0), (length, width)),
                "y=0": ((0.0, 0.0), (length, 0.0)), "y=W": ((0.0, width), (length, width))}
    if edge not in segments:
        raise ValueError(f"unknown edge {edge!r}, choose one of {EDGES}")
    start, end = segments[edge]
    return start, end, float(np.hypot(end[0] - start[0], end[1] - start[1]))


def edge_marker(plate_config, edge, tolerance=1e-10):
    """Boolean function of the coordinate array x (3, n) that is True on the chosen edge."""
    length, width = plate_config.length, plate_config.width
    markers = {"x=0": lambda x: np.isclose(x[0], 0.0, atol=tolerance),
               "x=L": lambda x: np.isclose(x[0], length, atol=tolerance),
               "y=0": lambda x: np.isclose(x[1], 0.0, atol=tolerance),
               "y=W": lambda x: np.isclose(x[1], width, atol=tolerance)}
    if edge not in markers:
        raise ValueError(f"unknown edge {edge!r}, choose one of {EDGES}")
    return markers[edge]


def build_line_load_vector(domain, function_space, plate_config, line_load=LineLoadParameters()):
    """Consistent load vector (numpy, complex, parent numbering, length = number of plate DOFs) of the uniform line
    force. Facet integral with a facet tag on the chosen edge; the quadrature is exact for the Q2 basis (the
    integrand is a quadratic polynomial along each edge facet)."""
    _, _, edge_length = edge_segment(plate_config, line_load.edge)
    facet_dimension = domain.topology.dim - 1
    edge_facets = mesh.locate_entities_boundary(domain, facet_dimension, edge_marker(plate_config, line_load.edge))
    if len(edge_facets) == 0:
        raise RuntimeError(f"no boundary facets found on edge {line_load.edge}")
    edge_facets = np.sort(edge_facets).astype(np.int32)
    facet_tags = mesh.meshtags(domain, facet_dimension, edge_facets, np.full(len(edge_facets), 1, dtype=np.int32))
    edge_measure = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)

    test_function = ufl.TestFunction(function_space)
    test_deflection, _ = ufl.split(test_function)
    line_density = fem.Constant(domain, PETSc.ScalarType(line_load.total_force / edge_length))
    # inner() conjugates its second argument (the test function); line_density is real, so nothing changes
    linear_form = fem.form(ufl.inner(line_density, test_deflection) * edge_measure(1))
    load = assemble_vector(linear_form)
    load.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    number_of_plate_dofs = function_space.dofmap.index_map.size_local * function_space.dofmap.index_map_bs
    load_array = np.array(load.getArray()[:number_of_plate_dofs], dtype=complex)
    load.destroy()
    return load_array


def make_line_load_rhs_builder(load_vector):
    """rhs builder with the signature frequency_sweep expects, (K_plate, form, bcs) -> plate-sized PETSc vector.
    Free plate only (no lifting / boundary conditions applied), like the force-driven shaker case of main.py."""
    load_vector = np.asarray(load_vector)

    def line_load_rhs_builder(K_plate, form, bcs=None):
        if bcs:
            raise NotImplementedError("the line load is implemented for the free plate only")
        right_hand_side = K_plate.createVecRight()
        right_hand_side.zeroEntries()
        right_hand_side.setValues(np.arange(len(load_vector), dtype=PETSc.IntType), load_vector)
        right_hand_side.assemblyBegin()
        right_hand_side.assemblyEnd()
        return right_hand_side
    return line_load_rhs_builder
