"""One-third-octave band conventions of the AP2 reward (Gap_Mechanisms.pdf, Section 5.3.1).

Base-10 bands (IEC 61260-1 / ISO 266): band n has the exact center f_m(n) = 1000 Hz * 10^(n/10) and the edges
f_m(n) * 10^(-1/20), f_m(n) * 10^(+1/20). Nominal labels (800, 1000, 1250 Hz, ...) are names only.

Band integrals use per-band trapezoid nodes [f_1] + [grid points strictly inside] + [f_2], with P(f_1), P(f_2)
linearly interpolated from the neighboring grid points. Because the interpolation is linear in P, the band energy is
a fixed linear functional of P on the grid: E(b) = sum_i W[b, i] P(f_i). band_weight_matrix returns W, so the band
energies of many drive points and layouts are one matrix product. Neighboring bands share their edge node, so
E(b1) + E(b2) equals the integral over b1 u b2 exactly."""
import math

import numpy as np

REFERENCE_FREQUENCY_HZ = 1000.0
BANDS_PER_DECADE = 10                    # one-third octave, base 10
DEFAULT_GUARD_RANGE = (-3, 7)            # 500 Hz ... 5000 Hz bands
GRID_RATIO = 1.004                       # 5 points per half-power width of a resonator with gamma_r = 0.02
MINIMUM_POINTS_PER_BAND = 10


def band_center_hz(band_index):
    return REFERENCE_FREQUENCY_HZ * 10.0 ** (np.asarray(band_index) / BANDS_PER_DECADE)


def band_edges_hz(band_index):
    """(f_1, f_2) of one-third-octave band n."""
    center = band_center_hz(band_index)
    return center * 10.0 ** (-1 / (2 * BANDS_PER_DECADE)), center * 10.0 ** (1 / (2 * BANDS_PER_DECADE))


def band_index_of_frequency(frequency_hz):
    """n(f) = floor(10 log10(f / 1000) + 1/2): the band with f_1 <= f < f_2."""
    return int(math.floor(BANDS_PER_DECADE * math.log10(frequency_hz / REFERENCE_FREQUENCY_HZ) + 0.5))


def covering_bands(frequency_low_hz, frequency_high_hz):
    return list(range(band_index_of_frequency(frequency_low_hz), band_index_of_frequency(frequency_high_hz) + 1))


def target_band_indices(resonator_frequency_hz):
    """T = {n(f_r) - 1, n(f_r), n(f_r) + 1}: one octave centered on the tuning."""
    center = band_index_of_frequency(resonator_frequency_hz)
    return [center - 1, center, center + 1]


def complete_band_indices(frequency_grid, band_range=DEFAULT_GUARD_RANGE):
    """Bands of band_range (inclusive) whose two edges both lie inside the grid."""
    return [n for n in range(band_range[0], band_range[1] + 1)
            if band_edges_hz(n)[0] >= frequency_grid[0] and band_edges_hz(n)[1] <= frequency_grid[-1]]


def guard_band_indices(frequency_grid, resonator_frequency_hz, band_range=DEFAULT_GUARD_RANGE):
    """G = all complete bands of band_range inside the grid, excluding T. Raises if fewer than one octave (three
    bands) below T is guarded."""
    target = target_band_indices(resonator_frequency_hz)
    guard = [n for n in complete_band_indices(frequency_grid, band_range) if n not in target]
    if sum(n < target[0] for n in guard) < 3:
        raise ValueError(f"less than one octave below T = {target} is guarded; extend the lower grid end")
    return guard


def geometric_grid(frequency_low_hz, frequency_high_hz, ratio=GRID_RATIO):
    """f_{i+1} = ratio * f_i from frequency_low_hz to at least frequency_high_hz."""
    steps = int(math.ceil(math.log(frequency_high_hz / frequency_low_hz) / math.log(ratio) - 1e-12))
    return frequency_low_hz * ratio ** np.arange(steps + 1)


def band_weight_vector(frequency_grid, edge_low_hz, edge_high_hz, minimum_points=MINIMUM_POINTS_PER_BAND):
    """Weights W (n_f,) with sum_i W_i P(f_i) = per-band trapezoid of P over [edge_low_hz, edge_high_hz]
    (nodes: interpolated lower edge, grid points strictly inside, interpolated upper edge)."""
    grid = np.asarray(frequency_grid, dtype=float)
    if edge_low_hz < grid[0] or edge_high_hz > grid[-1]:
        raise ValueError(f"band {edge_low_hz:.2f}-{edge_high_hz:.2f} Hz is not inside the grid "
                         f"{grid[0]:.2f}-{grid[-1]:.2f} Hz")
    inside = np.flatnonzero((grid > edge_low_hz) & (grid < edge_high_hz))
    if len(inside) < minimum_points:
        raise ValueError(f"band {edge_low_hz:.2f}-{edge_high_hz:.2f} Hz has {len(inside)} grid points "
                         f"(< {minimum_points})")
    nodes = np.concatenate([[edge_low_hz], grid[inside], [edge_high_hz]])
    node_weights = np.empty(len(nodes))
    node_weights[0] = (nodes[1] - nodes[0]) / 2
    node_weights[-1] = (nodes[-1] - nodes[-2]) / 2
    node_weights[1:-1] = (nodes[2:] - nodes[:-2]) / 2
    weights = np.zeros(len(grid))
    weights[inside] += node_weights[1:-1]
    for edge, node_weight in ((edge_low_hz, node_weights[0]), (edge_high_hz, node_weights[-1])):
        right = int(np.searchsorted(grid, edge, side="left"))       # grid[right - 1] < edge <= grid[right]
        if grid[right] == edge:
            weights[right] += node_weight
            continue
        left = right - 1
        fraction = (edge - grid[left]) / (grid[right] - grid[left])
        weights[left] += node_weight * (1 - fraction)
        weights[right] += node_weight * fraction
    return weights


def band_weight_matrix(frequency_grid, band_edges, minimum_points=MINIMUM_POINTS_PER_BAND):
    """(n_bands, n_f) matrix, one band_weight_vector per (f_1, f_2) in band_edges."""
    return np.array([band_weight_vector(frequency_grid, low, high, minimum_points) for low, high in band_edges])


def third_octave_edges(band_indices, edge_scale=1.0):
    """Edges of the given one-third-octave bands; edge_scale multiplies both edges (robustness check +-5 %)."""
    return [tuple(edge_scale * np.asarray(band_edges_hz(n))) for n in band_indices]


def half_band_edges(band_indices):
    """Each one-third-octave band split at its geometric center into two halves (one-sixth octave wide), so the
    halves cover exactly the same range as the third-octave bands (robustness check of the hinge)."""
    edges = []
    for n in band_indices:
        low, high = band_edges_hz(n)
        center = float(band_center_hz(n))
        edges.extend([(low, center), (center, high)])
    return edges
