"""Plain assert tests of band_conventions.py (no FE). Run: python test_band_conventions.py"""
import numpy as np

from band_conventions import (band_center_hz, band_edges_hz, band_index_of_frequency, covering_bands,
                              target_band_indices, complete_band_indices, guard_band_indices, geometric_grid,
                              band_weight_vector, band_weight_matrix, third_octave_edges, half_band_edges)


def test_centers_edges_and_index():
    assert np.isclose(band_center_hz(0), 1000.0) and np.isclose(band_center_hz(1), 1258.925, atol=1e-3)
    low, high = band_edges_hz(-3)
    assert np.isclose(low, 446.684, atol=1e-3) and np.isclose(band_edges_hz(7)[1], 5623.413, atol=1e-3)
    for n in range(-5, 9):
        low, high = band_edges_hz(n)
        assert band_index_of_frequency(low * (1 + 1e-9)) == n
        assert band_index_of_frequency(high * (1 - 1e-9)) == n
        assert band_index_of_frequency(float(band_center_hz(n))) == n
        assert np.isclose(band_edges_hz(n + 1)[0], high)          # bands tile the axis
    assert covering_bands(900.0, 1300.0) == [0, 1]


def test_target_bands():
    assert target_band_indices(1200.0) == [0, 1, 2]
    assert target_band_indices(2000.0) == [2, 3, 4]
    assert target_band_indices(3000.0) == [4, 5, 6]
    low, high = band_edges_hz(0)[0], band_edges_hz(2)[1]
    assert np.isclose(low, 891.251, atol=1e-3) and np.isclose(high, 1778.279, atol=1e-3)


def test_grid_and_guard_bands():
    grid = geometric_grid(band_edges_hz(-3)[0] / 1.05, band_edges_hz(7)[1] * 1.05)
    assert np.allclose(grid[1:] / grid[:-1], 1.004) and grid[-1] >= band_edges_hz(7)[1] * 1.05
    assert complete_band_indices(grid) == list(range(-3, 8))
    for tuning in (1200.0, 2000.0, 3000.0):
        guard = guard_band_indices(grid, tuning)
        assert len(guard) == 8 and not set(guard) & set(target_band_indices(tuning))
    exact_grid = geometric_grid(band_edges_hz(-3)[0], band_edges_hz(7)[1])
    assert len(exact_grid) == 636, len(exact_grid)
    # partial bands are dropped
    assert complete_band_indices(geometric_grid(500.0, 5000.0)) == list(range(-2, 7))
    points = [np.sum((grid > low) & (grid < high)) for low, high in third_octave_edges(range(-3, 8))]
    assert min(points) >= 57, points


def test_band_weights():
    grid = geometric_grid(400.0, 6000.0)
    edges = third_octave_edges(range(-3, 8))
    weights = band_weight_matrix(grid, edges)
    # exact for linear P: trapezoid and edge interpolation are both exact for linear functions
    linear = 3.0 + 0.002 * grid
    for (low, high), row in zip(edges, weights):
        exact = 3.0 * (high - low) + 0.001 * (high ** 2 - low ** 2)
        assert abs(row @ linear - exact) < 1e-10 * exact
    # bands share edges: the sum over all bands integrates the constant 1 to the total width exactly
    assert np.isclose(weights.sum(), edges[-1][1] - edges[0][0], rtol=1e-13)
    # edge exactly on a grid point
    on_grid = band_weight_vector(grid, grid[10], grid[40])
    assert np.isclose(on_grid @ np.ones_like(grid), grid[40] - grid[10], rtol=1e-13)
    assert np.count_nonzero(on_grid) == 31
    # halves reproduce the third-octave band energies exactly (same nodes plus the center node; linear P)
    halves = band_weight_matrix(grid, half_band_edges(range(-3, 8)))
    assert np.allclose((halves[0::2] + halves[1::2]) @ linear, weights @ linear, rtol=1e-12)
    # too few points raises
    try:
        band_weight_vector(grid[:20], grid[1], grid[8])
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    for test in (test_centers_edges_and_index, test_target_bands, test_grid_and_guard_bands, test_band_weights):
        test()
        print(f"{test.__name__}: ok")
