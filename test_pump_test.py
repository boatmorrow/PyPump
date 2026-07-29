import numpy as np

from pump_test import (
    neuman1972_unconfined,
    neuman1972_unconfined_heuristic,
    neuman1972_well_function,
    theis,
)


def test_neuman1972_well_function_returns_finite_positive_value():
    value = neuman1972_well_function(ts=10.0, sigma=0.1, eta=1.0, bessel_roots=24)

    assert np.isfinite(value)
    assert value > 0


def test_neuman1972_unconfined_returns_expected_shape_and_sign():
    t = np.array([100.0, 1e3, 1e6])
    s = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, bessel_roots=24)

    assert s.shape == t.shape
    assert np.all(np.isfinite(s))
    assert np.all(s > 0)


def test_neuman1972_late_time_approaches_specific_yield_theis():
    t = 1e6
    s = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, bessel_roots=24)
    s_late = theis(S=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t)

    assert abs(s - s_late) / s_late < 0.05


def test_neuman1972_point_bottom_early_time_matches_elastic_theis():
    t = 1.0
    s = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, z=0.0, bessel_roots=48)
    s_early = theis(S=1e-4, T=1e-3, r=10.0, Q=1e-3, t=t)

    assert abs(s - s_early) / s_early < 0.15


def test_neuman1972_parallel_matches_serial():
    t = np.array([10.0, 100.0])
    serial = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, z=0.0, bessel_roots=12)
    parallel = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, z=0.0, bessel_roots=12, workers=2)

    np.testing.assert_allclose(parallel, serial)


def test_neuman1972_heuristic_returns_expected_shape_and_sign():
    t = np.array([10.0, 1e3, 1e6])
    s = neuman1972_unconfined_heuristic(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0)

    assert s.shape == t.shape
    assert np.all(np.isfinite(s))
    assert np.all(s > 0)


def test_neuman1972_heuristic_late_time_approaches_specific_yield_theis():
    t = 1e6
    s = neuman1972_unconfined_heuristic(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0)
    s_late = theis(S=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t)

    assert abs(s - s_late) / s_late < 0.02


def test_neuman1972_heuristic_approximates_exact_transition():
    t = np.logspace(0, 6, num=8)
    exact = neuman1972_unconfined(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0, z=0.0, bessel_roots=18)
    heuristic = neuman1972_unconfined_heuristic(S=1e-4, Sy=1e-3, T=1e-3, r=10.0, Q=1e-3, t=t, b=10.0)
    active = exact > 1e-5

    assert np.max(np.abs((heuristic[active] - exact[active])/exact[active])) < 0.25
