import random

from utils.optuna_callback import (
    MultiCriteriaConvergenceDetector,
    make_convergence_detector,
)


def _legacy_single_objective(warmup):
    # The settings hifimizer.py constructed inline before the factory existed.
    return MultiCriteriaConvergenceDetector(
        directions=["maximize"], min_trials=warmup, stagnation_patience=12,
        min_improvement=0.01, threshold=0.01, patience=10,
        plateau_threshold=0.03, min_plateau_length=8, window_size=8,
        significance_level=0.05,
    )


def _legacy_multi_objective(warmup, directions):
    return MultiCriteriaConvergenceDetector(
        directions=directions, min_trials=warmup, stagnation_patience=10,
        min_improvement=1e-3, threshold=0.01, patience=8,
        plateau_threshold=1e-2, min_plateau_length=8, window_size=8,
        significance_level=0.05,
    )


def _verdicts(detector, values):
    return [detector.update(v, n) for n, v in enumerate(values, start=1)]


def _noisy_trace(seed, n=60):
    rng = random.Random(seed)
    return [rng.gauss(0.1, 0.05) for _ in range(n)]


def test_single_objective_factory_matches_legacy_settings():
    for seed in range(5):
        values = _noisy_trace(seed)
        assert _verdicts(make_convergence_detector(False, 5), values) == \
            _verdicts(_legacy_single_objective(5), values)


def test_multi_objective_factory_matches_legacy_settings():
    directions = ["maximize", "minimize", "maximize", "minimize"]
    for seed in range(5):
        values = [v * 3 for v in _noisy_trace(seed)]
        assert _verdicts(make_convergence_detector(True, 5, directions), values) == \
            _verdicts(_legacy_multi_objective(5, directions), values)


def test_multi_objective_factory_keeps_the_directions():
    d = ["maximize", "minimize"]
    assert make_convergence_detector(True, 5, d).directions is d


def test_warmup_past_the_budget_never_stops():
    flat = [0.0] * 40
    verdicts = _verdicts(make_convergence_detector(False, 41), flat)
    assert not any(converged for converged, _ in verdicts)
    # ...while the same trace does stop with the default warm-up.
    assert any(c for c, _ in _verdicts(make_convergence_detector(False, 5), flat))
