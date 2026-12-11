"""
The GP and TPE samplers must hand over from random startup to their model at
the same trial, so that a GP-vs-TPE comparison measures the model and not a
difference in how many random trials each was given.
"""
import warnings

import optuna
import pytest

from utils.samplers import BaselineAwareGPSampler, build_sampler

optuna.logging.set_verbosity(optuna.logging.ERROR)
warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)


def _objective(prune_every=0):
    """Trial 0 samples nothing (hifiasm defaults); later trials sample 3 params."""
    def objective(trial):
        if trial.number == 0:
            return 0.0
        x = trial.suggest_float("x", 0.0, 1.0)
        y = trial.suggest_int("y", 1, 50)
        z = trial.suggest_float("z", 0.1, 10.0, log=True)
        if prune_every and trial.number % prune_every == 0:
            raise optuna.TrialPruned()
        return -((x - 0.3) ** 2) - ((y - 20) / 50) ** 2 + 0.01 * z
    return objective


def _run(sampler, n_trials, prune_every=0):
    """Run a study, recording which trials the sampler's model proposed."""
    guided = {}
    inner = sampler.sample_relative

    def spy(study, trial, search_space):
        out = inner(study, trial, search_space)
        guided[trial.number] = bool(out)
        return out

    sampler.sample_relative = spy
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(_objective(prune_every), n_trials=n_trials)
    first_guided = min((n for n, g in guided.items() if g), default=None)
    return study, first_guided


@pytest.mark.parametrize("prune_every", [0, 3])
def test_gp_hands_over_to_its_model_at_the_same_trial_as_tpe(prune_every):
    _, tpe_first = _run(build_sampler("tpe", False, 7), 14, prune_every)
    _, gp_first = _run(build_sampler("gp", False, 7), 14, prune_every)
    assert tpe_first == 10
    assert gp_first == tpe_first


@pytest.mark.parametrize("prune_every", [0, 3])
def test_startup_trials_are_identical_across_samplers_for_one_seed(prune_every):
    studies = {
        name: _run(build_sampler(name, False, 39), 10, prune_every)[0]
        for name in ("tpe", "gp", "random")
    }
    params = {
        name: [t.params for t in s.trials] for name, s in studies.items()
    }
    assert params["tpe"] == params["gp"] == params["random"]


def test_gp_trial_10_is_modelled_not_random_under_pruning():
    # Before harmonisation GP was still random at trial 10 when trials had
    # been pruned; now it proposes from its model there, like TPE.
    gp = _run(build_sampler("gp", False, 39), 11, prune_every=3)[0]
    rnd = _run(build_sampler("random", False, 39), 11, prune_every=3)[0]
    assert gp.trials[10].params != rnd.trials[10].params


def test_gp_startup_length_is_configurable():
    _, first = _run(BaselineAwareGPSampler(seed=1, n_startup_trials=5), 8)
    assert first == 5


def test_gp_model_still_ignores_the_parameter_free_baseline():
    # Once guided, every GP proposal must cover the full search space; an
    # empty intersection space (from trial 0) would make it sample nothing.
    study, first = _run(build_sampler("gp", False, 3), 13)
    assert first == 10
    assert all(set(t.params) == {"x", "y", "z"} for t in study.trials[1:])
