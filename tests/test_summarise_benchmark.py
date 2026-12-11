import itertools
import math
import random
import warnings

import numpy as np
import optuna
import pytest
from scipy import stats

import summarise_benchmark as sb
from utils.assembly_eval import AssemblyEvaluator
from utils.optuna_callback import make_convergence_detector
from utils.paths import RunPaths

optuna.logging.set_verbosity(optuna.logging.ERROR)
warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)


# ------------------------------------------------------------- pure helpers
def test_best_so_far_carries_forward_over_gaps_and_past_the_end():
    assert sb.best_so_far({0: 0.0, 2: 0.5, 3: 0.2}, 5) == [0, 0, 0.5, 0.5, 0.5, 0.5]
    assert sb.best_so_far({0: 0.0, 1: -1.0}, 2) == [0, 0, 0]


def test_guided_auc_ignores_the_shared_startup_trials():
    # trials 1..9 random, trial 10 the first modelled one
    curve = [0.0] * 10 + [1.0] * 11  # t = 0..20
    assert sb.guided_auc(curve, startup=10) == 1.0
    assert sb.guided_auc([0.0] * 11 + [1.0] * 10, startup=10) == pytest.approx(10 / 11)


def test_hypervolume_matches_optuna():
    from optuna._hypervolume import compute_hypervolume
    rng = np.random.default_rng(1)
    for dims in (2, 3, 4):
        pts = rng.normal(size=(25, dims))
        ref = np.full(dims, -2.0)
        ours = sb.hypervolume(pts.tolist(), ref.tolist())
        inside = pts[(pts > ref).all(axis=1)]
        theirs = compute_hypervolume(-inside, -ref)  # optuna minimises
        assert ours == pytest.approx(theirs, rel=1e-9)


def test_hypervolume_of_points_behind_the_reference_is_zero():
    assert sb.hypervolume([[-3, 5], [5, -3]], [-1, -1]) == 0.0


def test_pooled_seed_sd():
    sd, df = sb.pooled_seed_sd([[1, 2, 3], [10, 10, 10], [5]])
    assert df == 4
    assert sd == pytest.approx(math.sqrt(2 / 4))


@pytest.mark.parametrize("seed", range(6))
def test_wilcoxon_exact_matches_scipy(seed):
    rng = random.Random(seed)
    d = [rng.gauss(0.3, 1) for _ in range(8)]
    expected = stats.wilcoxon(d, method="exact").pvalue
    assert sb.wilcoxon_exact(d) == pytest.approx(expected)


def test_wilcoxon_floor_with_eight_samples():
    assert sb.wilcoxon_exact([1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx(2 / 256)


def test_holm():
    assert sb.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_ignores_nan():
    out = sb.holm([float("nan"), 0.04, 0.5])
    assert math.isnan(out[0]) and out[1:] == pytest.approx([0.08, 0.5])


def test_mean_ci_is_a_t_interval():
    d = [0.1, 0.3, -0.2, 0.4, 0.2, 0.0, 0.5, 0.1]
    lo, hi = sb.mean_ci(d)
    half = stats.t.ppf(0.975, 7) * np.std(d, ddof=1) / math.sqrt(8)
    assert (lo, hi) == pytest.approx((np.mean(d) - half, np.mean(d) + half))
    assert all(math.isnan(x) for x in sb.mean_ci([1.0]))


def test_wilcoxon_large_n_uses_the_approximation():
    d = list(range(1, 31))
    assert sb.wilcoxon_exact(d) < 1e-4


def test_replay_stop_matches_the_live_detector():
    rng = random.Random(4)
    scores = [0.0] + [rng.gauss(0.2, 0.05) for _ in range(40)]
    trials = [(n, s, False) for n, s in enumerate(scores)]
    # pruned trials replay the running best
    trials[7] = (7, None, False)
    trials[12] = (12, None, False)
    live, best = make_convergence_detector(False, 5), 0.0
    expected = None
    for n, s, _ in trials[1:]:
        best = max(best, s) if s is not None else best
        if live.update(s if s is not None else best, n)[0]:
            expected = n
            break
    assert expected is not None
    assert sb.replay_stop(trials, False, 5) == expected


def test_replay_stop_skips_metric_skip_trials():
    trials = [(0, 0.0, False)] + [(n, 0.1, n % 2 == 0) for n in range(1, 60)]
    flat = [(0, 0.0, False)] + [(n, 0.1, False) for n in range(1, 30)]
    stop_flat = sb.replay_stop(flat, False, 5)
    stop_skip = sb.replay_stop(trials, False, 5)
    assert stop_flat is not None and stop_skip is not None
    assert stop_skip > stop_flat  # half the trials never reach the detector


def test_replay_with_warmup_past_the_budget_never_stops():
    flat = [(0, 0.0, False)] + [(n, 0.0, False) for n in range(1, 41)]
    assert sb.replay_stop(flat, False, 41) is None


# --------------------------------------------------- synthetic benchmark tree
BASE_RAW = {"num_contigs": 400, "n50": 2.0e6, "length_diff": 3.0e6,
            "multi_copy": 30, "fragmented": 20, "missing": 40, "qv": 45.0,
            "kmer_completeness": 97.0, "single_copy": 900}


def _stored(raw):
    return {k: (v if k in AssemblyEvaluator.RAW_METRICS else math.log1p(v))
            for k, v in raw.items()}


def _trial_raw(rng, quality):
    """A trial's raw metrics; quality > 0 improves on the baseline."""
    f = 2 ** (quality + rng.gauss(0, 0.1))
    return {"num_contigs": BASE_RAW["num_contigs"] / f, "n50": BASE_RAW["n50"] * f,
            "length_diff": BASE_RAW["length_diff"] / f, "multi_copy": 30 / f,
            "fragmented": 20, "missing": 40 / f, "qv": 45.0 + 3 * quality,
            "kmer_completeness": 97.0, "single_copy": 900}


def _evaluator(tmp_path, baseline_stored):
    tmp_path.mkdir(parents=True, exist_ok=True)
    reads = tmp_path / "r.fq"
    reads.touch()
    ev = AssemblyEvaluator(known_genome_size=1, input_reads=reads,
                           paths=RunPaths(tmp_path / "ev").create(), trial_id=0)
    ev.save_baseline_metrics(baseline_stored)
    return ev


def _make_study(db, multi, sampler, quality_by_trial, seed, prune=(), tmp_path=None,
                attrs=None):
    rng = random.Random(seed)
    directions = ["maximize", "minimize", "maximize", "minimize"] if multi else ["maximize"]
    study = optuna.create_study(study_name="no-name", storage=f"sqlite:///{db}",
                                directions=directions)
    study.set_user_attr("sampler", sampler)
    for k, v in (attrs or {}).items():
        study.set_user_attr(k, v)
    base = _stored(BASE_RAW)
    ev = _evaluator(tmp_path, base)
    dist = {"x": optuna.distributions.FloatDistribution(0, 1)}
    for n, q in enumerate(quality_by_trial):
        params = {} if n == 0 else {"x": rng.random()}
        dists = {} if n == 0 else dist
        if n in prune:
            study.add_trial(optuna.trial.create_trial(
                state=optuna.trial.TrialState.PRUNED, params=params, distributions=dists))
            continue
        m = base if n == 0 else _stored(_trial_raw(rng, q))
        ua = dict(m)
        if multi:
            vals = [m["n50"], m["missing"], m["qv"], m["length_diff"]]
            ua["aggregate_score"] = (vals[0] - vals[1] + vals[2] - vals[3]) / 4
            kw = {"values": vals}
        else:
            ua["weighted_score"] = ev.calculate_weighted_sum(m)
            kw = {"value": ua["weighted_score"]}
        study.add_trial(optuna.trial.create_trial(
            params=params, distributions=dists, user_attrs=ua, **kw))
    return study


BUDGET = 20


@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "bench"
    arms = {"so-tpe": (False, "tpe", 0.08), "so-random": (False, "random", 0.02),
            "mo-tpe": (True, "tpe", 0.05)}
    for (arm, (multi, sampler, slope)), sample, seed in itertools.product(
            arms.items(), ["s1_x", "s2_x", "s3_x"], [17, 39, 7]):
        d = root / arm / f"seed_{seed}" / sample
        d.mkdir(parents=True)
        rng = random.Random(seed)
        qualities = [0.0] + [rng.uniform(-0.5, 0.5) for _ in range(10)] + [
            slope * (t - 10) + rng.gauss(0, 0.1) for t in range(11, BUDGET + 1)]
        _make_study(d / "optuna_study.db", multi, sampler, qualities, seed,
                    prune={3, 14}, tmp_path=tmp_path / f"{arm}{sample}{seed}")
    # a run that halted itself on a budget rule: kept, best carried forward
    d = root / "so-tpe" / "seed_98" / "s2_x"
    d.mkdir(parents=True)
    _make_study(d / "optuna_study.db", False, "tpe", [0.0, 0.3, 0.1, 0.2], 98,
                tmp_path=tmp_path / "halted",
                attrs={"halted_reason": "too many consecutive pruned trials"})
    # a run that stopped early: left out of the fixed-budget statistics
    d = root / "so-random" / "seed_99" / "s1_x"
    d.mkdir(parents=True)
    _make_study(d / "optuna_study.db", False, "random", [0.0] * 8, 99,
                tmp_path=tmp_path / "early", attrs={"converged": True})
    return root


def test_end_to_end(bench, tmp_path):
    out = tmp_path / "out"
    assert sb.main([str(bench), "-o", str(out), "--budget", str(BUDGET),
                    "--figures", "png"]) == 0
    for f in ("runs.csv", "curves.csv", "arm_summary.csv", "paired.csv", "noise.csv",
              "pareto_vs_composite.csv", "report.md", "figures/best_so_far.png",
              "figures/pareto_vs_composite.png"):
        assert (out / f).is_file(), f
    import csv
    runs = list(csv.DictReader(open(out / "runs.csv")))
    assert len(runs) == 29
    assert all(r["rescore_mismatches"] == "0" for r in runs)
    early = [r for r in runs if r["seed"] == "99"]
    assert early[0]["reached_budget"] == "False"
    arm = {r["arm"]: r for r in csv.DictReader(open(out / "arm_summary.csv"))}
    assert float(arm["so-tpe"]["auc_guided_mean"]) > float(arm["so-random"]["auc_guided_mean"])
    assert arm["so-random"]["runs_at_budget"] == "9"
    assert arm["so-tpe"]["auc_guided_seed_df"] == "7"
    assert arm["so-tpe"]["runs_at_budget"] == "10" and arm["so-tpe"]["halted"] == "1"
    paired = list(csv.DictReader(open(out / "paired.csv")))
    prim = [p for p in paired if p["primary"] == "True"]
    # 1 single-objective pair + mo-tpe vs so-tpe
    assert {(p["arm_a"], p["arm_b"]) for p in prim} == {
        ("so-random", "so-tpe"), ("mo-tpe", "so-tpe")}
    pvc = list(csv.DictReader(open(out / "pareto_vs_composite.csv")))
    assert len(pvc) == 9
    assert all(float(p["mo_best_any_trial"]) >= float(p["mo_as_shipped"]) for p in pvc)
    noise = list(csv.DictReader(open(out / "noise.csv")))
    assert all(float(n["baseline_max_abs_bits"]) == 0 for n in noise)
    report = (out / "report.md").read_text()
    assert "left out of the fixed-budget statistics" in report
    assert "its best is carried to the budget" in report


def test_arm_root_layout(bench, tmp_path):
    out = tmp_path / "out2"
    assert sb.main(["--arm-root", f"tpe={bench / 'so-tpe'}", "-o", str(out),
                    "--budget", str(BUDGET), "--figures", "png"]) == 0
    import csv
    runs = list(csv.DictReader(open(out / "runs.csv")))
    assert {r["arm"] for r in runs} == {"tpe"} and len(runs) == 10


def test_rescoring_matches_stored_score_and_baseline_is_zero(bench, tmp_path):
    study = sb.load_study(bench / "so-tpe" / "seed_17" / "s1_x" / "optuna_study.db", tmp_path)
    r = sb.Rescorer(study.trials[0].user_attrs, tmp_path)
    assert r.composite(study.trials[0].user_attrs) == 0.0
    for t in study.trials:
        if "weighted_score" in t.user_attrs:
            assert r.composite(t.user_attrs) == pytest.approx(t.user_attrs["weighted_score"])


def test_unreadable_studies_still_give_a_report(tmp_path):
    d = tmp_path / "bench" / "a" / "seed_1" / "s"
    d.mkdir(parents=True)
    (d / "optuna_study.db").write_text("not a database")
    out = tmp_path / "out"
    assert sb.main([str(tmp_path / "bench"), "-o", str(out), "--figures", "png"]) == 0
    assert "skipped" in (out / "report.md").read_text()


def test_pairs_use_only_seeds_both_arms_have():
    class A:  # minimal args
        pass
    rows = []
    for arm, vals in {"a": {1: 1.0, 2: 5.0}, "b": {1: 0.0}}.items():
        for seed, v in vals.items():
            rows.append({"arm": arm, "sample": "s", "seed": seed, "mode": "single",
                         "sampler": arm, "in_fixed_budget": True,
                         "auc_guided": v, "best_at_budget": v, "shipped_at_stop": v})
    out = sb.paired_comparisons(rows, A())
    auc = [p for p in out if p["metric"] == "auc_guided"][0]
    # seed 2 has no partner in arm b, so the difference is 1 - 0, not mean(1, 5) - 0
    assert abs(auc["mean_diff"]) == 1.0


def test_off_regime_trials_do_not_raise_the_running_best():
    base = [(0, 0.0, False, True)] + [(n, 0.1, False, True) for n in range(1, 8)]
    # a big off-regime score, then pruned trials that replay the running best
    trials = base + [(8, 9.0, False, False)] + [(n, None, False, True) for n in range(9, 40)]
    raised = base + [(8, 9.0, False, True)] + [(n, None, False, True) for n in range(9, 40)]
    assert sb.replay_stop(trials, False, 5) != sb.replay_stop(raised, False, 5)
