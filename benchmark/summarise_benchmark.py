#!/usr/bin/env python3
"""
Summarise a hifimizer sampler benchmark: samplers x samples x seeds, and the
multi-objective (Pareto) mode against the single composite score.

    python benchmark/summarise_benchmark.py BENCH_ROOT -o BENCH_ROOT/summary
    python benchmark/summarise_benchmark.py \\
        --arm-root so-tpe=/data/seed_tests \\
        --arm-root so-random=/data/random_sampler_tests -o summary

A run is ``<root>/<arm>/seed_<N>/<sample>/optuna_study.db`` (the layout
run_benchmark.sh writes), or ``<dir>/seed_<N>/<sample>/optuna_study.db`` for
a directory given with ``--arm-root ARM=DIR`` (the layout of the older
run_seed_tests.sh). The same <sample> name in different arms must be the same
reads and options: that is what makes the arms comparable.

One yardstick for every run
---------------------------
Every completed trial of every study -- multi-objective ones included, which
store no composite score of their own -- is rescored with hifimizer's own
AssemblyEvaluator: the weighted mean of capped log2 fold changes ("bits")
against that study's trial 0, with the default weights (or ``--weights``).
For single-objective studies the rescored value is checked against the stored
weighted_score. Trial 0 scores 0 by construction, so best-so-far starts at 0:
a run that finds nothing better hands back plain hifiasm.

What is reported
----------------
Primary endpoint, fixed before looking at any data: the area under the
best-so-far curve over the model-guided trials, mean of b(t) for t = S..N
(S = --startup, 10: trials 1..S-1 are the random startup every sampler shares
with the same seed, so they carry no information about the samplers; trial S
is the first one a model proposes), together with
b(N), the best score at the budget.

* runs.csv      one row per run: b(N), AUC, replayed stop trial, b(stop),
                prune and metric-skip counts, whether it reached the budget.
* curves.csv    b(t) per run and trial.
* arm_summary.csv   per arm: mean over samples of the seed means, and the
                pooled within-sample seed SD (with its degrees of freedom).
* paired.csv    arm pairs, paired by sample (seed means): mean and median
                difference, t-based 95% CI over samples, exact Wilcoxon p,
                Holm-adjusted within the primary family.
* noise.csv     trial 0 of every run of a sample is the same assembly
                (hifiasm defaults on the same reads); their spread, scored
                against one another, is the evaluation noise floor in bits.
* pareto_vs_composite.csv   per sample x seed: the single-objective best
                against the multi-objective study scored on the composite --
                the trial MO mode hands back (as shipped) and the best of any
                of its trials -- plus hypervolume of both studies' trials in
                the Pareto objectives' bits.
* report.md and figures/.

As-shipped stopping is recovered, not run: proposals before a stop do not
depend on the convergence detector, so the prefix of a fixed-budget trace up
to where the detector would have fired *is* the early-stopped run. The
detector is replayed with hifimizer's own settings (make_convergence_detector)
on the scores the run fed it, with ``--replay-warmup`` (hifimizer's default 5).
"""
import argparse
import itertools
import json
import logging
import math
import random
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

import os  # noqa: E402

# hifimizer's own scoring code: from $HIFIMIZER_SRC, the checkout this script
# sits in, or the container's copy, whichever is found first.
for _src in (os.environ.get("HIFIMIZER_SRC"),
             Path(__file__).resolve().parents[1] / "src", "/opt/project/src"):
    if _src and (Path(_src) / "utils" / "assembly_eval.py").is_file():
        if str(_src) not in sys.path:
            sys.path.insert(0, str(_src))
        break

import optuna  # noqa: E402

from utils.assembly_eval import AssemblyEvaluator  # noqa: E402
from utils.objective import PARETO_OBJECTIVES, HIC_PARETO_OBJECTIVE  # noqa: E402
from utils.optuna_callback import make_convergence_detector  # noqa: E402
from utils.paths import RunPaths  # noqa: E402

COMPLETE = optuna.trial.TrialState.COMPLETE
PRUNED = optuna.trial.TrialState.PRUNED
SEED_DIR = re.compile(r"^seed_(-?\d+)$")


# ------------------------------------------------------------------ discovery
def discover_runs(roots=(), arm_roots=()):
    """
    Find every study. Returns a list of dicts with arm, seed, sample, db.

    ``roots``: directories laid out <arm>/seed_<N>/<sample>/optuna_study.db.
    ``arm_roots``: (arm, dir) pairs laid out seed_<N>/<sample>/optuna_study.db.
    """
    found = []

    def scan(arm, arm_dir):
        if not Path(arm_dir).is_dir():
            raise FileNotFoundError(f"{arm_dir}: not a directory")
        for seed_dir in sorted(Path(arm_dir).iterdir()):
            m = SEED_DIR.match(seed_dir.name)
            if not (m and seed_dir.is_dir()):
                continue
            for sample_dir in sorted(seed_dir.iterdir()):
                db = sample_dir / "optuna_study.db"
                if db.is_file():
                    found.append(
                        {"arm": arm, "seed": int(m.group(1)),
                         "sample": sample_dir.name, "db": db}
                    )

    for root in roots:
        if not Path(root).is_dir():
            raise FileNotFoundError(f"{root}: not a directory")
        for arm_dir in sorted(Path(root).iterdir()):
            if arm_dir.is_dir() and not SEED_DIR.match(arm_dir.name):
                scan(arm_dir.name, arm_dir)
    for arm, d in arm_roots:
        scan(arm, d)
    return found


def load_study(db, workdir):
    """Load a study from a copy of its database, never the live file."""
    copy = Path(workdir) / f"{abs(hash(str(db)))}.db"
    shutil.copyfile(db, copy)
    storage = f"sqlite:///{copy}"
    names = optuna.get_all_study_names(storage)
    if not names:
        raise ValueError(f"{db}: no study in the database")
    return optuna.load_study(study_name=names[0], storage=storage)


# ------------------------------------------------------------------- scoring
class Rescorer:
    """hifimizer's composite score, against one study's trial 0."""

    def __init__(self, baseline_attrs, workdir, weights_file=None, bits_cap=None):
        self.n_haplotypes = 2 if any(
            k.endswith("_hap1") for k in baseline_attrs
        ) else 1
        paths = RunPaths(Path(workdir) / "rescore").create()
        reads = Path(workdir) / "no_reads.fq"
        reads.touch()
        kwargs = {}
        if bits_cap is not None:
            kwargs["bits_cap"] = bits_cap
        self.evaluator = AssemblyEvaluator(
            known_genome_size=1, input_reads=reads, paths=paths, trial_id=0,
            n_haplotypes=self.n_haplotypes, weights_file=weights_file, **kwargs,
        )
        self.metric_names = set(self.evaluator.weights) | set(PARETO_OBJECTIVES) | {
            HIC_PARETO_OBJECTIVE
        } | {f"{m}_hap{i}" for m in AssemblyEvaluator.HAPLOTYPE_SPLIT_METRICS
             for i in (1, 2)}
        self.evaluator.save_baseline_metrics(self.metrics(baseline_attrs))

    def metrics(self, attrs):
        out = {}
        for k in self.metric_names:
            v = attrs.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                out[k] = float(v)
        return out

    def composite(self, attrs):
        return float(self.evaluator.calculate_weighted_sum(self.metrics(attrs)))

    def objective_bits(self, attrs, objectives):
        """Capped bits of each Pareto objective, positive = better; None if any is missing."""
        m = self.metrics(attrs)
        if any(o not in m for o in objectives):
            return None
        return [self.evaluator.scored_value(o, m[o]) for o in objectives]


# ------------------------------------------------------------------ traces
def best_so_far(scores, budget):
    """
    b(t) for t = 0..budget from {trial_number: score}. Trial 0 must be in it.
    Trials with no score (pruned, failed, skipped) carry the best forward,
    and so does every t past the end of a run that stopped early.
    """
    out, best = [], float("-inf")
    for t in range(budget + 1):
        s = scores.get(t)
        if s is not None and s > best:
            best = s
        out.append(best)
    return out


def guided_auc(curve, startup):
    """
    Mean of b(t) over the model-guided trials t = startup..N. Both TPE and
    the GP switch to their model once ``startup`` trials have finished, trial
    0 included, so trials 1..startup-1 are random and trial ``startup`` is the
    first modelled one.
    """
    tail = curve[startup:]
    return float(np.mean(tail)) if tail else float("nan")


def replay_stop(trials, multi_objective, warmup, directions=None):
    """
    The trial at which hifimizer's convergence detector would have stopped
    this run, or None. ``trials``: [(number, stored_score_or_None,
    metric_skip)] for every trial after 0, in order; trial 0's stored score
    seeds the running best (best_tracker_callback sees trial 0, the detector
    does not). Pruned and failed trials replay the running best, as
    convergence_callback does. An optional fourth element False marks a trial
    scored on a different metric set: the detector still sees its score, but
    it does not update the running best (best_tracker_callback skips it).
    """
    detector = make_convergence_detector(multi_objective, warmup, directions)
    running = None
    for number, score, skip, *rest in trials:
        in_regime = rest[0] if rest else True
        if number == 0:
            running = score
            continue
        if skip:
            continue
        if score is not None:
            if in_regime:
                running = score if running is None else max(running, score)
            value = score
        else:
            if running is None:
                continue
            value = running
        converged, _ = detector.update(value, number)
        if converged:
            return number
    return None


# ---------------------------------------------------------------- hypervolume
def hypervolume(points, ref):
    """
    Exact hypervolume dominated by ``points`` (maximisation) above ``ref``.
    Points not strictly better than ``ref`` on every axis add nothing.
    Slicing algorithm; fine for the ~100 points in 4-5 dimensions here.
    """
    pts = [tuple(p) for p in points if all(a > r for a, r in zip(p, ref))]
    if not pts:
        return 0.0
    return _hv(list(set(pts)), tuple(ref))


def _hv(pts, ref):
    if len(ref) == 1:
        return max(p[0] for p in pts) - ref[0]
    pts = sorted(pts, key=lambda p: -p[-1])
    vol = 0.0
    for i, p in enumerate(pts):
        lower = pts[i + 1][-1] if i + 1 < len(pts) else ref[-1]
        height = p[-1] - lower
        if height > 0:
            vol += height * _hv([q[:-1] for q in pts[: i + 1]], ref[:-1])
    return vol


# ---------------------------------------------------------------- statistics
def pooled_seed_sd(groups):
    """
    Within-sample SD across seeds, pooled over samples: sqrt(sum of squared
    deviations from each sample's mean / sum(n_s - 1)). Returns (sd, df).
    """
    ss, df = 0.0, 0
    for values in groups:
        v = [x for x in values if np.isfinite(x)]
        if len(v) > 1:
            ss += float(np.sum((np.asarray(v) - np.mean(v)) ** 2))
            df += len(v) - 1
    return (math.sqrt(ss / df) if df else float("nan")), df


def wilcoxon_exact(diffs):
    """
    Two-sided exact Wilcoxon signed-rank p (zeros dropped, Pratt-free; ties
    get mid-ranks and the exact null is enumerated over sign flips).
    """
    d = [x for x in diffs if x != 0 and np.isfinite(x)]
    n = len(d)
    if n == 0:
        return 1.0
    if n > 20:  # enumeration is 2^n; the normal approximation is fine here
        from scipy import stats
        return float(stats.wilcoxon(d, zero_method="wilcox", method="approx").pvalue)
    ranks = _midranks([abs(x) for x in d])
    observed = sum(r for r, x in zip(ranks, d) if x > 0)
    total = sum(ranks)
    centre = total / 2
    extreme = abs(observed - centre) - 1e-9
    hits = 0
    for signs in itertools.product((0, 1), repeat=n):
        w = sum(r for r, s in zip(ranks, signs) if s)
        if abs(w - centre) >= extreme:
            hits += 1
    return hits / 2 ** n


def _midranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def mean_ci(diffs):
    """
    95% t-interval of the mean difference over samples. (A percentile
    bootstrap covers only ~89% at n = 8; the t-interval is closer to nominal.)
    """
    from scipy import stats
    d = [x for x in diffs if np.isfinite(x)]
    if len(d) < 2:
        return float("nan"), float("nan")
    m = float(np.mean(d))
    half = float(stats.t.ppf(0.975, len(d) - 1) * np.std(d, ddof=1) / math.sqrt(len(d)))
    return m - half, m + half


def holm(pvalues):
    """Holm-adjusted p over the finite p-values; NaN stays NaN and is not counted."""
    finite = [i for i, p in enumerate(pvalues) if np.isfinite(p)]
    order = sorted(finite, key=lambda i: pvalues[i])
    adjusted, running = [float("nan")] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# ------------------------------------------------------------------ analysis
def analyse_run(run, study, args, workdir):
    trials = sorted(study.get_trials(deepcopy=False), key=lambda t: t.number)
    if not trials or trials[0].number != 0 or trials[0].state != COMPLETE:
        raise ValueError("trial 0 (the baseline) did not complete")
    multi = len(study.directions) > 1
    rescorer = Rescorer(
        trials[0].user_attrs, workdir, args.weights, args.bits_cap
    )
    stored_key = "aggregate_score" if multi else "weighted_score"

    # Only trials scored on trial 0's metric set compete, as in hifimizer's
    # find_best_trial; within a fresh run that is every trial after trial 0.
    regime = trials[0].user_attrs.get("metric_regime")
    scores, stored, mismatches, off_regime = {}, [], 0, 0
    for t in trials:
        if t.number > args.budget:
            break
        skip = bool(t.user_attrs.get("metric_skip"))
        s_stored = t.user_attrs.get(stored_key)
        s_stored = float(s_stored) if isinstance(s_stored, (int, float)) else None
        in_regime = regime is None or t.user_attrs.get("metric_regime", regime) == regime
        stored.append((t.number, s_stored if t.state == COMPLETE else None, skip,
                       in_regime))
        if t.state != COMPLETE or skip:
            continue
        if not in_regime:
            off_regime += 1
            continue
        s = rescorer.composite(t.user_attrs)
        scores[t.number] = s
        if not multi and s_stored is not None and abs(s - s_stored) > 1e-6:
            mismatches += 1

    curve = best_so_far(scores, args.budget)
    finished = [t.number for t in trials if t.state.is_finished()]
    last = max(finished)
    stop = replay_stop(
        stored, multi, args.replay_warmup,
        directions=[d.name.lower() for d in study.directions] if multi else None,
    )
    stop_at = stop if stop is not None else min(last, args.budget)

    # What the run hands back: SO -> its best composite; MO -> the trial with
    # the highest aggregate_score (hifimizer's choice), scored on the composite.
    def shipped(upto):
        if not multi:
            return curve[min(upto, args.budget)]
        cands = [(s, n) for n, s, skip, _ in stored if s is not None and not skip
                 and n <= upto and n in scores]
        if not cands:
            return 0.0
        # highest score, first trial on a tie (find_best_trial keeps the first)
        return scores[max(cands, key=lambda c: (c[0], -c[1]))[1]]

    objectives = list(PARETO_OBJECTIVES)
    if HIC_PARETO_OBJECTIVE in trials[0].user_attrs:
        objectives.append(HIC_PARETO_OBJECTIVE)
    points = []
    for t in trials:
        if t.state == COMPLETE and 0 < t.number <= args.budget and t.number in scores:
            b = rescorer.objective_bits(t.user_attrs, objectives)
            if b is not None:
                points.append(b)
    hv = hypervolume(points, [-args.hv_ref_bits] * len(objectives))

    n_param = [t for t in trials
               if 0 < t.number <= args.budget and t.state.is_finished()]
    row = {
        "arm": run["arm"], "sample": run["sample"], "seed": run["seed"],
        "mode": "multi" if multi else "single",
        "sampler": study.user_attrs.get("sampler", ""),
        "trials": len(n_param),
        "reached_budget": last >= args.budget,
        "halted_reason": study.user_attrs.get("halted_reason") or "",
        # In the fixed-budget statistics: the run used its budget, or stopped
        # itself on a budget rule (too many pruned / skipped trials), which is
        # what that run delivered and must not be dropped. Left out: runs that
        # converged (early stopping was on) or have not finished.
        "in_fixed_budget": last >= args.budget
        or bool(study.user_attrs.get("halted_reason")),
        "converged_attr": bool(study.user_attrs.get("converged")),
        "pruned": sum(t.state == PRUNED for t in n_param),
        "metric_skips": sum(bool(t.user_attrs.get("metric_skip")) for t in n_param),
        "best_at_budget": curve[-1],
        "auc_guided": guided_auc(curve, args.startup),
        "best_any_trial": curve[-1],
        "shipped_at_budget": shipped(args.budget),
        "replayed_stop": stop if stop is not None else "",
        "shipped_at_stop": shipped(stop_at),
        "hypervolume": hv,
        "objectives": ",".join(objectives),
        "rescore_mismatches": mismatches,
        "off_regime_trials": off_regime,
        "baseline_attrs": rescorer.metrics(trials[0].user_attrs),
        "db": str(run["db"]),
    }
    return row, curve


def noise_floor(rows, workdir, args):
    """Score every run's trial 0 against every other run's trial 0, per sample."""
    out = []
    by_sample = {}
    for r in rows:
        by_sample.setdefault(r["sample"], []).append(r)
    for sample, rs in sorted(by_sample.items()):
        # With Hi-C, --seed also picks the Hi-C subsample, so only runs with
        # the same seed share a trial 0.
        hic = HIC_PARETO_OBJECTIVE in rs[0]["baseline_attrs"]
        groups = {}
        for r in rs:
            groups.setdefault(r["seed"] if hic else None, []).append(r)
        vals = []
        try:
            for key, g in groups.items():
                if len(g) < 2:
                    continue
                ref = Rescorer(g[0]["baseline_attrs"],
                               Path(workdir) / f"noise_{sample}_{key}",
                               args.weights, args.bits_cap)
                vals += [0.0] + [ref.composite(r["baseline_attrs"]) for r in g[1:]]
        except Exception as e:
            logging.warning(f"{sample}: no re-run noise estimate ({e})")
            continue
        if len(vals) < 2:
            continue
        out.append({
            "sample": sample, "runs": len(rs),
            "within_seed_only": hic,
            "baseline_sd_bits": float(np.std(vals, ddof=1)),
            "baseline_max_abs_bits": float(max(abs(v) for v in vals)),
        })
    return out


def seed_means(rows, metric):
    """{arm: {sample: mean over seeds}} over runs that reached the budget."""
    acc = {}
    for r in rows:
        if r["in_fixed_budget"] and np.isfinite(r[metric]):
            acc.setdefault(r["arm"], {}).setdefault(r["sample"], []).append(r[metric])
    return {a: {s: float(np.mean(v)) for s, v in d.items()} for a, d in acc.items()}


def arm_summary(rows):
    out = []
    arms = sorted({r["arm"] for r in rows})
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        full = [r for r in rs if r["in_fixed_budget"]]
        row = {"arm": arm, "runs": len(rs), "runs_at_budget": len(full),
               "halted": sum(bool(r["halted_reason"]) for r in rs),
               "samples": len({r["sample"] for r in full})}
        for metric in ("auc_guided", "best_at_budget", "shipped_at_stop"):
            means = seed_means(full, metric).get(arm, {})
            row[f"{metric}_mean"] = float(np.mean(list(means.values()))) if means else float("nan")
            groups = {}
            for r in full:
                groups.setdefault(r["sample"], []).append(r[metric])
            sd, df = pooled_seed_sd(groups.values())
            row[f"{metric}_seed_sd"] = sd
            row[f"{metric}_seed_df"] = df
        stops = [r["replayed_stop"] for r in rs if r["replayed_stop"] != ""]
        row["stopped_runs"] = len(stops)
        row["median_stop"] = float(np.median(stops)) if stops else float("nan")
        n = sum(r["trials"] for r in rs)
        row["prune_rate"] = sum(r["pruned"] for r in rs) / n if n else float("nan")
        out.append(row)
    return out


def primary_pairs(arms, rows):
    """The single-objective sampler pairs plus each multi-vs-single pair of one sampler."""
    mode = {r["arm"]: (r["mode"], r["sampler"]) for r in rows}
    so = sorted(a for a in arms if mode[a][0] == "single")
    pairs = list(itertools.combinations(so, 2))
    for a in sorted(arms):
        if mode[a][0] == "multi":
            for b in so:
                if mode[a][1] and mode[b][1] == mode[a][1]:
                    pairs.append((a, b))
    return pairs


def paired_comparisons(rows, args):
    arms = sorted({r["arm"] for r in rows})
    primary = primary_pairs(arms, rows)
    out = []
    for metric in ("auc_guided", "best_at_budget", "shipped_at_stop"):
        value = {(r["arm"], r["sample"], r["seed"]): r[metric] for r in rows
                 if r["in_fixed_budget"] and np.isfinite(r[metric])}
        for a, b in itertools.combinations(arms, 2):
            pair = (a, b) if (a, b) in primary else (b, a)
            a, b = pair
            # Paired by seed, not only by sample: one arm's missing seed must
            # not leave the other arm averaging over a different set.
            per_sample = {}
            for (arm, sample, seed), v in value.items():
                if arm == a and (b, sample, seed) in value:
                    per_sample.setdefault(sample, []).append(v - value[(b, sample, seed)])
            common = sorted(per_sample)
            diffs = [float(np.mean(per_sample[s])) for s in common]
            lo, hi = mean_ci(diffs)
            out.append({
                "metric": metric, "arm_a": a, "arm_b": b, "samples": len(common),
                "mean_diff": float(np.mean(diffs)) if diffs else float("nan"),
                "median_diff": float(np.median(diffs)) if diffs else float("nan"),
                "ci95_low": lo, "ci95_high": hi,
                "a_better_in": sum(d > 0 for d in diffs),
                "wilcoxon_p": wilcoxon_exact(diffs) if diffs else float("nan"),
                "primary": metric == "auc_guided" and pair in primary,
            })
    prim = [r for r in out if r["primary"]]
    for r, p in zip(prim, holm([r["wilcoxon_p"] for r in prim])):
        r["holm_p"] = p
    for r in out:
        r.setdefault("holm_p", "")
    return out


def pareto_vs_composite(rows):
    """Pair each multi-objective run with the single-objective run of the same sampler, sample and seed."""
    index = {(r["arm"], r["sample"], r["seed"]): r for r in rows}
    mode = {r["arm"]: (r["mode"], r["sampler"]) for r in rows}
    out = []
    for r in rows:
        if r["mode"] != "multi":
            continue
        for arm, (m, sampler) in sorted(mode.items()):
            so = index.get((arm, r["sample"], r["seed"]))
            if m != "single" or not sampler or sampler != r["sampler"] or so is None:
                continue
            out.append({
                "sample": r["sample"], "seed": r["seed"],
                "mo_arm": r["arm"], "so_arm": arm,
                "so_best": so["best_at_budget"],
                "mo_best_any_trial": r["best_any_trial"],
                "mo_as_shipped": r["shipped_at_budget"],
                "best_any_diff": r["best_any_trial"] - so["best_at_budget"],
                "shipped_diff": r["shipped_at_budget"] - so["best_at_budget"],
                "so_hypervolume": so["hypervolume"],
                "mo_hypervolume": r["hypervolume"],
                "both_at_budget": r["in_fixed_budget"] and so["in_fixed_budget"],
            })
    return out


# ------------------------------------------------------------------- output
def write_csv(path, rows, columns=None):
    import csv
    if not rows:
        Path(path).write_text("")
        return
    columns = columns or [k for k in rows[0] if k != "baseline_attrs"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k, "")) for k in columns})


def _fmt(v):
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.6g}"
    return v


def md_table(rows, columns):
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for r in rows:
        cells = []
        for c in columns:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) and np.isfinite(v)
                         else ("" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00",
           "#F0E442", "#000000"]


def make_figures(rows, curves, paired, pvc, outdir, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logging.warning("matplotlib is not installed: no figures")
        return []
    plt.rcParams.update({"font.size": args.font_size})
    figdir = Path(outdir) / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    arms = sorted({r["arm"] for r in rows})
    colour = {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(arms)}
    samples = sorted({r["sample"] for r in rows})
    if not samples:
        return []
    written = []

    def save(fig, name):
        for ext in args.figures:
            p = figdir / f"{name}.{ext}"
            fig.savefig(p, bbox_inches="tight", dpi=150)
            written.append(p)
        plt.close(fig)

    # 1. best-so-far: median over seeds, band = min..max, one panel per sample
    cols = min(4, len(samples))
    nrows = math.ceil(len(samples) / cols)
    fig, axes = plt.subplots(nrows, cols, figsize=(4.5 * cols, 3.6 * nrows),
                             squeeze=False, sharex=True)
    for ax, sample in zip(axes.flat, samples):
        for arm in arms:
            cs = [curves[k] for k in curves if k[0] == arm and k[1] == sample]
            if not cs:
                continue
            m = np.array(cs)
            t = np.arange(m.shape[1])
            ax.plot(t, np.median(m, axis=0), color=colour[arm], lw=2, label=arm)
            ax.fill_between(t, m.min(axis=0), m.max(axis=0), color=colour[arm], alpha=0.15)
        ax.axvline(args.startup + 0.5, color="grey", ls=":", lw=1)
        ax.set_title(sample, fontsize=args.font_size)
        ax.set_xlabel("trial")
        ax.set_ylabel("best so far (bits)")
    for ax in list(axes.flat)[len(samples):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "best_so_far")

    # 2. seed spread of the primary endpoint, per sample and arm
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(samples) * len(arms) / 2), 4.5))
    width = 0.8 / max(1, len(arms))
    for i, arm in enumerate(arms):
        for j, sample in enumerate(samples):
            v = [r["auc_guided"] for r in rows if r["arm"] == arm
                 and r["sample"] == sample and r["in_fixed_budget"]]
            x = j + (i - (len(arms) - 1) / 2) * width
            ax.scatter([x] * len(v), v, color=colour[arm], s=60, zorder=3,
                       label=arm if j == 0 else None)
            if v:
                ax.hlines(np.mean(v), x - width / 2.5, x + width / 2.5, color=colour[arm], lw=2)
    ax.set_xticks(range(len(samples)))
    ax.set_xticklabels(samples, rotation=30, ha="right")
    ax.set_ylabel(f"AUC of best so far, trials {args.startup}..{args.budget} (bits)")
    ax.legend(frameon=False, ncol=len(arms), loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save(fig, "seed_spread")

    # 3. paired differences (primary endpoint), CI over samples
    prim = [p for p in paired if p["metric"] == "auc_guided" and p["samples"]]
    if prim:
        fig, ax = plt.subplots(figsize=(7, 0.6 * len(prim) + 1.5))
        for y, p in enumerate(prim):
            ax.errorbar(p["mean_diff"], y,
                        xerr=[[max(0.0, p["mean_diff"] - p["ci95_low"])],
                              [max(0.0, p["ci95_high"] - p["mean_diff"])]]
                        if np.isfinite(p["ci95_low"]) else None,
                        fmt="o", color="#0072B2", capsize=4, ms=8)
        ax.axvline(0, color="grey", lw=1)
        ax.set_yticks(range(len(prim)))
        ax.set_yticklabels([f"{p['arm_a']} - {p['arm_b']} (n={p['samples']})" for p in prim])
        ax.set_xlabel("difference in AUC (bits), mean over samples, 95% CI")
        save(fig, "paired_differences")

    # 4. as-shipped stop trial
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, arm in enumerate(arms):
        v = [r["replayed_stop"] for r in rows if r["arm"] == arm and r["replayed_stop"] != ""]
        ax.scatter(v, [i + random.Random(k).uniform(-0.15, 0.15) for k in range(len(v))],
                   color=colour[arm], s=50)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels(arms)
    ax.set_xlabel(f"trial the convergence detector stops at (warm-up {args.replay_warmup})")
    save(fig, "replayed_stop")

    # 5. Pareto vs composite
    if pvc:
        fig, ax = plt.subplots(figsize=(5.5, 5))
        so = [p["so_best"] for p in pvc]
        ax.scatter(so, [p["mo_best_any_trial"] for p in pvc], color="#0072B2", s=60,
                   label="MO, best trial by composite")
        ax.scatter(so, [p["mo_as_shipped"] for p in pvc], color="#E69F00", s=60, marker="s",
                   label="MO, as shipped (max aggregate_score)")
        lim = [min(so + [p["mo_as_shipped"] for p in pvc] + [0]),
               max(so + [p["mo_best_any_trial"] for p in pvc]) * 1.05 + 1e-9]
        ax.plot(lim, lim, color="grey", lw=1)
        ax.set_xlabel("single-objective best (bits)")
        ax.set_ylabel("multi-objective (bits)")
        ax.legend(frameon=False, fontsize=args.font_size * 0.8)
        save(fig, "pareto_vs_composite")
    return written


def write_report(outdir, rows, arm_rows, paired, noise, pvc, args, warnings_):
    lines = ["# hifimizer sampler benchmark\n"]
    lines.append(
        f"Budget N = {args.budget} parameterised trials; random startup S = "
        f"{args.startup}. Scores are hifimizer's composite (weighted mean of "
        "capped log2 fold changes against each run's trial 0), recomputed for "
        "every trial of every study. Primary endpoint: mean best-so-far over "
        f"trials {args.startup}..{args.budget} (`auc_guided`). The unit of "
        "replication is the sample: seeds are averaged within a sample first.\n"
    )
    if warnings_:
        lines.append("## Warnings\n")
        lines += [f"- {w}" for w in warnings_]
        lines.append("")
    lines.append("## Per arm\n")
    lines.append(md_table(arm_rows, [
        "arm", "runs", "runs_at_budget", "samples", "auc_guided_mean",
        "auc_guided_seed_sd", "auc_guided_seed_df", "best_at_budget_mean",
        "best_at_budget_seed_sd", "shipped_at_stop_mean", "stopped_runs",
        "median_stop", "prune_rate"]))
    lines.append(
        "`*_seed_sd` is the SD across seeds within a sample, pooled over "
        "samples (`*_seed_df` degrees of freedom). `shipped_at_stop` is what "
        "an early-stopped run would have handed back (replayed detector).\n"
    )
    lines.append("## Paired comparisons (primary family, AUC)\n")
    prim = [p for p in paired if p["primary"]]
    lines.append(md_table(prim, ["arm_a", "arm_b", "samples", "mean_diff", "ci95_low",
                                 "ci95_high", "a_better_in", "wilcoxon_p", "holm_p"]))
    n = max([p["samples"] for p in prim] or [0])
    if n:
        lines.append(
            f"With {n} samples the smallest two-sided exact Wilcoxon p is "
            f"{2 / 2 ** n:.4f}; read the CIs and `a_better_in` first. All "
            "other metric/pair combinations are in paired.csv, descriptive only.\n"
        )
    lines.append("## Evaluation noise (trial 0 replicates)\n")
    lines.append(md_table(noise, ["sample", "runs", "baseline_sd_bits", "baseline_max_abs_bits"]))
    lines.append(
        "Every run re-assembles trial 0 with hifiasm's defaults on the same "
        "reads, so this is how far one assembly and its evaluation differ from "
        "a re-run of themselves (often exactly 0). It is not the uncertainty "
        "of an arm difference -- that is the seed SD and the CIs above.\n"
    )
    lines.append("## Pareto (multi-objective) vs composite\n")
    if pvc:
        lines.append(md_table(pvc, ["sample", "seed", "mo_arm", "so_arm", "so_best",
                                    "mo_best_any_trial", "mo_as_shipped",
                                    "so_hypervolume", "mo_hypervolume"]))
        diffs = {}
        for p in pvc:
            if p["both_at_budget"]:
                diffs.setdefault((p["mo_arm"], p["so_arm"]), {}).setdefault(
                    p["sample"], []).append(p["best_any_diff"])
        for (mo, so), d in diffs.items():
            per_sample = [float(np.mean(v)) for v in d.values()]
            lo, hi = mean_ci(per_sample)
            lines.append(
                f"- {mo} best trial minus {so} best, per-sample means: mean "
                f"{np.mean(per_sample):+.3f} bits (95% CI {lo:+.3f}..{hi:+.3f}, "
                f"{len(per_sample)} samples)."
            )
        lines.append(
            "\n`mo_best_any_trial` asks whether the Pareto search *found* an "
            "assembly as good on the composite; `mo_as_shipped` is the trial "
            "multi-objective mode actually returns (highest aggregate_score, a "
            "mean of raw values on different scales). Hypervolume is over the "
            "Pareto objectives in capped bits against trial 0, reference "
            f"-{args.hv_ref_bits} bit on each axis; it favours the "
            "multi-objective search by construction, as the composite favours "
            "the single-objective one, so neither alone settles it.\n"
        )
    else:
        lines.append("_No multi-objective runs paired with a single-objective arm._\n")
    lines.append("## Files\n\nruns.csv, curves.csv, arm_summary.csv, paired.csv, "
                 "noise.csv, pareto_vs_composite.csv, figures/\n")
    (Path(outdir) / "report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------- main
def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("roots", nargs="*", help="benchmark roots laid out <arm>/seed_<N>/<sample>/")
    ap.add_argument("--arm-root", action="append", default=[], metavar="ARM=DIR",
                    help="a directory laid out seed_<N>/<sample>/, as one arm (repeatable)")
    ap.add_argument("-o", "--out", required=True, help="output directory")
    ap.add_argument("--budget", type=int, default=40,
                    help="trials after trial 0 that every run was given (default 40)")
    ap.add_argument("--startup", type=int, default=10,
                    help="random startup trials excluded from the primary endpoint (default 10)")
    ap.add_argument("--replay-warmup", type=int, default=5,
                    help="--convergence-warmup to replay the as-shipped stop with (default 5)")
    ap.add_argument("--weights", default=None, help="weights.json for the composite (default: hifimizer's)")
    ap.add_argument("--bits-cap", type=float, default=None, help="per-metric bits cap (default: hifimizer's)")
    ap.add_argument("--hv-ref-bits", type=float, default=1.0,
                    help="hypervolume reference point, bits below trial 0 on every objective (default 1)")
    ap.add_argument("--figures", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    ap.add_argument("--font-size", type=float, default=14)
    args = ap.parse_args(argv)
    args.arm_roots = []
    for spec in args.arm_root:
        arm, sep, d = spec.partition("=")
        if not sep or not arm or not d:
            ap.error(f"--arm-root wants ARM=DIR, got {spec!r}")
        args.arm_roots.append((arm, d))
    if not args.roots and not args.arm_roots:
        ap.error("give at least one benchmark root or --arm-root")
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        runs = discover_runs(args.roots, args.arm_roots)
    except FileNotFoundError as e:
        logging.error(str(e))
        return 2
    if not runs:
        logging.error("No optuna_study.db found under the given roots.")
        return 1

    rows, curves, problems = [], {}, []
    with tempfile.TemporaryDirectory() as tmp:
        for i, run in enumerate(runs):
            work = Path(tmp) / f"run{i}"
            work.mkdir()
            try:
                study = load_study(run["db"], work)
                row, curve = analyse_run(run, study, args, work)
            except Exception as e:  # one broken study must not sink the report
                problems.append(f"{run['arm']}/seed_{run['seed']}/{run['sample']}: skipped ({e})")
                continue
            rows.append(row)
            curves[(row["arm"], row["sample"], row["seed"])] = curve
            logging.info(f"{row['arm']:>12} {row['sample']:<32} seed {row['seed']:<5} "
                         f"AUC {row['auc_guided']:+.3f}  b(N) {row['best_at_budget']:+.3f}  "
                         f"trials {row['trials']}")
        noise = noise_floor(rows, tmp, args)

    for r in rows:
        if not r["in_fixed_budget"]:
            problems.append(
                f"{r['arm']}/seed_{r['seed']}/{r['sample']}: {r['trials']} of {args.budget} "
                f"trials ({r['halted_reason'] or ('converged' if r['converged_attr'] else 'unfinished')}); "
                "left out of the fixed-budget statistics")
        elif r["halted_reason"]:
            problems.append(
                f"{r['arm']}/seed_{r['seed']}/{r['sample']}: halted at {r['trials']} of "
                f"{args.budget} trials ({r['halted_reason']}); its best is carried to the budget")
        if r["off_regime_trials"]:
            problems.append(
                f"{r['arm']}/seed_{r['seed']}/{r['sample']}: {r['off_regime_trials']} trial(s) "
                "scored on a different metric set from trial 0, not compared")
        if r["rescore_mismatches"]:
            problems.append(
                f"{r['arm']}/seed_{r['seed']}/{r['sample']}: {r['rescore_mismatches']} trial(s) "
                "rescore differently from their stored weighted_score (other weights, "
                "or a metric stage retired during the run)")
    arms = sorted({r["arm"] for r in rows})
    for sample in sorted({r["sample"] for r in rows}):
        missing = [a for a in arms if not any(r["arm"] == a and r["sample"] == sample for r in rows)]
        if missing:
            problems.append(f"{sample}: no runs for {', '.join(missing)}; unpaired")

    arm_rows = arm_summary(rows)
    paired = paired_comparisons(rows, args)
    pvc = pareto_vs_composite(rows)

    write_csv(out / "runs.csv", rows)
    write_csv(out / "curves.csv", [
        {"arm": k[0], "sample": k[1], "seed": k[2], "trial": t, "best_so_far": v}
        for k, c in sorted(curves.items()) for t, v in enumerate(c)])
    write_csv(out / "arm_summary.csv", arm_rows)
    write_csv(out / "paired.csv", paired)
    write_csv(out / "noise.csv", noise)
    write_csv(out / "pareto_vs_composite.csv", pvc)
    write_report(out, rows, arm_rows, paired, noise, pvc, args, problems)
    try:
        make_figures(rows, curves, paired, pvc, out, args)
    except Exception as e:  # the tables and report are already written
        logging.warning(f"figures failed: {e}")
    (out / "settings.json").write_text(json.dumps(
        {k: v for k, v in vars(args).items() if k != "arm_roots"}, indent=2, default=str))
    for p in problems:
        logging.warning(p)
    logging.info(f"\nReport: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
