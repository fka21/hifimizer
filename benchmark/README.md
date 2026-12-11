# Sampler benchmark

This benchmark compares hifimizer's samplers (`tpe`, `gp`, `random`) and the Pareto mode (`--multi-objective`) against the single composite score. It runs every arm × sample × seed and then summarises the results.

```bash
benchmark/run_benchmark.sh --dry-run          # look at the docker commands first
benchmark/run_benchmark.sh                    # run, then summarise
benchmark/run_benchmark.sh --summarise-only   # re-summarise what is there
```

Edit the `SAMPLES` table at the top of `run_benchmark.sh`, or put the lines in a file and pass it as `SAMPLES_FILE`. Other settings come from the environment:

| variable | default | meaning |
|---|---|---|
| `ARMS` | `so-tpe:tpe so-gp:gp so-random:random mo-tpe:tpe:mo` | `label:sampler[:mo]`; `:mo` adds `--multi-objective` |
| `SEED_LIST` | `17 39 7` | the same seeds for every arm, so runs are paired |
| `BUDGET` | `40` | trials after trial 0, identical for every run |
| `MAX_PARALLEL` | `2` | runs at once |
| `SRC_MOUNT` | — | a hifimizer `src/` to mount over the image's |
| `PYTHON` | — | run the summariser with this Python instead of in the image |
| `OUT_ROOT`, `IMAGE`, `COMPLEASM_DIR`, `SAMPLES_FILE` | | as named |

## Why the comparison is fair

**Same budget.** Every run gets exactly `BUDGET` trials. Early stopping is switched off with `--convergence-warmup BUDGET+1`. Comparing runs "as shipped" would mix two sources of noise: how good the sampler is, and when the detector fires. The detector also fires on pure noise around trial 20.

**As-shipped results without extra runs.** Before a stop, no proposal depends on the convergence detector. So the first part of a fixed-budget trace, up to where the detector would have fired, *is* the early-stopped run. The summariser replays hifimizer's own detector (`make_convergence_detector`) on each trace. It reports where the run would have stopped and what it would have returned (`replayed_stop`, `shipped_at_stop`).

**Same warm-up.** TPE and GP both draw 10 random startup trials, counted the same way (finished trials, pruned ones and trial 0 included). With one seed, both draw the *same* startup trials, and so does `random`. They hand over to their model at the same trial. Before this change, GP counted only completed trials after trial 0, so it started modelling at trial 11 or later, depending on how much was pruned. One difference remains: GP's model fits completed trials only, and TPE's uses pruned ones too. Under heavy pruning, GP's first proposals therefore rest on few points. Compare prune rates per arm.

Releases before this change ship the old GP. Until the image has it, set `SRC_MOUNT=/path/to/hifimizer/src`.

## What the summary reports

There is one yardstick: hifimizer's composite score, recomputed for every completed trial of every study. That includes multi-objective studies, which store no composite of their own. The score is a weighted mean of capped log2 fold changes against the run's trial 0, so 0 means "plain hifiasm" and +1 means "twice as good". For single-objective studies, the summariser checks the recomputed score against the stored one.

- **Primary endpoint:** `auc_guided`, the mean best-so-far over trials 10..N. It is fixed in advance. Trials 1–9 are the shared random startup and say nothing about the samplers; trial 10 is the first one a model proposes. The summary also reports `best_at_budget`, the best score at N.
- **Unit of replication:** the sample. Seeds are averaged within a sample. Arm pairs are compared across samples with a 95% t-interval and an exact Wilcoxon test. The Holm correction applies within the primary family: the single-objective sampler pairs, plus multi- vs single-objective for the same sampler. With 8 samples the smallest possible p is 0.0078, so read the CIs.
- **Seed sensitivity:** the SD across seeds within a sample, pooled over samples (`*_seed_sd`, with its degrees of freedom). An SD from 3 seeds of a single sample is too rough to use alone.
- **Re-run noise:** every run re-assembles trial 0. The spread of those assemblies (`noise.csv`) is how much one assembly and its evaluation differ from a re-run of themselves, often exactly 0. It is not the uncertainty of an arm difference: that is the seed SD and the CIs.
- **Pareto vs composite** (`pareto_vs_composite.csv`), per sample and seed:
  - the single-objective best;
  - the best composite of *any* multi-objective trial, i.e. whether the Pareto search found an equally good assembly;
  - the trial multi-objective mode actually returns (highest `aggregate_score`). That score is a mean of raw metric values on different scales, so this column measures that choice as well;
  - hypervolume of both studies' trials over the Pareto objectives, in capped bits against trial 0. Hypervolume favours the Pareto search by construction, just as the composite favours the single-score search.

Output in `$OUT_ROOT/summary/`: `report.md`, `runs.csv`, `curves.csv`, `arm_summary.csv`, `paired.csv`, `noise.csv`, `pareto_vs_composite.csv`, and `figures/` (PNG + PDF).

The summariser also reads runs from the older `seed_<N>/<sample>/` layout, one directory per arm:

```bash
python benchmark/summarise_benchmark.py -o summary \
    --arm-root so-tpe=/data/seed_tests --arm-root so-random=/data/random_sampler_tests
```

A run that halted itself on a budget rule (too many pruned or skipped trials) stays in the statistics, with its best carried to the budget: that is what the run delivered. Runs that converged (early stopping was on, as in the older layout) or have not finished are reported, but left out of the fixed-budget statistics.

The composite is recomputed with hifimizer's default weights and bits cap. If your runs used `--weights` or `--bits-cap`, pass the same values to the summariser. The `rescore_mismatches` column flags any disagreement.

## Cost

Each run is `BUDGET + 1` assemblies. With the defaults that is 4 arms × 8 samples × 3 seeds × 41 = 3936 assemblies. Run the full design on the small genomes. Run the large ones as a separate block with fewer arms, or leave them out. Don't give them fewer seeds than the other samples: that breaks the pairing.

The containers run as root, as in your earlier scripts, so output directories are root-owned. Press Ctrl-C to stop the script and the containers it started. Re-running resumes unfinished studies.
