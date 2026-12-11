#!/usr/bin/env bash
# Benchmark hifimizer's samplers, and the Pareto mode against the composite
# score: every arm x sample x seed at a fixed trial budget, a few at a time,
# then summarise.
#
#   benchmark/run_benchmark.sh                   # every arm, sample and seed
#   benchmark/run_benchmark.sh cele dmel         # only these samples
#   benchmark/run_benchmark.sh --dry-run         # print the docker commands, run nothing
#   benchmark/run_benchmark.sh --summarise-only  # only (re)write the summary
#
# Settings can be overridden from the environment, e.g.
#   SEED_LIST="1 2 3 4 5" BUDGET=30 ARMS="so-tpe:tpe so-gp:gp" MAX_PARALLEL=4 \
#   OUT_ROOT=/scratch/bench benchmark/run_benchmark.sh
#
# Arms are label:sampler[:mo]; ":mo" adds --multi-objective. The default four:
#   so-tpe, so-gp, so-random  the samplers on the composite score
#   mo-tpe                    the Pareto mode (TPE is its only sampler)
#
# Fairness. Every run gets exactly BUDGET trials after trial 0: early stopping
# is switched off (--convergence-warmup BUDGET+1). The summariser replays the
# convergence detector on each trace afterwards, which recovers exactly where
# the run would have stopped -- proposals before a stop never depend on the
# detector -- so one set of runs answers both "at a fixed budget" and "as
# shipped". With one seed, every sampler draws the same random startup trials,
# so arms are paired by seed.
#
# GP warm-up: the image must contain the GP sampler that hands over from random
# startup at the same trial as TPE (this branch). Until a release ships it,
# point SRC_MOUNT at this checkout's src/ and it is mounted over the image's.
#
# Layout:
#   $OUT_ROOT/<arm>/seed_<N>/<sample>/      hifimizer --output-dir
#   $OUT_ROOT/<arm>/seed_<N>/<sample>.log   stdout + stderr of that run
#   $OUT_ROOT/benchmark_status.txt          one line per finished run
#   $OUT_ROOT/summary/                      report.md, CSVs, figures
#
# Safe to re-run: a run that finished (exit 0) leaves <sample>.done and is
# skipped; a failed or interrupted one is resumed. hifimizer counts
# --num-trials per invocation, so a resumed run can go past BUDGET; the
# summariser ignores everything after trial BUDGET. Cost: arms x samples x seeds x (BUDGET+1) assemblies --
# the defaults are 4 x 8 x 3 x 41 = 3936. Large genomes take hours per trial;
# run them as their own block (e.g. ARMS="so-tpe:tpe mo-tpe:tpe:mo") or not
# at all, rather than with fewer seeds than the others, which breaks pairing.

IMAGE=${IMAGE:-fka21/hifimizer:latest}
OUT_ROOT=${OUT_ROOT:-/projects/ferenc.kagan/hifimizer/sampler_benchmark}
COMPLEASM_DIR=${COMPLEASM_DIR:-/projects/ferenc.kagan/hifimizer/compleasm_downloads}
MAX_PARALLEL=${MAX_PARALLEL:-2}          # runs at the same time; cores used = MAX_PARALLEL x threads
BUDGET=${BUDGET:-40}                     # trials after trial 0, the same for every run
SRC_MOUNT=${SRC_MOUNT:-}                 # host path of a hifimizer src/ to run instead of the image's
PYTHON=${PYTHON:-}                       # run the summariser with this python instead of the image
read -r -a SEEDS <<< "${SEED_LIST:-17 39 7}"
read -r -a ARM_LIST <<< "${ARMS:-so-tpe:tpe so-gp:gp so-random:random mo-tpe:tpe:mo}"

# Arguments given to every run. Container paths: /compleasm is mounted below.
COMMON_ARGS=(--compleasm-download-path /compleasm --trial-walltime 72)

# name | reads (.fq.gz, host path) | genome size | threads | Hi-C R1 | Hi-C R2 | extra hifimizer args
# Use - for "none". The name is the output directory and what pairs runs across
# arms, so keep one name per (reads, options). Reads must not be in $OUT_ROOT.
SAMPLES=(
  "afra_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/afra/afra.clean.fq.gz|1.27g|12|-|-|--primary"
  "atha_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/atha/SRR14728885.clean.fq.gz|135m|12|-|-|--busco-lineage viridiplantae_odb12 --primary"
  "cele_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/cele/cele.fq.gz|100m|12|-|-|--primary"
  "dmel_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/dmel/dmel.clean.fq.gz|140m|12|-|-|--primary"
  "dtig_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/dtig/ERR4407422.clean.fq.gz|168m|12|-|-|--primary"
  "mmus_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/mmus/mmus.clean.fq.gz|2.7g|12|-|-|--primary"
  "hsap_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/hsap/hsap.clean.fq.gz|3.2g|12|-|-|--primary"
  "zmay_non-sensitive_no-hic_no-ul|/projects/ferenc.kagan/hifimizer/zmay/SRR11606869.clean.fq.gz|2.3g|12|-|-|--primary --busco-lineage viridiplantae_odb12"
)

# SAMPLES_FILE=path replaces the list above: one line per sample in the same
# format; blank lines and lines starting with # are ignored.
if [[ -n ${SAMPLES_FILE:-} ]]; then
    SAMPLES=()
    while IFS= read -r line || [[ -n $line ]]; do
        line=${line%$'\r'}
        [[ -z ${line//[[:space:]]/} || $line =~ ^[[:space:]]*# ]] && continue
        SAMPLES+=("$line")
    done < "$SAMPLES_FILE" || { echo "cannot read SAMPLES_FILE=$SAMPLES_FILE" >&2; exit 2; }
fi

# ------------------------------------------------------------------------------
set -o pipefail
if (( BASH_VERSINFO[0] < 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] < 3) )); then
    echo "bash >= 4.3 is needed (for 'wait -n'); this is $BASH_VERSION" >&2
    exit 1
fi
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

dry_run=0 summarise_only=0
wanted=()
for a in "$@"; do
    case $a in
        --dry-run) dry_run=1 ;;
        --summarise-only|--summarize-only) summarise_only=1 ;;
        -h|--help) sed -n '2,/^$/s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
        -*) echo "unknown option: $a" >&2; exit 2 ;;
        *) wanted+=("$a") ;;
    esac
done
is_wanted() {
    (( ${#wanted[@]} == 0 )) && return 0
    local w
    for w in "${wanted[@]}"; do [[ $1 == "$w" || $1 == "$w"_* ]] && return 0; done
    return 1
}
if ! [[ $BUDGET =~ ^[1-9][0-9]*$ ]]; then
    echo "BUDGET must be a positive integer, got '$BUDGET'" >&2
    exit 2
fi
for arm in "${ARM_LIST[@]}"; do
    IFS=: read -r label sampler mo <<< "$arm"
    if [[ -z $label || ! $sampler =~ ^(tpe|gp|random)$ || ! ${mo:-} =~ ^(mo)?$ ]]; then
        echo "bad arm '$arm': want label:tpe|gp|random[:mo]" >&2
        exit 2
    fi
    if [[ $sampler == gp && $mo == mo ]]; then
        echo "bad arm '$arm': the GP sampler is single-objective only" >&2
        exit 2
    fi
done
if [[ -n $SRC_MOUNT && ! -f $SRC_MOUNT/hifimizer.py ]]; then
    echo "SRC_MOUNT=$SRC_MOUNT has no hifimizer.py" >&2
    exit 2
fi
if ! [[ $MAX_PARALLEL =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_PARALLEL must be a positive integer, got '$MAX_PARALLEL'" >&2
    exit 2
fi
for seed in "${SEEDS[@]}"; do
    if ! [[ $seed =~ ^[0-9]+$ ]]; then
        echo "SEED_LIST must hold non-negative integers, got '$seed'" >&2
        exit 2
    fi
done
# Names become directories and container names: keep them to what both accept.
valid_name='^[A-Za-z0-9][A-Za-z0-9_.-]*$'
for arm in "${ARM_LIST[@]}"; do
    label=${arm%%:*}
    if ! [[ $label =~ $valid_name ]]; then
        echo "bad arm label '$label': letters, digits, _ . - only" >&2
        exit 2
    fi
done
for line in "${SAMPLES[@]}"; do
    name=${line%%|*}
    name=${name//[[:space:]]/}
    if ! [[ $name =~ $valid_name ]]; then
        echo "bad sample name '$name': letters, digits, _ . - only" >&2
        exit 2
    fi
done

# docker -v takes a relative source as the name of a volume, not a directory.
abspath() { [[ -z $1 || $1 == /* ]] && printf '%s' "$1" || printf '%s/%s' "$PWD" "$1"; }
OUT_ROOT=$(abspath "$OUT_ROOT")
COMPLEASM_DIR=$(abspath "$COMPLEASM_DIR")
SRC_MOUNT=$(abspath "$SRC_MOUNT")
# Container names are global per docker daemon: tag them with this OUT_ROOT so
# two benchmarks can run side by side, and stop them on Ctrl-C / kill.
tag=$(printf '%s' "$OUT_ROOT" | cksum | cut -c1-6)
started=()
stop_all() {
    trap - INT TERM
    echo "stopping ${#started[@]} container(s)..." >&2
    (( ${#started[@]} )) && docker rm -f "${started[@]}" > /dev/null 2>&1
    exit 130
}
trap stop_all INT TERM

status_file=$OUT_ROOT/benchmark_status.txt
if (( ! dry_run && ! summarise_only )); then
    mkdir -p "$OUT_ROOT"
    echo "# run started $(date '+%F %T')" >> "$status_file"
fi

# Start one run in the background (or just print its command with --dry-run).
launch() {
    local label=$1 sampler=$2 mo=$3 name=$4 reads=$5 gsize=$6 threads=$7 hic1=$8 hic2=$9 extra=${10} seed=${11}
    local run_dir=$label/seed_$seed/$name log=$OUT_ROOT/$label/seed_$seed/$name.log
    local reads_dir
    reads_dir=$(abspath "$(dirname "$reads")")
    local cname="hifimizer_bench${tag}_${label}_${name}_seed${seed}"
    local -a docker_cmd=(docker run --rm --name "$cname"
        -v "$OUT_ROOT":/wd
        -v "$reads_dir":/reads
        -v "$COMPLEASM_DIR":/compleasm)
    [[ -n $SRC_MOUNT ]] && docker_cmd+=(-v "$SRC_MOUNT":/opt/project/src:ro)
    local -a args=(src/hifimizer.py
        --input "/reads/$(basename "$reads")"
        --output-dir "/wd/$run_dir"
        --threads "$threads" --genome-size "$gsize" --seed "$seed"
        --sampler "$sampler"
        --num-trials "$BUDGET" --convergence-warmup "$((BUDGET + 1))"
        "${COMMON_ARGS[@]}")
    [[ $mo == mo ]] && args+=(--multi-objective)
    if [[ $hic1 != - ]]; then
        docker_cmd+=(-v "$(abspath "$(dirname "$hic1")")":/hic1 -v "$(abspath "$(dirname "$hic2")")":/hic2)
        args+=(--hic1 "/hic1/$(basename "$hic1")" --hic2 "/hic2/$(basename "$hic2")")
    fi
    if [[ $extra != - ]]; then
        local -a extra_args
        read -r -a extra_args <<< "$extra"
        args+=("${extra_args[@]}")
    fi

    if (( dry_run )); then
        printf '%q ' "${docker_cmd[@]}" "$IMAGE" "${args[@]}"
        printf '> %q 2>&1\n' "$log"
        return
    fi
    mkdir -p "$OUT_ROOT/$label/seed_$seed"
    echo "start  $label  $name  seed $seed"
    started+=("$cname")
    (
        "${docker_cmd[@]}" "$IMAGE" "${args[@]}" > "$log" 2>&1
        rc=$?
        # hifimizer's --num-trials is per invocation: re-running a finished
        # study would add another BUDGET trials. The marker prevents that.
        (( rc == 0 )) && touch "$OUT_ROOT/$label/seed_$seed/$name.done"
        echo "$label $name seed=$seed exit=$rc" >> "$status_file"
        echo "finish $label  $name  seed $seed  (exit $rc)"
    ) &
}

trim() { local v=$1; v=${v#"${v%%[![:space:]]*}"}; printf '%s' "${v%"${v##*[![:space:]]}"}"; }

failed=0
if (( ! summarise_only )); then
    matched=0
    # Seeds outermost, then samples, then arms: the arms of one sample and seed
    # finish close together, so a partial benchmark is still paired.
    for seed in "${SEEDS[@]}"; do
        for line in "${SAMPLES[@]}"; do
            IFS='|' read -r name reads gsize threads hic1 hic2 extra <<< "$line"
            name=$(trim "$name") reads=$(trim "$reads") gsize=$(trim "$gsize")
            threads=$(trim "$threads") hic1=$(trim "$hic1") hic2=$(trim "$hic2")
            extra=$(trim "$extra")
            is_wanted "$name" || continue
            matched=1
            if [[ ! -f $reads ]] || { [[ $hic1 != - ]] && [[ ! -f $hic1 || ! -f $hic2 ]]; }; then
                [[ $seed == "${SEEDS[0]}" ]] || continue
                echo "skip   $name: reads or Hi-C file not found" >&2
                continue
            fi
            for arm in "${ARM_LIST[@]}"; do
                IFS=: read -r label sampler mo <<< "$arm"
                if [[ -f $OUT_ROOT/$label/seed_$seed/$name.done ]]; then
                    echo "done   $label  $name  seed $seed (delete $name.done to run it again)"
                    continue
                fi
                while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do wait -n; done
                launch "$label" "$sampler" "${mo:-}" "$name" "$reads" "$gsize" "$threads" \
                    "$hic1" "$hic2" "$extra" "$seed"
            done
        done
    done
    wait
    if (( ! matched )); then
        echo "no sample matches: ${wanted[*]}" >&2
        exit 2
    fi
    (( dry_run )) && exit 0

    echo
    echo "Finished. Exit codes are in $status_file; failed runs this time:"
    # only the lines after this invocation's header
    this_run=$(awk '/^# run started/{buf=""; next} {buf=buf $0 "\n"} END{printf "%s", buf}' "$status_file")
    if grep -v 'exit=0$' <<< "$this_run" | grep -q .; then
        grep -v 'exit=0$' <<< "$this_run"
        failed=1
    else
        echo "  none"
    fi
fi

# ------------------------------------------------------------------ summary
summary_args=(--budget "$BUDGET" -o "$OUT_ROOT/summary")
echo
if [[ -n $PYTHON ]]; then
    echo "Summarising with $PYTHON"
    [[ -n $SRC_MOUNT ]] && export HIFIMIZER_SRC=$SRC_MOUNT
    "$PYTHON" "$here/summarise_benchmark.py" "$OUT_ROOT" "${summary_args[@]}"
else
    echo "Summarising in $IMAGE"
    src_vol=()
    [[ -n $SRC_MOUNT ]] && src_vol=(-v "$SRC_MOUNT":/opt/project/src:ro)
    docker run --rm -v "$OUT_ROOT":/wd -v "$here":/benchmark:ro "${src_vol[@]}" \
        "$IMAGE" python3 /benchmark/summarise_benchmark.py /wd \
        --budget "$BUDGET" -o /wd/summary
fi
rc=$?
(( rc == 0 )) && echo "Report: $OUT_ROOT/summary/report.md"
(( rc == 0 && failed )) && rc=1   # some runs failed: say so in the exit code
exit $rc
