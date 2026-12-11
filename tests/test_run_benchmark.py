"""
run_benchmark.sh against a fake ``docker`` that records its arguments, so the
commands, the fixed budget, pairing, concurrency and status file are checked
without running hifimizer.
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "benchmark" / "run_benchmark.sh"

FAKE_DOCKER = """#!/usr/bin/env bash
# Record the call, track concurrency, fail for the sample named 'broken'.
log=$FAKE_LOG_DIR/calls
echo "$*" >> "$log"
lock=$FAKE_LOG_DIR/running.$$
touch "$lock"
n=$(ls "$FAKE_LOG_DIR"/running.* 2>/dev/null | wc -l)
echo "$n" >> "$FAKE_LOG_DIR/concurrency"
sleep 0.2
rm -f "$lock"
[[ "$*" == *summarise_benchmark.py* ]] && exit 0
[[ "$*" == */broken/* || "$*" == *broken.fq* ]] && exit 3
exit 0
"""


@pytest.fixture
def env(tmp_path):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    logs = tmp_path / "logs"
    logs.mkdir()
    reads = tmp_path / "reads"
    reads.mkdir()
    for name in ("a.fq.gz", "b.fq.gz", "broken.fq.gz"):
        (reads / name).touch()
    samples = tmp_path / "samples.txt"
    samples.write_text(
        "# comment\n\n"
        f"aaa_x|{reads}/a.fq.gz|100m|4|-|-|--primary\n"
        f"bbb_x|{reads}/b.fq.gz|200m|4|-|-|--primary --busco-lineage viridiplantae_odb12\n"
        f"missing_x|{reads}/nope.fq.gz|1m|4|-|-|-\n"
    )
    return {
        **os.environ,
        "PATH": f"{bindir}:{os.environ['PATH']}",
        "FAKE_LOG_DIR": str(logs),
        "OUT_ROOT": str(tmp_path / "out"),
        "COMPLEASM_DIR": str(tmp_path / "compleasm"),
        "SAMPLES_FILE": str(samples),
        "SEED_LIST": "17 39",
        "BUDGET": "30",
        "tmp": str(tmp_path),
    }


def run(env, *args):
    return subprocess.run(["bash", str(SCRIPT), *args], env=env,
                          capture_output=True, text=True, timeout=120)


def hifimizer_calls(text):
    return [shlex.split(l) for l in text.splitlines() if "src/hifimizer.py" in l]


def test_dry_run_commands(env):
    r = run(env, "--dry-run")
    assert r.returncode == 0, r.stderr
    calls = hifimizer_calls(r.stdout)
    # 2 samples with reads x 4 arms x 2 seeds; the missing one is skipped once
    assert len(calls) == 16
    assert r.stderr.count("skip   missing_x") == 1
    for c in calls:
        assert c[c.index("--num-trials") + 1] == "30"
        assert c[c.index("--convergence-warmup") + 1] == "31"
        out = c[c.index("--output-dir") + 1]
        label = out.split("/")[2]
        sampler = c[c.index("--sampler") + 1]
        assert ("--multi-objective" in c) == label.startswith("mo-")
        assert label.split("-", 1)[1] == sampler
        seed = c[c.index("--seed") + 1]
        assert out.split("/")[3] == f"seed_{seed}"
        assert not any("/opt/project/src" in a for a in c)
    assert "--busco-lineage" in calls[-1] or any("--busco-lineage" in c for c in calls)
    assert not Path(env["OUT_ROOT"]).exists()  # a dry run writes nothing


def test_src_mount_and_custom_arms(env, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "hifimizer.py").touch()
    env = {**env, "SRC_MOUNT": str(src), "ARMS": "t:tpe g:gp"}
    calls = hifimizer_calls(run(env, "--dry-run", "aaa").stdout)
    assert len(calls) == 4
    assert all(f"{src}:/opt/project/src:ro" in c for c in calls)
    assert {c[c.index("--sampler") + 1] for c in calls} == {"tpe", "gp"}


@pytest.mark.parametrize("arms", ["x:nuts", "x:gp:mo", ":tpe", "x:tpe:multi"])
def test_bad_arms_are_refused(env, arms):
    r = run({**env, "ARMS": arms}, "--dry-run")
    assert r.returncode == 2 and "bad arm" in r.stderr


def test_bad_budget_is_refused(env):
    assert run({**env, "BUDGET": "0"}, "--dry-run").returncode == 2


def test_real_run_respects_parallelism_and_records_status(env, tmp_path):
    samples = Path(env["SAMPLES_FILE"])
    samples.write_text(samples.read_text() +
                       f"broken|{tmp_path}/reads/broken.fq.gz|1m|4|-|-|-\n")
    env = {**env, "MAX_PARALLEL": "3", "ARMS": "s:tpe m:tpe:mo"}
    r = run(env)
    assert r.returncode == 1, r.stdout + r.stderr  # some runs failed
    logs = Path(env["FAKE_LOG_DIR"])
    calls = (logs / "calls").read_text().splitlines()
    assert sum("src/hifimizer.py" in c for c in calls) == 12  # 3 samples x 2 arms x 2 seeds
    assert any("summarise_benchmark.py" in c and "--budget 30" in c for c in calls)
    assert max(int(x) for x in (logs / "concurrency").read_text().split()) <= 3
    status = [l for l in (Path(env["OUT_ROOT"]) / "benchmark_status.txt").read_text().splitlines()
              if not l.startswith("#")]
    assert len(status) == 12
    assert sum(not l.endswith("exit=0") for l in status) == 4
    assert all("broken" in l for l in status if not l.endswith("exit=0"))
    assert "failed runs this time:" in r.stdout
    assert (Path(env["OUT_ROOT"]) / "s" / "seed_17" / "aaa_x.log").exists()


def test_summarise_only_uses_python_when_given(env, tmp_path):
    fake_py = tmp_path / "py"
    fake_py.write_text(f'#!/usr/bin/env bash\necho "$*" > {tmp_path}/py_args\n')
    fake_py.chmod(0o755)
    r = run({**env, "PYTHON": str(fake_py)}, "--summarise-only")
    assert r.returncode == 0, r.stderr
    args = (tmp_path / "py_args").read_text()
    assert "summarise_benchmark.py" in args and "--budget 30" in args
    assert not (Path(env["FAKE_LOG_DIR"]) / "calls").exists()


def test_relative_paths_are_made_absolute_for_docker(env, tmp_path):
    env = {**env, "OUT_ROOT": "rel_out", "COMPLEASM_DIR": "rel_c"}
    r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "aaa"], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    c = hifimizer_calls(r.stdout)[0]
    assert f"{tmp_path}/rel_out:/wd" in c and f"{tmp_path}/rel_c:/compleasm" in c


def test_crlf_and_padded_samples_file(env, tmp_path):
    reads = tmp_path / "reads"
    Path(env["SAMPLES_FILE"]).write_text(
        f"  # indented comment\r\n aaa_x | {reads}/a.fq.gz | 100m | 4 | - | - | --primary \r\n")
    c = hifimizer_calls(run(env, "--dry-run").stdout)
    assert len(c) == 8 and c[0][c[0].index(">") - 1] == "--primary"
    assert c[0][c[0].index("--genome-size") + 1] == "100m"


@pytest.mark.parametrize("override", [{"ARMS": "a/b:tpe"}, {"MAX_PARALLEL": "0"},
                                      {"SEED_LIST": "1 x"}])
def test_bad_settings_are_refused(env, override):
    assert run({**env, **override}, "--dry-run").returncode == 2


def test_unmatched_sample_filter_is_an_error(env):
    r = run(env, "--dry-run", "zzz")
    assert r.returncode == 2 and "no sample matches" in r.stderr


def test_container_names_are_tagged_per_out_root(env):
    a = hifimizer_calls(run(env, "--dry-run", "aaa").stdout)[0]
    b = hifimizer_calls(run({**env, "OUT_ROOT": env["OUT_ROOT"] + "2"}, "--dry-run", "aaa").stdout)[0]
    name = lambda c: c[c.index("--name") + 1]
    assert name(a) != name(b) and name(a).startswith("hifimizer_bench")


def test_finished_runs_are_not_run_again(env):
    env = {**env, "ARMS": "s:tpe", "SEED_LIST": "17"}
    assert run(env, "aaa").returncode == 0
    calls = Path(env["FAKE_LOG_DIR"]) / "calls"
    first = sum("src/hifimizer.py" in l for l in calls.read_text().splitlines())
    r = run(env, "aaa")
    again = sum("src/hifimizer.py" in l for l in calls.read_text().splitlines())
    assert first == 1 and again == 1
    assert "done   s  aaa_x  seed 17" in r.stdout
