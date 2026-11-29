"""The CLI end to end on a tiny corpus, in a subprocess and in-process."""

import os
import subprocess
import sys

from neardup.cli import main
from neardup.ingest import load_tsv
from neardup.synthetic import generate_corpus

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cli(*args, cwd):
    env = dict(os.environ, PYTHONPATH=os.path.join(PROJECT, "src"))
    return subprocess.run([sys.executable, "-m", "neardup.cli", *args], cwd=cwd, env=env,
                          capture_output=True, text=True)


def test_generate_and_run_exit_zero(tmp_path):
    corpus = tmp_path / "tiny.tsv"
    gen = cli("generate", "--out", str(corpus), "--n-base", "12", "--seed", "3", cwd=tmp_path)
    assert gen.returncode == 0, gen.stderr
    assert "wrote" in gen.stdout
    run = cli("run", "--corpus", str(corpus), "--memory", cwd=tmp_path)
    assert run.returncode == 0, run.stderr
    assert "verified pairs" in run.stdout and "peak memory" in run.stdout
    assert "sign:" in run.stderr                       # stage log lines go to stderr


def test_main_in_process(tmp_path, capsys):
    corpus = tmp_path / "c.tsv"
    assert main(["generate", "--out", str(corpus), "--n-base", "10"]) == 0
    assert len(load_tsv(str(corpus))) == len(generate_corpus(n_base=10))
    assert main(["run", "--corpus", str(corpus), "--bands", "16", "--rows", "8", "--log-level", "WARNING"]) == 0
    assert "candidate pairs" in capsys.readouterr().out


def test_generator_is_seeded_and_ids_hide_variants():
    a = generate_corpus(n_base=30, seed=5)
    assert a == generate_corpus(n_base=30, seed=5)
    assert a != generate_corpus(n_base=30, seed=6)
    assert [d.doc_id for d in a] == [f"doc_{i:05d}" for i in range(len(a))]
    assert 30 < len(a) <= 30 + 8 * 3


def test_bench_quick_writes_csvs_and_figures(tmp_path):
    import csv

    from neardup.bench import COLUMNS

    out = tmp_path / "early_benchmark.csv"
    assert main(["bench", "--out", str(out), "--quick"]) == 0
    with open(out, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0].keys()) == COLUMNS
    assert {r["method"] for r in rows} >= {"brute_force", "lsh_b32_r4", "lsh_b16_r8"}
    assert all(float(r["precision"]) == 1.0 for r in rows if r["precision"])
    for name in ("s_curve.csv", "memory_per_document.csv", "s_curve.png", "runtime_scaling.png",
                 "candidates_vs_recall.png"):
        assert (tmp_path / name).exists()
