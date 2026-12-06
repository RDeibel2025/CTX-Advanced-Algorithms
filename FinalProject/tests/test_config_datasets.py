"""YAML configuration, dataset loaders and the main.py options that use them."""

import copy
import os

import pytest
import yaml

import utils.datasets as datasets
from main import DEFAULT_CONFIG, main
from utils.config import ConfigError, load_config, pipeline_kwargs, quick, resolve_hardware, validate
from utils.datasets import DatasetUnavailable, load_dataset, synthetic_of_size

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture()
def config():
    return load_config(DEFAULT_CONFIG)


def test_default_config_loads(config):
    assert config["seed"] == 42 and config["pipeline"]["bands"] * config["pipeline"]["rows"] == 128
    assert pipeline_kwargs(config)["seed"] == 42
    assert config["experiments"]["trials"] == 3


@pytest.mark.parametrize("path, value, message", [
    (("pipeline", "bands"), 30, "must equal pipeline.num_perm"),
    (("pipeline", "threshold"), 1.5, "threshold must be in"),
    (("pipeline", "method"), "magic", "pipeline.method must be one of"),
    (("data", "default_dataset"), "web", "default_dataset must be one of"),
    (("pipeline", "max_bucket"), 1, "max_bucket must be null"),
    (("experiments", "trials"), 0, "trials must be at least 1"),
    (("pipeline", "k"), "five", "pipeline.k must be int"),
    (("pipeline", "exact_prefilter"), "yes", "exact_prefilter must be bool"),
])
def test_validation_errors(config, path, value, message):
    bad = copy.deepcopy(config)
    bad[path[0]][path[1]] = value
    with pytest.raises(ConfigError, match=message):
        validate(bad)


def test_missing_keys_and_files(config, tmp_path):
    bad = copy.deepcopy(config)
    del bad["outputs"]
    with pytest.raises(ConfigError, match="missing key config.outputs"):
        validate(bad)
    with pytest.raises(ConfigError, match="not found"):
        load_config(str(tmp_path / "nope.yaml"))
    listy = tmp_path / "list.yaml"
    listy.write_text(yaml.safe_dump([1, 2]))
    with pytest.raises(ConfigError, match="must be a mapping"):
        load_config(str(listy))


def test_hardware_and_quick(config):
    resolved = resolve_hardware(config)
    assert all(v != "auto" for v in resolved["hardware"].values())
    assert resolved["hardware"]["cpu_count"] >= 1
    small = quick(config)
    assert max(small["experiments"]["E1"]["sizes"]) <= 400 and small["experiments"]["trials"] == 1
    assert config["experiments"]["trials"] == 3                           # the original is untouched


def test_synthetic_and_tsv_loaders(config):
    assert len(synthetic_of_size(137, seed=3)) == 137
    assert synthetic_of_size(50, seed=3) == synthetic_of_size(50, seed=3)
    assert len(load_dataset("synthetic", config)) == 581                 # the configured n_base = 400 corpus
    tsv = load_dataset("tsv", config, path=os.path.join(PROJECT, "data", "synthetic_corpus.tsv"))
    assert len(tsv) == 581 and tsv[0].doc_id == "doc_00000"
    with pytest.raises(ValueError):
        load_dataset("web", config)


def test_newsgroups_failure_is_reported(monkeypatch, tmp_path):
    import sklearn.datasets

    def broken(**kwargs):
        raise OSError("no network")

    monkeypatch.setattr(sklearn.datasets, "fetch_20newsgroups", broken)
    with pytest.raises(DatasetUnavailable, match="could not be loaded"):
        datasets.load_newsgroups(str(tmp_path))


@pytest.mark.skipif(not os.path.isfile(os.path.join(PROJECT, "data", "cache", "20news-bydate_py3.pkz")),
                    reason="20 Newsgroups is not cached (it is downloaded on first use, never committed)")
def test_newsgroups_loads_from_cache(config):
    config["data"]["cache_dir"] = os.path.join(PROJECT, "data", "cache")
    docs = load_dataset("newsgroups", config, n=25)
    assert len(docs) == 25 and docs[0].doc_id == "ng_00000" and docs[0].text


def test_main_run_with_config_options(tmp_path, capsys):
    log = tmp_path / "run.log"
    assert main(["run", "--dataset", "synthetic", "--method", "prefix", "--exact-prefilter",
                 "--log-file", str(log)]) == 0
    out = capsys.readouterr().out
    assert "method             prefix" in out and "exact duplicates" in out
    assert "verify:" in log.read_text()
    assert main(["generate", "--out", str(tmp_path / "g.tsv"), "--n-base", "8", "--seed", "1"]) == 0
