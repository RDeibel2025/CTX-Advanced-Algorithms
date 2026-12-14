"""Load and validate the YAML configuration (``configs/default.yaml``).

The configuration holds the dataset paths, the seed, the pipeline parameters,
the experiment sizes and trials, the output folders and a ``hardware`` block
whose ``auto`` values are filled at run time.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

from __future__ import annotations

import copy
import os
import platform
import subprocess
import sys
from typing import Any, Dict

import yaml

from algorithms.pipeline import METHODS

Config = Dict[str, Any]
DATASETS = ("synthetic", "tsv", "newsgroups")
_REQUIRED = {
    "seed": int,
    "data": dict,
    "synthetic": dict,
    "pipeline": dict,
    "experiments": dict,
    "outputs": dict,
    "hardware": dict,
}


class ConfigError(ValueError):
    """Raised for a missing key, a wrong type or an invalid value in the configuration."""


def load_config(path: str) -> Config:
    """Read a YAML configuration file and validate it.

    Args:
        path: The YAML file.

    Returns:
        The configuration as nested dictionaries.

    Raises:
        ConfigError: If the file is missing, is not a mapping, or fails :func:`validate`.
    """
    if not os.path.isfile(path):
        raise ConfigError(f"config file not found: {path}")
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ConfigError(f"{path}: the top level must be a mapping, got {type(config).__name__}")
    validate(config)
    return config


def _need(section: Dict[str, Any], key: str, kind: Any, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"missing key {where}.{key}")
    value = section[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise ConfigError(f"{where}.{key} must be {kind}, got a boolean")
    if not isinstance(value, kinds):
        raise ConfigError(
            f"{where}.{key} must be {' or '.join(k.__name__ for k in kinds)}, "
            f"got {type(value).__name__} {value!r}"
        )
    return value


def validate(config: Config) -> None:
    """Check every key the code reads, with types and ranges.

    Raises:
        ConfigError: Naming the first problem found.

    Examples:
        >>> try:
        ...     validate({"seed": 1})
        ... except ConfigError as err:
        ...     print(err)
        missing key config.data
    """
    for key, kind in _REQUIRED.items():
        _need(config, key, kind, "config")
    data = config["data"]
    for key in ("synthetic_tsv", "cache_dir", "default_dataset"):
        _need(data, key, str, "data")
    if data["default_dataset"] not in DATASETS:
        raise ConfigError(
            f"data.default_dataset must be one of {DATASETS}, got {data['default_dataset']!r}"
        )
    syn = config["synthetic"]
    for key in ("n_base", "max_variants", "vocab_size"):
        if _need(syn, key, int, "synthetic") < 1:
            raise ConfigError(f"synthetic.{key} must be at least 1")
    frac = _need(syn, "dup_fraction", (int, float), "synthetic")
    if not 0 <= frac <= 1:
        raise ConfigError(f"synthetic.dup_fraction must be in [0, 1], got {frac}")
    lens = _need(syn, "doc_len", list, "synthetic")
    if len(lens) != 2 or not all(isinstance(v, int) for v in lens) or not 1 <= lens[0] <= lens[1]:
        raise ConfigError(
            f"synthetic.doc_len must be [low, high] integers with 1 <= low <= high, got {lens}"
        )
    pipe = config["pipeline"]
    if _need(pipe, "method", str, "pipeline") not in METHODS:
        raise ConfigError(f"pipeline.method must be one of {METHODS}, got {pipe['method']!r}")
    if _need(pipe, "shingle_mode", str, "pipeline") not in ("word", "char"):
        raise ConfigError(
            f"pipeline.shingle_mode must be 'word' or 'char', got {pipe['shingle_mode']!r}"
        )
    for key in ("k", "num_perm", "bands", "rows"):
        if _need(pipe, key, int, "pipeline") < 1:
            raise ConfigError(f"pipeline.{key} must be at least 1")
    if pipe["bands"] * pipe["rows"] != pipe["num_perm"]:
        raise ConfigError(
            f"pipeline.bands * pipeline.rows must equal pipeline.num_perm: "
            f"{pipe['bands']} * {pipe['rows']} != {pipe['num_perm']}"
        )
    t = _need(pipe, "threshold", (int, float), "pipeline")
    if not 0 <= t <= 1:
        raise ConfigError(f"pipeline.threshold must be in [0, 1], got {t}")
    if _need(pipe, "dtype", str, "pipeline") not in ("uint64", "uint32"):
        raise ConfigError(f"pipeline.dtype must be 'uint64' or 'uint32', got {pipe['dtype']!r}")
    cap = pipe.get("max_bucket", None)
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 2):
        raise ConfigError(f"pipeline.max_bucket must be null or an integer >= 2, got {cap!r}")
    if not 0 <= _need(pipe, "k_bits", int, "pipeline") < 64:
        raise ConfigError("pipeline.k_bits must be in [0, 63]")
    _need(pipe, "exact_prefilter", bool, "pipeline")
    fp = _need(pipe, "bloom_fp_rate", float, "pipeline")
    if not 0 < fp < 1:
        raise ConfigError(f"pipeline.bloom_fp_rate must be in (0, 1), got {fp}")
    exp = config["experiments"]
    if _need(exp, "trials", int, "experiments") < 1:
        raise ConfigError("experiments.trials must be at least 1")
    _need(exp, "cap_seconds", (int, float), "experiments")
    for key in ("E1", "E2", "E3", "E4", "E5", "E6", "quick"):
        _need(exp, key, dict, "experiments")
    for key in ("raw", "processed", "summary", "charts", "tables"):
        _need(config["outputs"], key, str, "outputs")


def pipeline_kwargs(config: Config) -> Dict[str, Any]:
    """Return the ``NearDupPipeline`` keyword arguments the configuration sets.

    Examples:
        >>> pipeline_kwargs({"seed": 7, "pipeline": {"k": 5, "threshold": 0.7}})
        {'k': 5, 'threshold': 0.7, 'seed': 7}
    """
    kwargs = dict(config["pipeline"])
    kwargs["seed"] = config["seed"]
    return kwargs


def detect_hardware() -> Dict[str, Any]:
    """Return the machine description used for the ``hardware`` block.

    Total RAM comes from ``sysctl hw.memsize`` on macOS and ``/proc/meminfo``
    on Linux; it is ``None`` if neither is available.
    """
    ram_bytes = None
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True
            )
            ram_bytes = int(out.stdout.strip())
        elif os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        ram_bytes = int(line.split()[1]) * 1024
                        break
    except (OSError, ValueError, subprocess.SubprocessError):
        ram_bytes = None
    return {
        "platform": platform.platform(),
        "machine": f"{platform.machine()} {platform.processor()}".strip(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(ram_bytes / 2**30, 1) if ram_bytes else None,
    }


def resolve_hardware(config: Config) -> Config:
    """Return a copy of the configuration with every ``auto`` hardware value filled in."""
    out = copy.deepcopy(config)
    detected = detect_hardware()
    for key, value in out["hardware"].items():
        if value == "auto":
            out["hardware"][key] = detected.get(key)
    return out


def quick(config: Config) -> Config:
    """Return a copy with every experiment size shrunk for tests and smoke runs (``--quick``)."""
    out = copy.deepcopy(config)
    exp = out["experiments"]
    q = exp["quick"]
    exp["trials"] = q["trials"]
    exp["E1"]["sizes"] = list(q["sizes"])
    for key in ("E2", "E3", "E4"):
        exp[key]["size"] = q["size"]
    exp["E6"]["sizes"] = [q["size"]]
    for key in ("E7", "E8"):
        if key in exp:
            exp[key]["size"] = q["size"]
    if "char_size" in exp["E3"]:
        exp["E3"]["char_size"] = min(exp["E3"]["char_size"], q["size"])
    exp["E5"]["limit"] = q["newsgroups_limit"]
    exp["E4"]["limit"] = q["newsgroups_limit"]
    return out
