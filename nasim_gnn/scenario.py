"""Lossless JSON snapshots of NASim scenarios for matched generated-network experiments.

This is environment configuration, never a source of policy features. Ordered maps
preserve NASim's action and observation schemas. Explicit types avoid pickle loading.
"""

import hashlib
import json
import os
from pathlib import Path

import nasim
import numpy as np
from nasim.scenarios import Scenario
from nasim.scenarios.host import Host


def encode(value):
    if isinstance(value, Host):
        return {"type": "host", "fields": encode(vars(value))}
    if isinstance(value, dict):
        return {"type": "mapping", "items": [[encode(k), encode(v)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {"type": "tuple", "items": [encode(v) for v in value]}
    if isinstance(value, set):
        return {"type": "set", "items": sorted([encode(v) for v in value], key=json.dumps)}
    if isinstance(value, np.ndarray):
        return {"type": "array", "dtype": str(value.dtype), "items": value.tolist()}
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, list):
        return [encode(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported scenario type: {type(value)}")


def decode(value):
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value["type"]
    if kind == "mapping":
        return {decode(k): decode(v) for k, v in value["items"]}
    if kind == "tuple":
        return tuple(decode(v) for v in value["items"])
    if kind == "set":
        return set(decode(v) for v in value["items"])
    if kind == "array":
        return np.array(value["items"], dtype=value["dtype"])
    if kind == "host":
        return Host(**decode(value["fields"]))
    raise ValueError(f"Unsupported scenario encoding: {kind}")


def snapshot_sha256(contents):
    """Fingerprint of a snapshot's bytes with CRLF folded to LF.

    Git's line-ending conversion must not change a network's identity, so a
    Windows checkout of an LF file reports the same value as the original.
    """
    return hashlib.sha256(bytes(contents).replace(b"\r\n", b"\n")).hexdigest()


def freeze_scenario(benchmark, seed, path):
    scenario = nasim.make_benchmark_scenario(benchmark, seed=seed)
    payload = {"format_version": 1, "benchmark": benchmark, "generation_seed": seed,
               "python_hash_seed": os.environ.get("PYTHONHASHSEED", "random"),
               "generated": scenario.generated, "scenario_dict": encode(scenario.scenario_dict)}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse replacement: existing checkpoints may depend on these exact bytes.
    with path.open("x", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return snapshot_sha256(path.read_bytes())


def load_scenario(path, benchmark):
    contents = Path(path).read_bytes()
    payload = json.loads(contents)
    if payload["format_version"] != 1 or payload["benchmark"] != benchmark:
        raise ValueError("Scenario snapshot format or benchmark name does not match")
    scenario = Scenario(decode(payload["scenario_dict"]), name=benchmark,
                        generated=payload["generated"])
    return scenario, snapshot_sha256(contents)
