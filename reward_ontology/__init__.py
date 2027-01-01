"""Offline reward classification and reversible extraction."""

import hashlib
import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path

from .cohort import (
    CohortError as CohortError,
)
from .cohort import (
    build_cohort as build_cohort,
)
from .cohort import (
    format_magnitudes as format_magnitudes,
)
from .cohort import (
    numeric_cohort as numeric_cohort,
)
from .cohort import (
    parse_magnitudes as parse_magnitudes,
)
from .rules import classify

POLICY_DIGEST = (
    "sha256:cff7c8388e262f20516abc44ce555cd04705ba081386b46fc55913cea18e9841"
)


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode()


def unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON key {k!r}")
        result[k] = v
    return result


def parse_number(token):
    value = float(token)
    if not Decimal(str(value)).is_finite() or Decimal(str(value)) != Decimal(token):
        raise ValueError(f"unsupported number {token}")
    return value


def parse(data):
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=unique,
        parse_float=parse_number,
        parse_constant=parse_number,
    )


def load_policy(data):
    doc = parse(data)
    if (
        not isinstance(doc, dict)
        or doc.get("document_type") != "reward_conversion_policy"
        or doc.get("ontology_version") != "reward-ontology-v1"
        or doc.get("mapping_version") != "reward-mapping-v1"
        or digest(canonical(doc.get("policy"))) != POLICY_DIGEST
    ):
        raise ValueError("expected the pinned reward-mapping-v1 policy")
    return doc


def transform(obj, policy, visit, path="", *, stop=False):
    if isinstance(obj, list):
        return [
            transform(v, policy, visit, f"{path}/{i}", stop=stop)
            for i, v in enumerate(obj)
        ]
    if not isinstance(obj, dict):
        return obj
    result = {}
    for key, value in obj.items():
        child = path + "/" + key.replace("~", "~0").replace("/", "~1")
        if key in policy["reward_keys"]:
            value = visit(child, value)
            if stop:
                result[key] = value
                continue
        result[key] = transform(value, policy, visit, child, stop=stop)
    return result


def extract(source, policy, location):
    if not isinstance(source, dict) or policy["annotation_field"] in source:
        raise ValueError("expected an unannotated JSON object")
    scopes = {}

    def observe(path, value):
        scopes[path] = value
        return value

    transform(source, policy, observe)
    # Only outermost rewards need storage, but nested scopes also affect the verdict.
    rewards = {}

    def remove(path, value):
        rewards[path] = deepcopy(value)

    stripped = transform(source, policy, remove)
    sidecar = {
        "location": deepcopy(location),
        "source_sha256": digest(canonical(source)),
        "rewards": rewards,
    }
    return {
        "record": stripped,
        "classification": classify(scopes, policy),
        "source_sha256": sidecar["source_sha256"],
        "sidecar_sha256": digest(canonical(sidecar)),
        "sidecar": sidecar,
    }


def restore(entry, policy, location):
    sidecar = entry["sidecar"]
    if (
        digest(canonical(sidecar)) != entry["sidecar_sha256"]
        or sidecar["location"] != location
    ):
        raise ValueError("sidecar mismatch")

    def replace(path, value):
        if value is not None:
            raise ValueError("modified reward placeholder")
        return deepcopy(sidecar["rewards"][path])

    # Do not descend into restored rewards: their nested scopes are already intact.
    source = transform(entry["record"], policy, replace, stop=True)
    if canonical(extract(source, policy, location)) != canonical(entry):
        raise ValueError("source digest or classification mismatch")
    return source


def report(policy_path, input_path):
    raw = Path(policy_path).read_bytes()
    doc = load_policy(raw)
    root = Path(input_path)
    paths = (
        sorted(p for p in root.glob("*.jsonl") if p.is_file())
        if root.is_dir()
        else [root]
    )
    if not paths:
        raise ValueError("no JSONL files")
    files = []
    for path in paths:
        data = path.read_bytes()
        file_hash = digest(data)
        entries = []
        rows = data.split(b"\n")
        if not rows[-1]:
            rows.pop()
        for line, row in enumerate(rows, 1):
            location = {"file": path.name, "file_sha256": file_hash, "line": line}
            try:
                source = parse(row)
                entry = extract(source, doc["policy"], location)
                restored = restore(entry, doc["policy"], location)
                if canonical(source) != canonical(restored):
                    raise ValueError("round trip failed")
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            entries.append(entry)
        if not entries:
            raise ValueError(f"empty file {path}")
        files.append({"file": path.name, "sha256": file_hash, "records": entries})
    return {
        "ontology_version": doc["ontology_version"],
        "mapping_version": doc["mapping_version"],
        "policy_file_sha256": digest(raw),
        "policy_sha256": POLICY_DIGEST,
        "files": files,
    }
