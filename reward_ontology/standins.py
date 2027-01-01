"""Provisional adapters for RM-2993 and RM-2999.

RM-3002 is drafted while both prerequisites are still in review. Everything
here stands in for an API owned by another issue and must be replaced once
that issue merges:

- `load_standin_policy` and `standin_report` stand in for RM-2999's
  independent-policy loader and scale comparison.
- `cohort_verdict` stands in for RM-2993's cohort builder.
"""

from pathlib import Path

from . import canonical, digest, extract, parse, restore

BUCKET_BY_COMPARABILITY = {
    "magnitude_comparable": "comparable",
    "sign_order_only": "rank_only",
    "exclude_from_reward_training": "excluded",
}

REQUIRED_POLICY_KEYS = (
    "annotation_field",
    "reward_keys",
    "canonical_scope",
    "preference_scope",
    "arithmetic",
    "conversion",
    "comparability_rules",
)


def load_standin_policy(raw):
    """STUB(RM-2999): validate a non-reference producer policy document.

    The reference loader pins one policy digest. RM-2999 will load a
    producer's own policy, version and digest; until then this checks the
    shared envelope and the policy keys the classifier reads.
    """

    doc = parse(raw)
    if (
        not isinstance(doc, dict)
        or doc.get("document_type") != "reward_conversion_policy"
        or doc.get("ontology_version") != "reward-ontology-v1"
        or not isinstance(doc.get("mapping_version"), str)
        or not doc["mapping_version"]
        or not isinstance(doc.get("policy"), dict)
    ):
        raise ValueError("invalid independent policy document")
    policy = doc["policy"]
    for key in REQUIRED_POLICY_KEYS:
        if key not in policy:
            raise ValueError(f"policy is missing {key}")
    return doc


def standin_report(policy_path, input_path):
    """STUB(RM-2999): build the reference report shape for another policy."""

    raw = Path(policy_path).read_bytes()
    doc = load_standin_policy(raw)
    policy = doc["policy"]
    root = Path(input_path)
    paths = sorted(root.glob("*.jsonl")) if root.is_dir() else [root]
    if not paths:
        raise ValueError("no JSONL files")
    files = []
    for path in paths:
        data = path.read_bytes()
        file_hash = digest(data)
        entries = []
        for line, row in enumerate(data.splitlines(), 1):
            location = {"file": path.name, "file_sha256": file_hash, "line": line}
            try:
                source = parse(row)
                entry = extract(source, policy, location)
                restored = restore(entry, policy, location)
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
        "policy_sha256": digest(canonical(policy)),
        "files": files,
    }


def cohort_verdict(entry):
    """STUB(RM-2993): read a comparability bucket from a classified entry.

    RM-2993's cohort builder will own comparable magnitudes, order-only
    evidence and exclusions. Until it merges, read the comparability verdict
    the classifier already attaches to each report entry.
    """

    classification = entry["classification"]
    comparability = classification["comparability"]
    try:
        bucket = BUCKET_BY_COMPARABILITY[comparability]
    except KeyError as exc:
        raise ValueError(f"unknown comparability class {comparability!r}") from exc
    return bucket, classification["rule_id"], list(classification["reason_codes"])
