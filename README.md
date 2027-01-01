# reward-ontology

Classify local JSONL rewards and recover each original JSON object. Python 3.11+
and its standard library are sufficient from a checkout.

```sh
python -m reward_ontology --policy examples/policy.json examples/sample.jsonl
python -m unittest discover -s tests -v
```

The example covers a calibrated delivery reward, an uncalibrated preference
and a nested step reward. Installing the package also provides the
`reward-ontology` command with the same arguments.

## Input and output

Pass a UTF-8 JSONL file or a directory of `*.jsonl` files (sorted, nonrecursive).
Each line must be an object without a top-level `reward_training` field.
Empty files, duplicate keys, nonfinite numbers and decimals that would lose
numeric precision on a Python float round trip are rejected. Use in-record
calibration only. No external unit migration is inferred.

Always pass a policy explicitly. [Factory's pinned mapping](https://github.com/rmems/synthetic-factory/blob/94f7a20a1a437fe615a89a53b3aed39b3e8902cc/schemas/reward-ontology-v1.mapping.json)
and its reduced copy in `examples/policy.json` have the same version fields
and policy section. The loader checks the policy section's canonical SHA-256.
The example omits the historical census and expected counts.

The command writes one JSON report to stdout after verifying every round trip.
Each file includes its raw SHA-256 and ordered records. Each record includes
the rule, class, reasons, optional canonical magnitudes as decimal strings,
a copy with reward values replaced by null, and a sidecar keyed by JSON Pointer.
Treat the report as sensitive as the input. Record digests cover compact
sorted-key UTF-8 JSON. Recovery preserves JSON values, not whitespace or number
spelling. Digests detect mismatches but do not authenticate a rewritten report.

```python
from pathlib import Path
from reward_ontology import load_policy, report, restore

path = Path("examples/policy.json")
policy = load_policy(path.read_bytes())["policy"]
file = report(path, "examples/sample.jsonl")["files"][0]
for line, entry in enumerate(file["records"], 1):
    location = {"file": file["file"], "file_sha256": file["sha256"], "line": line}
    original = restore(entry, policy, location)
```

## Optional offline parity check

Set `FACTORY_ROOT` to a local synthetic-factory checkout at
`94f7a20a1a437fe615a89a53b3aed39b3e8902cc` and run the same unittest command.
The extra test runs the CLI against the full mapping and five fixture files,
then compares all 28 classifications, ordered reasons and source digests with
Factory and restores every record. Only this test imports Factory.
The historical fixtures remain in that repository.

## Compatibility report (draft)

`reward_ontology.compat` is an offline consumer example that classifies two
producer exports, one under the reference policy and one under an independent
policy, and reports their reward compatibility side by side.

```sh
python -m reward_ontology.compat \
  --reference examples/policy.json examples/compatibility/reference.jsonl \
  --independent examples/compatibility/independent_policy.json examples/compatibility/independent.jsonl
```

Installing the package also provides the `reward-compat` command with the same
arguments. It writes one normalized JSON report to stdout with sorted keys and
compact separators, so the same inputs produce identical bytes on every run.
`report_digest` is the SHA-256 of the canonical report body without the digest
field.

Producer admission and numeric comparability are reported separately.
`admission` answers whether an export can enter the consumer at all: the shared
policy envelope, the producer's policy identity (`identifier`, `version`,
`ontology_version`, `mapping_version`, `policy_sha256`, `file_sha256`) and
record round trips. A refused producer has `admitted: false`, a reason code
(`schema_mismatch` or `cross_policy_mixing`) and no comparability counts.
Admitted records are counted as `comparable`, `rank_only` or `excluded` with
their rule id and reason codes, and each producer tallies its reason codes.
`comparison` states whether canonical magnitudes can be compared across the
two exports.

Public API:

- `build_export(policy_path, input_path, producer="reference" | "independent")`
  loads one export, records its policy identity and admission decision, and
  classifies admitted records.
- `summarize_producer(export)` returns `counts`, `reason_codes` and per-record
  verdicts for an admitted export.
- `compare_exports(reference_export, independent_export)` returns the
  cross-producer comparison status and reason codes.
- `compatibility_report(reference_export, independent_export)` returns the
  normalized report with `report_digest`.
- `normalized_json(report)` serializes a report deterministically.

### Draft stand-ins

RM-3002 is drafted ahead of its prerequisites. Until [RM-2993](https://github.com/rmems/reward-ontology/issues/2)
and [RM-2999](https://github.com/rmems/reward-ontology/issues/3) merge,
`reward_ontology.standins` holds the provisional adapters:

- `load_standin_policy` and `standin_report` replace RM-2999's independent
  policy loader and scale comparison. They validate a non-reference policy
  envelope and hash its policy block; `examples/compatibility/independent_policy.json`
  is a fixture policy, not a finalized producer policy.
- `cohort_verdict` replaces RM-2993's cohort builder with the comparability
  class already attached to each report entry.
- `compare_exports` compares canonical units directly; RM-2999's declared
  calibration conversion replaces that check.

Once those issues merge, delete the stand-ins and point the consumer at the
real cohort builder and independent-policy comparison. `tests/test_compat.py`
covers the example report, determinism, a mismatched schema, altered
calibration, cross-policy mixing and restoration of unknown fields.
