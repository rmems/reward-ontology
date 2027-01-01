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
Separate records with LF or CRLF. A final newline is optional. Matching
subdirectories are ignored. Each line must be an object without a top-level `reward_training` field.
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

## Validation beyond the pinned examples

The local verifier applies stricter checks outside the 28-record reference set.
A declared weight must be numeric and bind to a distinct component path.
Missing, reserved or reused components leave arithmetic unresolved. Textual
USD amounts must be complete unsigned decimal tokens with optional thousands
grouping, such as `1 reward unit = USD 10,000 (risk-adjusted)`. Exponents
and malformed amounts cannot establish a magnitude. The verifier also rejects
explicitly negated risk-adjusted units and preserves invalid paired declarations
as P07 in line with Factory. Extraction snapshots rewards and location so
later edits to the input or restored objects cannot rewrite the sidecar.

## Numeric cohorts

`build_cohort` partitions every record of a report into comparable
magnitudes, order-only evidence and exclusions, keeping each record's rule id
and reason codes. Every record lands in exactly one bucket:

```python
from pathlib import Path
from reward_ontology import build_cohort, numeric_cohort, report

cohort = build_cohort(report(Path("examples/policy.json"), "examples/sample.jsonl"))
cohort["counts"]  # {'comparable': 1, 'order_only': 1, 'excluded': 1}
numeric_cohort(cohort, ["parcel"])  # exact Decimal magnitudes for parcel
```

`numeric_cohort` takes an explicit selection of record ids or `file:line`
keys. Any selected record without comparable magnitudes rejects the whole
selection and lists every offending record with its class, rule and reasons;
records are never silently dropped. Canonical magnitudes stay decimal strings
in the report and become exact `Decimal` values in the numeric cohort;
`format_magnitudes` and `parse_magnitudes` round-trip them without rounding.

## Optional offline parity check

Set `FACTORY_ROOT` to a local synthetic-factory checkout at
`94f7a20a1a437fe615a89a53b3aed39b3e8902cc` and run the same unittest command.
The extra test runs the CLI against the full mapping and five fixture files,
then compares all 28 classifications, ordered reasons and source digests with
Factory and restores every record. The cohort test checks the 3 comparable,
3 order-only and 22 excluded split and per-record reasons over the same
fixtures. Only the parity test imports Factory. The historical fixtures remain
in that repository.
