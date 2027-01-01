# reward-ontology

Classify local JSONL rewards and recover each original JSON object. Python 3.11+
and its standard library are sufficient from a checkout.

```sh
python -m reward_ontology --policy examples/policy.json examples/sample.jsonl
python -m reward_ontology --policy examples/independent-policy.json examples/independent.jsonl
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

## Independent producer policies

A producer can supply its own policy without changing library source. A
non-reference policy has its own `mapping_version` and is validated
structurally: it must declare the ontology rules, arithmetic fields,
calibration fields and conversion semantics the library executes. It can
describe its own calibration fields, canonical unit and conversion factor
without the reference policy's USD fields. Malformed or conflicting rules,
duplicate rule identifiers, uncatalogued reason codes, invalid patterns and
unsupported external calibration are rejected at load time.

`examples/independent-policy.json` and `examples/independent.jsonl` contain
two producer records scored on calibrated 0-1 and 0-100 scales. Each record
declares its calibrated conversion factor in-record; without that evidence the
record gets no canonical magnitude and a comparison is refused. The report
records the loaded policy's `mapping_version`, raw file digest and canonical
policy-section digest. Reference-policy loading and reports are unchanged.

```python
from pathlib import Path

from reward_ontology import compare, extract, load_policy, parse

policy = load_policy(Path("examples/independent-policy.json").read_bytes())["policy"]
rows = Path("examples/independent.jsonl").read_bytes().splitlines()
left = extract(parse(rows[0]), policy, 1)
right = extract(parse(rows[1]), policy, 2)
compare(left, right, policy)
# relation 'equal'; canonical_unit 'normalized_calibrated_score';
# left '0.75'; right '0.75'; policy_sha256 recorded
```

Both records convert to the same canonical magnitude (0.75 and 75 agree).
`compare` requires the policy that produced both extracted records, verifies
each record against it, and records its digest. It raises `ValueError` when a
record does not match that policy, is not `magnitude_comparable`, exposes
more than one magnitude, or uses a different canonical unit.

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
Exact names across all containers take priority over aliases.
Missing, reserved or reused components leave arithmetic unresolved. Textual
calibration requires a source quantity of 1 or 1.0. USD amounts must be complete unsigned decimal tokens with optional thousands
grouping, such as `1 reward unit = USD 10,000 (risk-adjusted)`. Exponents
and malformed amounts cannot establish a magnitude. A sentence-ending
period is allowed after a complete number. The verifier also rejects
explicitly negated risk-adjusted units and preserves invalid paired declarations
as P07 in line with Factory. Extraction snapshots rewards and location so
later edits to the input or restored objects cannot rewrite the sidecar.

## Optional offline parity check

Set `FACTORY_ROOT` to a local synthetic-factory checkout at
`94f7a20a1a437fe615a89a53b3aed39b3e8902cc` and run the same unittest command.
The extra test runs the CLI against the full mapping and five fixture files,
then compares all 28 classifications, ordered reasons and source digests with
Factory and restores every record. Only this test imports Factory.
The historical fixtures remain in that repository.
