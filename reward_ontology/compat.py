"""Offline compatibility report for two producer exports (RM-3002 draft).

Producer admission and numeric comparability are reported separately:
admission states whether an export can enter the consumer at all (shared
envelope, policy identity and record round trips), while comparability
counts describe what each admitted record's reward evidence supports.

DRAFT: the independent-policy loader and the cohort verdict reader come from
`reward_ontology.standins` until RM-2999 and RM-2993 merge.
"""

import argparse
import json
from pathlib import Path

from . import POLICY_DIGEST, canonical, digest, load_policy, parse
from . import report as reference_report
from .standins import cohort_verdict, load_standin_policy, standin_report

REPORT_VERSION = "reward-compatibility-v1"

PRODUCERS = ("reference", "independent")
COUNT_KEYS = ("comparable", "rank_only", "excluded")
ADMISSION_VERIFIED = "schema_verified"


def policy_identity(doc, raw):
    """Return the policy identifiers recorded for one producer export."""

    policy = doc["policy"]
    return {
        "identifier": policy.get("policy_id", doc["mapping_version"]),
        "version": policy.get("policy_version", doc["mapping_version"]),
        "ontology_version": doc["ontology_version"],
        "mapping_version": doc["mapping_version"],
        "policy_sha256": digest(canonical(policy)),
        "file_sha256": digest(raw),
    }


def _admit_policy(raw, producer):
    try:
        doc = parse(raw)
    except ValueError:
        return None, None, ["schema_mismatch"]
    if (
        not isinstance(doc, dict)
        or doc.get("document_type") != "reward_conversion_policy"
        or doc.get("ontology_version") != "reward-ontology-v1"
        or not isinstance(doc.get("mapping_version"), str)
        or not doc["mapping_version"]
        or not isinstance(doc.get("policy"), dict)
    ):
        return None, None, ["schema_mismatch"]
    identity = policy_identity(doc, raw)
    if producer == "reference":
        if identity["policy_sha256"] != POLICY_DIGEST:
            return None, identity, ["cross_policy_mixing"]
        try:
            load_policy(raw)
        except ValueError:
            return None, identity, ["schema_mismatch"]
        return doc, identity, []
    if identity["policy_sha256"] == POLICY_DIGEST:
        return None, identity, ["cross_policy_mixing"]
    try:
        load_standin_policy(raw)
    except ValueError:
        return None, identity, ["schema_mismatch"]
    return doc, identity, []


def build_export(policy_path, input_path, *, producer):
    """Load one producer export and admit or refuse it.

    Returns the policy identifiers, the admission decision and, when
    admitted, the classified files from the offline report.
    """

    if producer not in PRODUCERS:
        raise ValueError(f"unknown producer {producer!r}")
    raw = Path(policy_path).read_bytes()
    doc, identity, codes = _admit_policy(raw, producer)
    if codes:
        return {
            "producer": producer,
            "policy": identity,
            "canonical_unit": None,
            "admission": {"admitted": False, "reason_codes": codes},
            "files": [],
        }
    try:
        if producer == "reference":
            result = reference_report(policy_path, input_path)
        else:
            result = standin_report(policy_path, input_path)
    except ValueError:
        return {
            "producer": producer,
            "policy": identity,
            "canonical_unit": None,
            "admission": {"admitted": False, "reason_codes": ["schema_mismatch"]},
            "files": [],
        }
    return {
        "producer": producer,
        "policy": identity,
        "canonical_unit": doc["policy"]["conversion"]["canonical_unit"],
        "admission": {"admitted": True, "reason_codes": [ADMISSION_VERIFIED]},
        "files": result["files"],
    }


def summarize_producer(export):
    """Return counts, reason-code tallies and verdicts for an export."""

    if not export["admission"]["admitted"]:
        return None
    counts = {key: 0 for key in COUNT_KEYS}
    tallies = {}
    records = []
    for file in export["files"]:
        for line, entry in enumerate(file["records"], 1):
            bucket, rule_id, codes = cohort_verdict(entry)
            counts[bucket] += 1
            for code in codes:
                tallies[code] = tallies.get(code, 0) + 1
            records.append(
                {
                    "location": {
                        "file": file["file"],
                        "file_sha256": file["sha256"],
                        "line": line,
                    },
                    "comparability": bucket,
                    "rule_id": rule_id,
                    "reason_codes": codes,
                }
            )
    return {
        "counts": counts,
        "reason_codes": dict(sorted(tallies.items())),
        "records": records,
    }


def compare_exports(reference_export, independent_export):
    """Report whether magnitudes can be compared across the two producers.

    DRAFT: the canonical-unit check is a stand-in for RM-2999's declared
    calibration conversion between reward scales.
    """

    reasons = []
    for export in (reference_export, independent_export):
        for code in export["admission"]["reason_codes"]:
            if code != ADMISSION_VERIFIED and code not in reasons:
                reasons.append(code)
    if reasons:
        return {"comparable": False, "reason_codes": sorted(reasons)}
    if (
        reference_export["policy"]["policy_sha256"]
        == independent_export["policy"]["policy_sha256"]
    ):
        return {"comparable": False, "reason_codes": ["cross_policy_mixing"]}
    if reference_export["canonical_unit"] != independent_export["canonical_unit"]:
        return {"comparable": False, "reason_codes": ["calibration_mismatch"]}
    reference_counts = summarize_producer(reference_export)["counts"]
    independent_counts = summarize_producer(independent_export)["counts"]
    if reference_counts["comparable"] == 0 or independent_counts["comparable"] == 0:
        return {"comparable": False, "reason_codes": ["no_comparable_records"]}
    return {"comparable": True, "reason_codes": ["canonical_units_match"]}


def compatibility_report(reference_export, independent_export):
    """Build the normalized report and its digest for two exports."""

    producers = {}
    for name, export in (
        ("reference", reference_export),
        ("independent", independent_export),
    ):
        summary = summarize_producer(export)
        producers[name] = {
            "policy": export["policy"],
            "admission": export["admission"],
            "canonical_unit": export["canonical_unit"],
            "counts": summary["counts"] if summary else None,
            "reason_codes": summary["reason_codes"] if summary else None,
            "records": summary["records"] if summary else [],
        }
    body = {
        "report_version": REPORT_VERSION,
        "producers": producers,
        "comparison": compare_exports(reference_export, independent_export),
    }
    return {**body, "report_digest": digest(canonical(body))}


def normalized_json(report):
    """Serialize a report so identical inputs produce identical bytes."""

    return json.dumps(
        report,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Report reward compatibility across two producer exports offline"
    )
    parser.add_argument(
        "--reference",
        nargs=2,
        metavar=("POLICY", "INPUT"),
        required=True,
        help="reference policy document and JSONL file or directory",
    )
    parser.add_argument(
        "--independent",
        nargs=2,
        metavar=("POLICY", "INPUT"),
        required=True,
        help="independent policy document and JSONL file or directory",
    )
    args = parser.parse_args(argv)
    try:
        result = compatibility_report(
            build_export(args.reference[0], args.reference[1], producer="reference"),
            build_export(
                args.independent[0], args.independent[1], producer="independent"
            ),
        )
        print(normalized_json(result))
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
