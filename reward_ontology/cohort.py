"""Build numeric cohorts only from records with verified comparable magnitudes."""

from decimal import Decimal, InvalidOperation

MAGNITUDE_COMPARABLE = "magnitude_comparable"
SIGN_ORDER_ONLY = "sign_order_only"
EXCLUDED = "exclude_from_reward_training"

BUCKETS = {
    MAGNITUDE_COMPARABLE: "comparable",
    SIGN_ORDER_ONLY: "order_only",
    EXCLUDED: "excluded",
}


class CohortError(ValueError):
    """A selection cannot be used as a numeric cohort."""

    def __init__(self, message, rejected=None):
        super().__init__(message)
        self.rejected = list(rejected or [])


def parse_magnitudes(magnitudes):
    """Parse canonical decimal magnitude strings without rounding."""
    if not isinstance(magnitudes, dict) or not magnitudes:
        raise CohortError("a numeric record needs at least one canonical magnitude")
    parsed = {}
    for pointer, text in magnitudes.items():
        if not isinstance(pointer, str) or pointer == "" or not isinstance(text, str):
            raise CohortError(f"invalid canonical magnitude entry {pointer!r}")
        try:
            value = Decimal(text)
        except InvalidOperation as exc:
            raise CohortError(
                f"invalid decimal magnitude {text!r} at {pointer}"
            ) from exc
        if not value.is_finite() or str(value) != text:
            raise CohortError(f"noncanonical decimal magnitude {text!r} at {pointer}")
        parsed[pointer] = value
    return parsed


def format_magnitudes(magnitudes):
    """Format exact Decimal magnitudes as canonical decimal strings."""
    if not isinstance(magnitudes, dict) or not magnitudes:
        raise CohortError("a numeric record needs at least one decimal magnitude")
    formatted = {}
    for pointer, value in magnitudes.items():
        if not isinstance(pointer, str) or pointer == "":
            raise CohortError(f"invalid magnitude pointer {pointer!r}")
        if not isinstance(value, Decimal) or not value.is_finite():
            raise CohortError(f"invalid decimal magnitude for {pointer}")
        formatted[pointer] = str(value)
    return formatted


def _member(entry):
    sidecar = entry.get("sidecar")
    location = sidecar.get("location") if isinstance(sidecar, dict) else None
    record = entry.get("record")
    classification = entry.get("classification")
    if not (
        isinstance(location, dict)
        and isinstance(record, dict)
        and isinstance(classification, dict)
    ):
        raise TypeError("record entry lacks classification, record or location")
    where = f"{location.get('file')}:{location.get('line')}"
    comparability = classification.get("comparability")
    bucket = BUCKETS.get(comparability)
    if bucket is None:
        raise ValueError(f"{where}: unknown comparability class {comparability!r}")
    rule_id = classification.get("rule_id")
    if not isinstance(rule_id, str):
        raise TypeError(f"{where}: record classification lacks a rule id")
    reasons = classification.get("reason_codes")
    if (
        not isinstance(reasons, list)
        or not reasons
        or not all(isinstance(reason, str) and reason for reason in reasons)
    ):
        raise ValueError(f"{where}: record classification lacks valid reason codes")
    record_id = record.get("id")
    member = {
        "location": dict(location),
        "record_id": record_id if isinstance(record_id, str) else None,
        "rule_id": rule_id,
        "comparability": comparability,
        "reason_codes": list(reasons),
    }
    if bucket == "comparable":
        magnitudes = classification.get("magnitudes")
        if not isinstance(magnitudes, dict) or not magnitudes:
            raise ValueError(f"{where}: comparable record lacks canonical magnitudes")
        parse_magnitudes(magnitudes)
        member["magnitudes"] = dict(magnitudes)
    return bucket, member


def build_cohort(report_data):
    """Partition every record of a report into explicit evidence classes.

    Comparable magnitudes, order-only evidence and exclusions are kept in
    separate buckets with per-record rule ids and reason codes. Every record
    in the report lands in exactly one bucket; nothing is dropped.
    """
    if not isinstance(report_data, dict) or not isinstance(
        report_data.get("files"), list
    ):
        raise TypeError("expected a report with a files list")
    cohort = {
        "counts": {"comparable": 0, "order_only": 0, "excluded": 0},
        "comparable": [],
        "order_only": [],
        "excluded": [],
    }
    for file in report_data["files"]:
        if not isinstance(file, dict) or not isinstance(file.get("records"), list):
            raise TypeError("expected each report file to carry records")
        for entry in file["records"]:
            if not isinstance(entry, dict):
                raise TypeError("expected a record entry object")
            bucket, member = _member(entry)
            cohort[bucket].append(member)
            cohort["counts"][bucket] += 1
    return cohort


def _selection_keys(member):
    location = member["location"]
    keys = [f"{location.get('file')}:{location.get('line')}"]
    record_id = member["record_id"]
    if record_id is not None and record_id not in keys:
        keys.append(record_id)
    return keys


def _select(cohort, selected):
    members = cohort["comparable"] + cohort["order_only"] + cohort["excluded"]
    if selected is None:
        if not members:
            raise CohortError("cohort has no records")
        return members
    if not isinstance(selected, (list, tuple)):
        raise CohortError("selection must be a list of record ids or file:line keys")
    lookup = {}
    for member in members:
        for key in _selection_keys(member):
            lookup.setdefault(key, []).append(member)
    chosen = []
    seen = []
    for key in selected:
        if not isinstance(key, str) or key == "":
            raise CohortError(f"invalid selection key {key!r}")
        matches = lookup.get(key, [])
        if not matches:
            raise CohortError(f"unknown record selection {key!r}")
        if len(matches) > 1:
            raise CohortError(f"ambiguous record selection {key!r}")
        member = matches[0]
        if any(member is previous for previous in seen):
            raise CohortError(f"duplicate record selection {key!r}")
        seen.append(member)
        chosen.append(member)
    if not chosen:
        raise CohortError("selection is empty")
    return chosen


def _rejection_message(selected, rejected):
    noun = "record" if len(selected) == 1 else "records"
    verb = "lacks" if len(selected) == 1 else "lack"
    lines = [
        (
            f"cannot build a numeric cohort: {len(rejected)} of {len(selected)} "
            f"selected {noun} {verb} comparable magnitudes"
        )
    ]
    for member in rejected:
        location = member["location"]
        where = f"{location.get('file')}:{location.get('line')}"
        label = (
            f"{member['record_id']} ({where})"
            if member["record_id"] is not None
            else where
        )
        reasons = ", ".join(member["reason_codes"])
        lines.append(
            f"- {label}: {member['comparability']} via {member['rule_id']} [{reasons}]"
        )
    return "\n".join(lines)


def numeric_cohort(cohort, selected=None):
    """Return explicitly selected records with exact Decimal magnitudes.

    Selection accepts record ids or file:line keys from a cohort built by
    build_cohort. Without a selection every member of the cohort is
    considered. Any selected record without comparable magnitudes rejects
    the whole cohort with every offending record and its reasons; records
    are never silently filtered out.
    """
    if not isinstance(cohort, dict) or not all(
        isinstance(cohort.get(bucket), list)
        for bucket in ("comparable", "order_only", "excluded")
    ):
        raise CohortError("expected the output of build_cohort")
    chosen = _select(cohort, selected)
    rejected = [
        member for member in chosen if member["comparability"] != MAGNITUDE_COMPARABLE
    ]
    if rejected:
        raise CohortError(_rejection_message(chosen, rejected), rejected)
    records = []
    for member in chosen:
        magnitudes = member.get("magnitudes")
        try:
            parsed = parse_magnitudes(magnitudes)
        except CohortError as exc:
            raise CohortError(
                f"record {member['record_id'] or member['location']} has "
                f"invalid canonical magnitudes: {exc}"
            ) from exc
        records.append(
            {
                "location": dict(member["location"]),
                "record_id": member["record_id"],
                "rule_id": member["rule_id"],
                "reason_codes": list(member["reason_codes"]),
                "magnitudes": parsed,
            }
        )
    return records
