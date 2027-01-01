"""Offline reward classification and reversible extraction."""

import hashlib
import json
import re
from copy import deepcopy
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .rules import classify

POLICY_DIGEST = (
    "sha256:cff7c8388e262f20516abc44ce555cd04705ba081386b46fc55913cea18e9841"
)

RULE_IDS = {
    "R00": ("any", "exclude_from_reward_training"),
    "P01": ("preference", "exclude_from_reward_training"),
    "P02": ("preference", "exclude_from_reward_training"),
    "P03": ("preference", "exclude_from_reward_training"),
    "P04": ("preference", "exclude_from_reward_training"),
    "P05": ("preference", "magnitude_comparable"),
    "P06": ("preference", "sign_order_only"),
    "P07": ("preference", "sign_order_only"),
    "P08": ("preference", "sign_order_only"),
    "S01": ("single", "exclude_from_reward_training"),
    "S02": ("single", "exclude_from_reward_training"),
    "S03": ("single", "exclude_from_reward_training"),
    "S04": ("single", "exclude_from_reward_training"),
    "S05": ("single", "exclude_from_reward_training"),
    "S06": ("single", "exclude_from_reward_training"),
    "S07": ("single", "exclude_from_reward_training"),
    "S08": ("single", "magnitude_comparable"),
}

ARITHMETIC_METHODS = {
    "declared_weighted_sum",
    "declared_weighted_sum_unresolved",
    "unweighted_component_sum",
    "unweighted_component_sum_unresolved",
    "no_numeric_total",
    "non_object_reward",
}

COMPARABILITY_CLASSES = {
    "magnitude_comparable",
    "sign_order_only",
    "exclude_from_reward_training",
}

NON_COMPONENT_GROUPS = {
    "declared_total",
    "unit_calibration",
    "narrative_annotation",
}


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


def _object(obj, key, where):
    value = obj.get(key)
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{where}.{key} must be an object")
    return value


def _string(obj, key, where):
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where}.{key} must be a non-empty string")
    return value


def _pointer(obj, key, where):
    value = _string(obj, key, where)
    if not value.startswith("/"):
        raise ValueError(f"{where}.{key} must be a JSON pointer")
    return value


def _positive(obj, key, where):
    value = obj.get(key)
    if type(value) not in (int, float) or value <= 0:
        raise ValueError(f"{where}.{key} must be a positive number")
    return value


def _strings(value, where):
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{where} must be a non-empty list of unique strings")
    return value


def _string_list(obj, key, where):
    return _strings(obj.get(key), f"{where}.{key}")


def _pattern(obj, key, where, *, groups=1):
    pattern = _string(obj, key, where)
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(f"{where}.{key} is not a valid pattern") from exc
    if compiled.groups < groups:
        raise ValueError(f"{where}.{key} must capture a value")
    return pattern


def _disjoint(groups, where):
    seen = set()
    for members in groups:
        overlap = seen.intersection(members)
        if overlap:
            raise ValueError(f"{where} groups overlap: {sorted(overlap)}")
        seen.update(members)


def _validate_arithmetic(arithmetic, where):
    _positive(arithmetic, "default_tolerance", where)
    total = _string(arithmetic, "declared_total_field", where)
    weights = _string(arithmetic, "weights_field", where)
    rounding = _string(arithmetic, "rounding_decimals_field", where)
    if len({total, weights, rounding}) != 3:
        raise ValueError(f"{where} arithmetic fields must be distinct")
    _pattern(arithmetic, "rounding_declaration_pattern", where)
    _string_list(arithmetic, "rounding_declaration_fields", where)
    nested = _string(arithmetic, "nested_component_key", where)
    containers = _string_list(arithmetic, "weighted_containers", where)
    if nested not in containers:
        raise ValueError(f"{where}.nested_component_key must be a weighted container")
    aliases = _object(arithmetic, "weight_aliases", where)
    if not aliases:
        raise ValueError(f"{where}.weight_aliases must not be empty")
    alias_groups = []
    for name, members in aliases.items():
        members = _strings(members, f"{where}.weight_aliases[{name!r}]")
        if name not in members:
            raise ValueError(
                f"{where}.weight_aliases[{name!r}] must contain its own key"
            )
        alias_groups.append(set(members))
    _disjoint(alias_groups, f"{where}.weight_aliases")
    groups = _object(arithmetic, "non_component_keys", where)
    if set(groups) != NON_COMPONENT_GROUPS:
        raise ValueError(
            f"{where}.non_component_keys must declare exactly "
            f"{sorted(NON_COMPONENT_GROUPS)}"
        )
    declared = _strings(groups.get("declared_total"), f"{where}.declared_total")
    if declared != [total]:
        raise ValueError(
            f"{where}.non_component_keys.declared_total must name {total!r}"
        )
    members = {
        name: _strings(groups[name], f"{where}.{name}") for name in sorted(groups)
    }
    _disjoint([set(value) for value in members.values()], f"{where}.non_component_keys")
    combined = {value for values in members.values() for value in values}
    alias_members = set().union(*alias_groups)
    if alias_members.intersection(combined):
        raise ValueError(f"{where}.weight_aliases must not overlap non_component_keys")
    unit_calibration = set(members["unit_calibration"])
    if weights not in unit_calibration or rounding not in unit_calibration:
        raise ValueError(
            f"{where} weights_field and rounding_decimals_field must be unit_calibration keys"
        )
    methods = _object(arithmetic, "methods", where)
    missing = ARITHMETIC_METHODS - set(methods)
    if missing:
        raise ValueError(f"{where}.methods is missing {sorted(missing)}")
    for name, description in methods.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}.methods names must be non-empty strings")
        if not isinstance(description, str) or not description:
            raise ValueError(f"{where}.methods.{name} must be a non-empty string")


def _validate_conversion(conversion, where):
    _string(conversion, "canonical_unit", where)
    scale_fields = [
        key
        for key in ("canonical_unit_usd", "canonical_unit_scale")
        if key in conversion
    ]
    if len(scale_fields) != 1:
        raise ValueError(
            f"{where} must declare exactly one of canonical_unit_usd or canonical_unit_scale"
        )
    _positive(conversion, scale_fields[0], where)
    if _string(conversion, "aggregation", where) != "linear_unit_conversion_only":
        raise ValueError(f"{where}.aggregation must be linear_unit_conversion_only")
    factor_formula = _string(conversion, "conversion_factor", where)
    value_formula = _string(conversion, "canonical_value", where)
    _string(conversion, "required_semantics_substring", where)
    structured = _string(conversion, "structured_unit_field", where)
    textual = _string(conversion, "text_unit_field", where)
    if structured == textual:
        raise ValueError(f"{where} unit fields must be distinct")
    patterns = [
        key for key in ("usd_unit_pattern", "unit_pattern") if key in conversion
    ]
    if len(patterns) != 1:
        raise ValueError(
            f"{where} must declare exactly one of usd_unit_pattern or unit_pattern"
        )
    _pattern(conversion, patterns[0], where)
    if "unit_pattern" in conversion and "unit_declaration_pattern" not in conversion:
        raise ValueError(
            f"{where}.unit_declaration_pattern is required with unit_pattern"
        )
    if "unit_declaration_pattern" in conversion:
        _pattern(conversion, "unit_declaration_pattern", where, groups=0)
    if "calibration_reason_code" in conversion:
        _string(conversion, "calibration_reason_code", where)
    if factor_formula != f"source_{structured} / {scale_fields[0]}":
        raise ValueError(
            f"{where}.conversion_factor must be source_{structured} / {scale_fields[0]}"
        )
    if value_formula != "source_total * conversion_factor":
        raise ValueError(
            f"{where}.canonical_value must be source_total * conversion_factor"
        )
    if "external_calibration" in conversion and not isinstance(
        conversion["external_calibration"], dict
    ):
        raise ValueError(f"{where}.external_calibration must be an object")


def _rule_codes(rule, key, where):
    return _strings(rule.get(key), f"{where}.{key}")


def _validate_rules(policy, classes, codes, where):
    rules = policy.get("comparability_rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"{where}.comparability_rules must be a non-empty list")
    seen = set()
    cited = set()
    optional_by_rule = {}
    for index, rule in enumerate(rules):
        rwhere = f"{where}.comparability_rules[{index}]"
        if not isinstance(rule, dict) or not rule:
            raise ValueError(f"{rwhere} must be an object")
        rule_id = _string(rule, "id", rwhere)
        if rule_id in seen:
            raise ValueError(f"{rwhere} duplicates rule id {rule_id!r}")
        if rule_id not in RULE_IDS:
            raise ValueError(f"{rwhere} declares unknown rule id {rule_id!r}")
        scope, comparability = RULE_IDS[rule_id]
        if _string(rule, "scope", rwhere) != scope:
            raise ValueError(f"{rwhere} must declare scope {scope!r}")
        if _string(rule, "comparability", rwhere) != comparability:
            raise ValueError(f"{rwhere} must declare comparability {comparability!r}")
        if comparability not in classes:
            raise ValueError(f"{rwhere} declares an undeclared comparability")
        _string(rule, "condition", rwhere)
        required = _rule_codes(rule, "reason_codes", rwhere)
        optional = []
        if "optional_reason_codes" in rule:
            optional = _rule_codes(rule, "optional_reason_codes", rwhere)
        if set(required).intersection(optional):
            raise ValueError(
                f"{rwhere} repeats a reason code as both required and optional"
            )
        if rule_id in ("P05", "S08"):
            if not optional:
                raise ValueError(f"{rwhere} must declare a calibration reason code")
            optional_by_rule[rule_id] = set(optional)
        for code in required + optional:
            if code not in codes:
                raise ValueError(f"{rwhere} cites uncatalogued reason code {code!r}")
        cited.update(required)
        cited.update(optional)
        seen.add(rule_id)
    missing = set(RULE_IDS) - seen
    if missing:
        raise ValueError(
            f"{where}.comparability_rules is missing rules {sorted(missing)}"
        )
    orphans = set(codes) - cited
    if orphans:
        raise ValueError(f"{where}.reason_codes has uncited codes {sorted(orphans)}")
    calibration_code = policy["conversion"].get("calibration_reason_code")
    if calibration_code is not None:
        if calibration_code not in codes:
            raise ValueError(
                f"{where}.conversion.calibration_reason_code is uncatalogued"
            )
        for rule_id in ("P05", "S08"):
            if calibration_code not in optional_by_rule[rule_id]:
                raise ValueError(
                    f"{where} {rule_id} must include calibration_reason_code"
                )
    else:
        candidates = optional_by_rule["P05"] & optional_by_rule["S08"] - {
            "external_calibration_evidence"
        }
        if len(candidates) != 1:
            raise ValueError(f"{where} must declare calibration_reason_code")
        code = next(iter(candidates))
        for rule_id in ("P05", "S08"):
            unexpected = optional_by_rule[rule_id] - {
                code,
                "external_calibration_evidence",
            }
            if unexpected:
                raise ValueError(
                    f"{where} {rule_id} has unrelated optional codes {sorted(unexpected)}"
                )


def validate_policy(policy):
    where = "policy"
    _string(policy, "annotation_field", where)
    reward_keys = _string_list(policy, "reward_keys", where)
    if policy["annotation_field"] in reward_keys:
        raise ValueError(f"{where} annotation_field must not be a reward key")
    canonical_scope = _pointer(policy, "canonical_scope", where)
    preference = _object(policy, "preference_scope", where)
    pwhere = f"{where}.preference_scope"
    preferred = _pointer(preference, "preferred", pwhere)
    dispreferred = _pointer(preference, "dispreferred", pwhere)
    if preferred == dispreferred:
        raise ValueError(f"{pwhere} pointers must be distinct")
    preferred_root = preferred.rsplit("/", 1)[0]
    dispreferred_root = dispreferred.rsplit("/", 1)[0]
    if preferred_root == dispreferred_root or "" in (
        preferred_root,
        dispreferred_root,
    ):
        raise ValueError(f"{pwhere} pointers must be nested under distinct roots")
    if _string(preference, "relation", pwhere) != "preferred_gt_dispreferred":
        raise ValueError(f"{pwhere}.relation must be preferred_gt_dispreferred")

    def pointer_key(pointer):
        return pointer.rsplit("/", 1)[-1].replace("~1", "/").replace("~0", "~")

    for pointer in (canonical_scope, preferred, dispreferred):
        if pointer_key(pointer) not in reward_keys:
            raise ValueError(
                f"{where} pointer {pointer!r} must end in a declared reward key"
            )
    preference_roots = tuple(root + "/" for root in (preferred_root, dispreferred_root))
    if canonical_scope.startswith(preference_roots):
        raise ValueError(f"{where}.canonical_scope must not be under a preference root")
    arithmetic = _object(policy, "arithmetic", where)
    _validate_arithmetic(arithmetic, f"{where}.arithmetic")
    conversion = _object(policy, "conversion", where)
    _validate_conversion(conversion, f"{where}.conversion")
    unit_calibration = set(arithmetic["non_component_keys"]["unit_calibration"])
    reserved = {
        arithmetic["declared_total_field"],
        arithmetic["weights_field"],
        arithmetic["rounding_decimals_field"],
    }
    for key in ("structured_unit_field", "text_unit_field"):
        field = conversion[key]
        if field not in unit_calibration:
            raise ValueError(f"{where}.conversion.{key} must be a unit_calibration key")
        if field in reserved:
            raise ValueError(
                f"{where}.conversion.{key} must not be a reward component field"
            )
    dispositions = _object(policy, "component_dispositions", where)
    if not dispositions:
        raise ValueError(f"{where}.component_dispositions must not be empty")
    for name, description in dispositions.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(description, str)
            or not description
        ):
            raise ValueError(
                f"{where}.component_dispositions entries must be non-empty strings"
            )
    classes = _object(policy, "comparability_classes", where)
    if set(classes) != COMPARABILITY_CLASSES:
        raise ValueError(
            f"{where}.comparability_classes must declare exactly "
            f"{sorted(COMPARABILITY_CLASSES)}"
        )
    for name, description in classes.items():
        if not isinstance(description, str) or not description:
            raise ValueError(
                f"{where}.comparability_classes.{name} must be a non-empty string"
            )
    codes = _object(policy, "reason_codes", where)
    if not codes:
        raise ValueError(f"{where}.reason_codes must not be empty")
    for code, description in codes.items():
        if re.fullmatch(r"[a-z][a-z0-9_]*", code) is None:
            raise ValueError(f"{where}.reason_codes has invalid code {code!r}")
        if not isinstance(description, str) or not description:
            raise ValueError(f"{where}.reason_codes.{code} must be a non-empty string")
    _validate_rules(policy, classes, codes, where)


def load_policy(data):
    doc = parse(data)
    if (
        not isinstance(doc, dict)
        or doc.get("document_type") != "reward_conversion_policy"
        or doc.get("ontology_version") != "reward-ontology-v1"
    ):
        raise ValueError("expected a reward-ontology-v1 conversion policy")
    version = doc.get("mapping_version")
    if not isinstance(version, str) or not version:
        raise ValueError("mapping_version must be a non-empty string")
    policy = doc.get("policy")
    if not isinstance(policy, dict) or not policy:
        raise ValueError("policy must be an object")
    policy_digest = digest(canonical(policy))
    if policy_digest == POLICY_DIGEST:
        if version != "reward-mapping-v1":
            raise ValueError("reference policy digest conflicts with mapping_version")
        return doc
    if version == "reward-mapping-v1":
        raise ValueError("expected the pinned reward-mapping-v1 policy")
    validate_policy(policy)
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


def compare(left, right, policy):
    if not isinstance(policy, dict) or not policy:
        raise ValueError("policy must be an object")
    policy_digest = digest(canonical(policy))
    values = []
    canonical_unit = None
    for side, entry in (("left", left), ("right", right)):
        if not isinstance(entry, dict) or not entry:
            raise ValueError(f"{side} is not an extracted record")
        sidecar = entry.get("sidecar")
        location = sidecar.get("location") if isinstance(sidecar, dict) else None
        try:
            restore(entry, policy, location)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{side} record does not match policy: {exc}") from exc
        classification = entry.get("classification")
        if not isinstance(classification, dict) or not classification:
            raise ValueError(f"{side} is not an extracted record")
        if classification.get("comparability") != "magnitude_comparable":
            reasons = classification.get("reason_codes")
            reason_text = (
                ", ".join(reasons)
                if isinstance(reasons, list) and reasons
                else "unknown"
            )
            raise ValueError(
                f"{side} reward is not magnitude_comparable: {reason_text}"
            )
        side_unit = classification.get("canonical_unit")
        magnitudes = classification.get("magnitudes")
        if (
            not isinstance(side_unit, str)
            or not side_unit
            or not isinstance(magnitudes, dict)
            or len(magnitudes) != 1
        ):
            raise ValueError(
                f"{side} reward must expose exactly one canonical magnitude"
            )
        if canonical_unit is None:
            canonical_unit = side_unit
        elif side_unit != canonical_unit:
            raise ValueError(
                f"canonical unit mismatch: {canonical_unit} != {side_unit}"
            )
        raw = next(iter(magnitudes.values()))
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"{side} canonical magnitude must be a decimal string")
        try:
            value = Decimal(raw)
        except InvalidOperation as exc:
            raise ValueError(f"{side} canonical magnitude is invalid") from exc
        if not value.is_finite():
            raise ValueError(f"{side} canonical magnitude is not finite")
        values.append(value)
    left_value, right_value = values
    if left_value == right_value:
        relation = "equal"
    elif left_value < right_value:
        relation = "less"
    else:
        relation = "greater"
    return {
        "relation": relation,
        "canonical_unit": canonical_unit,
        "policy_sha256": policy_digest,
        "left": str(left_value),
        "right": str(right_value),
    }


def report(policy_path, input_path):
    raw = Path(policy_path).read_bytes()
    doc = load_policy(raw)
    policy = doc["policy"]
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
