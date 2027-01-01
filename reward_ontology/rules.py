"""Evaluate v1 rules using only evidence supplied in the source record."""

import re
from decimal import Decimal


def number(value):
    if type(value) in (float, int):
        return Decimal(str(value))
    return None


def component(value):
    return number(value.get("value") if isinstance(value, dict) else value)


def recompute(reward, a):
    weights = reward.get(a["weights_field"])
    if isinstance(weights, dict):
        containers = [reward] + [
            reward[k]
            for k in a["weighted_containers"]
            if isinstance(reward.get(k), dict)
        ]
        terms = []
        for key, raw in weights.items():
            weight = number(raw)
            if weight is None:
                continue
            aliases = a["weight_aliases"].get(key, [key])
            value = next(
                (
                    v
                    for obj in containers
                    for name in aliases
                    if (v := component(obj.get(name))) is not None
                ),
                None,
            )
            if value is None:
                return None
            terms.append(weight * value)
    else:
        exclude = set().union(*a["non_component_keys"].values())
        key = a["nested_component_key"]
        nested = reward.get(key)
        if isinstance(nested, dict):
            exclude.add(key)
        terms = [
            n
            for k, v in reward.items()
            if k not in exclude and (n := component(v)) is not None
        ]
        if isinstance(nested, dict):
            if terms:
                return None
            terms = [n for v in nested.values() if (n := component(v)) is not None]
    return sum(terms) if terms else None


def reconcile(reward, a):
    if not isinstance(reward, dict):
        return None
    total = number(reward.get(a["declared_total_field"]))
    calculated = recompute(reward, a)
    if total is None or calculated is None:
        return None
    tolerance = number(a["default_tolerance"])
    places = reward.get(a["rounding_decimals_field"])
    if type(places) is not int or places < 0:
        places = None
        for field in a["rounding_declaration_fields"]:
            text = reward.get(field)
            if isinstance(text, str) and (
                match := re.search(
                    a["rounding_declaration_pattern"], text, re.IGNORECASE
                )
            ):
                places = int(match[1])
                break
    if places is not None and places < 4:
        tolerance = max(tolerance, Decimal("0.5").scaleb(-places))
    return abs(total - calculated) <= tolerance


def calibration(reward, c):
    field = c["structured_unit_field"]
    unit = number(reward.get(field))
    if field in reward and (unit is None or unit <= 0):
        return None, "invalid"
    text = reward.get(c["text_unit_field"])
    if not isinstance(text, str):
        text = ""
    if match := re.search(c["usd_unit_pattern"], text, re.IGNORECASE):
        parsed = Decimal(match[1].replace(",", ""))
        if parsed <= 0:
            return None, "invalid"
        if unit is not None and parsed != unit:
            return None, "conflict"
        unit = parsed
    if unit is None:
        return None, "missing"
    if c["required_semantics_substring"] not in text.lower():
        return None, "semantics"
    return unit, "explicit"


def decide(scopes, p):
    if not scopes:
        return "R00", {}
    pref = p["preference_scope"]
    pair = [pref["preferred"], pref["dispreferred"]]
    single = p["canonical_scope"]
    preference = any(path.startswith(("/chosen/", "/rejected/")) for path in scopes)
    if preference:
        if set(scopes) != set(pair):
            return "P01", {}
    elif len(scopes) > 1:
        return "S01", {}
    elif single not in scopes:
        return "S02", {}

    a = p["arithmetic"]
    checks = [reconcile(v, a) for v in scopes.values()]
    if False in checks:
        return ("P02" if preference else "S03"), {}
    if None in checks:
        return ("P03" if preference else "S04"), {}

    c = p["conversion"]
    totals = {k: number(v[a["declared_total_field"]]) for k, v in scopes.items()}
    units = {k: calibration(v, c) for k, v in scopes.items()}
    if all(unit is not None for unit, _ in units.values()):
        values = {
            k: t * units[k][0] / c["canonical_unit_usd"] for k, t in totals.items()
        }
        if preference and values[pair[0]] <= values[pair[1]]:
            return "P04", {}
        return ("P05" if preference else "S08"), {k: str(v) for k, v in values.items()}
    statuses = {status for _, status in units.values()}
    if not preference:
        return {"conflict": "S05", "semantics": "S06"}.get(units[single][1], "S07"), {}
    if totals[pair[0]] <= totals[pair[1]]:
        return "P04", {}
    if "conflict" in statuses:
        return "P06", {}
    return ("P08" if statuses == {"missing"} else "P07"), {}


def classify(scopes, policy):
    rule_id, values = decide(scopes, policy)
    rule = next(r for r in policy["comparability_rules"] if r["id"] == rule_id)
    reasons = rule["reason_codes"].copy()
    result = {
        "rule_id": rule_id,
        "comparability": rule["comparability"],
        "reason_codes": reasons,
    }
    if values:
        reasons.append("explicit_usd_unit_calibration")
        result.update(
            canonical_unit=policy["conversion"]["canonical_unit"], magnitudes=values
        )
    return result
