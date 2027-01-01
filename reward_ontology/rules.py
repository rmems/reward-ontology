"""Evaluate v1 rules using only evidence supplied in the source record."""

import re
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal
from fractions import Fraction


def number(value):
    if type(value) in (float, int):
        return Decimal(str(value))
    return None


def component(value):
    return number(value.get("value") if isinstance(value, dict) else value)


def weighted_sum(reward, weights, a, exclude):
    if not isinstance(weights, dict) or not weights:
        return None
    containers = [reward] + [
        reward[k] for k in a["weighted_containers"] if isinstance(reward.get(k), dict)
    ]
    used = set()
    result = Fraction()
    for key, raw in weights.items():
        weight = number(raw)
        if weight is None or key in exclude:
            return None
        # The pinned alias lists put the exact key first. Search every
        # container for that key before considering any alternate name.
        aliases = a["weight_aliases"].get(key, [key])
        match = next(
            (
                ((index, name), v)
                for name in aliases
                for index, obj in enumerate(containers)
                if name not in exclude and (v := component(obj.get(name))) is not None
            ),
            None,
        )
        if match is None or match[0] in used:
            return None
        path, value = match
        used.add(path)
        result += Fraction(weight) * Fraction(value)
    return result


def recompute(reward, a):
    # Exact ratios keep products, cancellation and tolerance independent of
    # Decimal context and of the key order used to serialize a sidecar.
    exclude = set().union(*a["non_component_keys"].values())
    field = a["weights_field"]
    if field in reward:
        return weighted_sum(reward, reward[field], a, exclude)

    def terms(obj):
        return [
            Fraction(n)
            for k, v in obj.items()
            if k not in exclude and (n := component(v)) is not None
        ]

    key = a["nested_component_key"]
    nested = reward.get(key)
    if isinstance(nested, dict):
        exclude.add(key)
        if terms(reward):
            return None
        reward = nested
    values = terms(reward)
    return sum(values) if values else None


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
        tolerance = max(tolerance, Decimal(f"5e-{places + 1}"))
    return abs(Fraction(total) - calculated) <= Fraction(tolerance)


# Match the whole left operand, including signs and decimal points, so
# the policy's leading 1 cannot start in the middle of a quantity.
_DECLARATION = re.compile(
    r"(?:^|[\s(;:])([^\s();:=]+)(?:\s+reward\s+unit)?\s*=\s*(?:USD|\$)\s*",
    re.IGNORECASE,
)
_AMOUNT = re.compile(
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
    r"(?=$|[\s;()]|[.,!?](?=\s|$))"
)


def calibration(reward, c):
    field = c["structured_unit_field"]
    unit = number(reward.get(field))
    if field in reward and (unit is None or unit <= 0):
        return None, "invalid"
    text = reward.get(c["text_unit_field"])
    if not isinstance(text, str):
        text = ""
    for prefix in _DECLARATION.finditer(text):
        if prefix[1] not in ("1", "1.0"):
            return None, "invalid"
        amount = _AMOUNT.match(text, prefix.end())
        if amount is None or not re.fullmatch(
            c["usd_unit_pattern"], text[prefix.start(1) : amount.end()], re.IGNORECASE
        ):
            return None, "invalid"
        parsed = Decimal(amount[0].replace(",", ""))
        if parsed <= 0:
            return None, "invalid"
        if unit is not None and parsed != unit:
            return None, "conflict"
        unit = parsed
    if unit is None:
        return None, "missing"
    semantics = re.escape(c["required_semantics_substring"])
    assertion = rf"\b{semantics}\b"
    # Limit negation to the assertion itself, not unrelated preceding nouns.
    negated = (
        r"\b(?:not|non|no|never|without|isn['\u2019]t)\b[\s-]+"
        rf"(?:(?:a|an|any|actually|fully|truly|explicitly)\s+)*{assertion}"
    )
    if not re.search(assertion, text, re.IGNORECASE) or re.search(
        negated, text, re.IGNORECASE
    ):
        return None, "semantics"
    return unit, "explicit"


def canonical_value(total, unit, scale):
    # The pinned scale is 10,000. Shifting the product by four decimal
    # places is exact provided the context holds every product digit.
    ctx = Context(
        prec=len(total.as_tuple().digits) + len(unit.as_tuple().digits),
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        clamp=0,
        capitals=1,
    )
    return ctx.divide(ctx.multiply(total, unit), Decimal(scale))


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
            k: canonical_value(t, units[k][0], c["canonical_unit_usd"])
            for k, t in totals.items()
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
