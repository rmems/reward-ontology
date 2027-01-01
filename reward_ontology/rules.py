"""Evaluate v1 rules using only evidence supplied in the source record."""

import re
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal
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
                captured = match[1]
                if captured is None or not captured.isdigit():
                    continue
                places = int(captured)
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
    pattern_text = c.get("usd_unit_pattern", c.get("unit_pattern"))
    if pattern_text is None:
        raise ValueError("conversion must declare usd_unit_pattern or unit_pattern")
    pattern = re.compile(pattern_text, re.IGNORECASE)
    declaration = c.get("unit_declaration_pattern")
    if declaration is None:
        for prefix in _DECLARATION.finditer(text):
            if prefix[1] not in ("1", "1.0"):
                return None, "invalid"
            amount = _AMOUNT.match(text, prefix.end())
            if amount is None or not pattern.fullmatch(
                text[prefix.start(1) : amount.end()]
            ):
                return None, "invalid"
            parsed = Decimal(amount[0].replace(",", ""))
            if parsed <= 0:
                return None, "invalid"
            if unit is not None and parsed != unit:
                return None, "conflict"
            unit = parsed
    else:
        for prefix in re.finditer(declaration, text, re.IGNORECASE):
            match = pattern.match(text, prefix.start())
            if match is None:
                return None, "invalid"
            amount = match[1]
            if not isinstance(amount, str) or not re.fullmatch(
                r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?", amount
            ):
                return None, "invalid"
            if not re.match(r"(?:$|[\s;()]|[.,!?](?=\s|$))", text[match.end() :]):
                return None, "invalid"
            parsed = Decimal(amount.replace(",", ""))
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
    if not isinstance(scale, Decimal):
        scale = number(scale)
    if scale is None or scale <= 0:
        raise ValueError("canonical unit scale must be positive")
    return Fraction(total) * Fraction(unit) / Fraction(scale)


def decimal_string(value):
    sign = "-" if value < 0 else ""
    numerator = abs(value.numerator)
    denominator = value.denominator
    twos = fives = 0
    rest = denominator
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1
    if rest == 1:
        places = max(twos, fives)
        digits = str(numerator * (10**places) // denominator)
        if places:
            if len(digits) <= places:
                digits = "0" * (places + 1 - len(digits)) + digits
            digits = digits[:-places] + "." + digits[-places:]
            digits = digits.rstrip("0").rstrip(".")
        return sign + digits
    ctx = Context(
        prec=50,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        rounding=ROUND_HALF_EVEN,
        clamp=0,
        capitals=1,
    )
    result = ctx.divide(Decimal(numerator), Decimal(denominator))
    return sign + format(result, "f")


def calibration_reason(policy, rule):
    explicit = policy["conversion"].get("calibration_reason_code")
    if explicit:
        return explicit
    candidates = set(rule.get("optional_reason_codes", [])) - {
        "external_calibration_evidence"
    }
    if len(candidates) != 1:
        raise ValueError("policy must declare calibration_reason_code")
    return next(iter(candidates))


def decide(scopes, p):
    if not scopes:
        return "R00", {}
    pref = p["preference_scope"]
    pair = [pref["preferred"], pref["dispreferred"]]
    roots = tuple(path.rsplit("/", 1)[0] + "/" for path in pair)
    single = p["canonical_scope"]
    preference = any(path.startswith(roots) for path in scopes)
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
    scale = c.get("canonical_unit_usd", c.get("canonical_unit_scale"))
    if all(unit is not None for unit, _ in units.values()):
        values = {k: canonical_value(t, units[k][0], scale) for k, t in totals.items()}
        if preference and values[pair[0]] <= values[pair[1]]:
            return "P04", {}
        return ("P05" if preference else "S08"), {
            k: decimal_string(v) for k, v in values.items()
        }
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
        reasons.append(calibration_reason(policy, rule))
        result.update(
            canonical_unit=policy["conversion"]["canonical_unit"], magnitudes=values
        )
    return result
