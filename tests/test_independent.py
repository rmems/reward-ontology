import copy
import hashlib
import json
import unittest
from decimal import Decimal
from pathlib import Path

from reward_ontology import (
    POLICY_DIGEST,
    canonical,
    compare,
    digest,
    extract,
    load_policy,
    parse,
    report,
    restore,
)

EXAMPLE = Path("examples/policy.json")
INDEPENDENT = Path("examples/independent-policy.json")
INDEPENDENT_INPUT = Path("examples/independent.jsonl")
REFERENCE_REPORT_DIGEST = (
    "sha256:e31af39f6548453d14f1d4340650b9821ed60fe4f139f1b5b6ae70ccfb2505ff"
)


def load_independent():
    return json.loads(INDEPENDENT.read_text())


def independent_policy():
    return load_policy(INDEPENDENT.read_bytes())["policy"]


def source(row):
    return parse(json.dumps(row).encode())


class IndependentPolicy(unittest.TestCase):
    def test_example_and_compare(self):
        doc = load_independent()
        policy_digest = digest(canonical(doc["policy"]))
        self.assertNotEqual(policy_digest, POLICY_DIGEST)
        path = INDEPENDENT_INPUT
        data = report(INDEPENDENT, path)
        self.assertEqual(data["mapping_version"], "producer-reward-mapping-v1")
        self.assertEqual(data["policy_sha256"], policy_digest)
        self.assertEqual(
            data["policy_file_sha256"],
            "sha256:" + hashlib.sha256(INDEPENDENT.read_bytes()).hexdigest(),
        )
        file = data["files"][0]
        rows = path.read_bytes().splitlines()
        policy = doc["policy"]
        for i, (row, entry) in enumerate(zip(rows, file["records"], strict=True), 1):
            classification = entry["classification"]
            self.assertEqual(classification["rule_id"], "S08")
            self.assertEqual(classification["comparability"], "magnitude_comparable")
            self.assertEqual(
                classification["reason_codes"],
                ["reward_arithmetic_verified", "explicit_calibration_evidence"],
            )
            self.assertEqual(
                classification["canonical_unit"], "normalized_calibrated_score"
            )
            self.assertEqual(
                classification["magnitudes"], {"/reward_components": "0.75"}
            )
            location = {"file": path.name, "file_sha256": file["sha256"], "line": i}
            self.assertEqual(restore(entry, policy, location), json.loads(row))
        left, right = file["records"]
        self.assertEqual(
            compare(left, right, policy),
            {
                "relation": "equal",
                "canonical_unit": "normalized_calibrated_score",
                "policy_sha256": policy_digest,
                "left": "0.75",
                "right": "0.75",
            },
        )

    def test_calibration_required(self):
        policy = independent_policy()
        rows = [
            source(json.loads(line))
            for line in INDEPENDENT_INPUT.read_bytes().splitlines()
        ]
        left = extract(rows[0], policy, 1)
        right = extract(rows[1], policy, 2)
        self.assertEqual(compare(left, right, policy)["relation"], "equal")

        lower = copy.deepcopy(rows[1])
        lower["reward_components"]["quality"] = 50
        lower["reward_components"]["total"] = 50
        result = compare(left, extract(lower, policy, 2), policy)
        self.assertEqual(result["relation"], "greater")
        self.assertEqual(Decimal(result["right"]), Decimal("0.5"))

        uncalibrated = copy.deepcopy(rows[0])
        for field in ("scale", "scale_factor"):
            uncalibrated["reward_components"].pop(field)
        entry = extract(uncalibrated, policy, 1)
        self.assertEqual(entry["classification"]["rule_id"], "S07")
        self.assertNotIn("magnitudes", entry["classification"])
        with self.assertRaisesRegex(ValueError, "magnitude_calibration_missing"):
            compare(entry, extract(rows[1], policy, 2), policy)
        with self.assertRaisesRegex(ValueError, "magnitude_calibration_missing"):
            compare(extract(rows[0], policy, 1), entry, policy)

        conflict = copy.deepcopy(rows[1])
        conflict["reward_components"]["scale_factor"] = 0.02
        conflict_entry = extract(conflict, policy, 2)
        self.assertEqual(conflict_entry["classification"]["rule_id"], "S05")
        with self.assertRaisesRegex(ValueError, "magnitude_calibration_conflict"):
            compare(extract(rows[0], policy, 1), conflict_entry, policy)

        missing_text = copy.deepcopy(rows[0])
        missing_text["reward_components"]["scale"] = "uncalibrated"
        semantics_entry = extract(missing_text, policy, 1)
        self.assertEqual(semantics_entry["classification"]["rule_id"], "S06")

    def test_custom_preference_pointers(self):
        doc = load_independent()
        policy = doc["policy"]
        policy["canonical_scope"] = "/reward"
        policy["preference_scope"]["preferred"] = "/winner/reward"
        policy["preference_scope"]["dispreferred"] = "/loser/reward"
        reward = {
            "task": 0.5,
            "total": 0.5,
            "scale_factor": 1,
            "scale": "calibrated 0-1 scale; 1 unit = 1 normalized unit",
        }
        source = {
            "winner": {"reward": {**reward, "task": 0.75, "total": 0.75}},
            "loser": {"reward": reward},
        }
        entry = extract(source, policy, 1)
        classification = entry["classification"]
        self.assertEqual(classification["rule_id"], "P05")
        self.assertEqual(
            classification["magnitudes"],
            {"/winner/reward": "0.75", "/loser/reward": "0.5"},
        )
        self.assertEqual(restore(entry, policy, 1), source)
        with self.assertRaisesRegex(ValueError, "exactly one canonical magnitude"):
            compare(entry, entry, policy)

    def test_scale_precision(self):
        doc = load_independent()
        for scale in (8, 0.5, 3):
            bad = copy.deepcopy(doc)
            bad["policy"]["conversion"]["canonical_unit_scale"] = scale
            policy = load_policy(json.dumps(bad).encode())["policy"]
            first = {
                "reward_components": {
                    "task": 1,
                    "total": 1,
                    "scale_factor": 1,
                    "scale": "calibrated 0-1 scale; 1.0 unit = 1 normalized unit",
                }
            }
            second = {
                "reward_components": {
                    "task": 10,
                    "total": 10,
                    "scale_factor": 0.1,
                    "scale": "calibrated 0-1 scale; 1 unit = 0.1 normalized units",
                }
            }
            left = extract(first, policy, 1)
            right = extract(second, policy, 2)
            with self.subTest(scale=scale):
                self.assertEqual(
                    left["classification"]["magnitudes"],
                    right["classification"]["magnitudes"],
                )
                self.assertEqual(
                    compare(left, right, policy)["relation"],
                    "equal",
                )

    def test_policy_provenance(self):
        policy = independent_policy()
        rows = [
            source(json.loads(line))
            for line in INDEPENDENT_INPUT.read_bytes().splitlines()
        ]
        left = extract(rows[0], policy, 1)
        other_doc = load_independent()
        other_doc["policy"]["conversion"]["canonical_unit_scale"] = 2
        other = other_doc["policy"]
        right = extract(rows[1], other, 2)
        with self.assertRaisesRegex(ValueError, "does not match policy"):
            compare(left, right, policy)
        with self.assertRaisesRegex(ValueError, "does not match policy"):
            compare(left, right, other)

    def test_reference_shaped_producer_policy(self):
        doc = json.loads(EXAMPLE.read_text())
        doc["mapping_version"] = "independent-mapping-v1"
        doc["policy"]["policy_id"] = "independent-0-100"
        doc["policy"]["policy_version"] = "1.0"
        policy = load_policy(json.dumps(doc).encode())["policy"]
        source = {
            "reward_components": {
                "task": 75,
                "total": 75,
                "unit_usd": 100,
                "units": "1 reward unit = USD 100 (risk-adjusted)",
            }
        }
        entry = extract(source, policy, 1)
        self.assertEqual(entry["classification"]["rule_id"], "S08")
        self.assertEqual(
            entry["classification"]["magnitudes"], {"/reward_components": "0.75"}
        )

    def test_pattern_guards(self):
        doc = load_independent()
        doc["policy"]["conversion"]["unit_pattern"] = (
            r"\b1(?:\.0)?(?:\s+\w+)?\s*=\s*(?:(\w+))?\s*normalized"
        )
        doc["policy"]["arithmetic"]["rounding_declaration_pattern"] = (
            r"(?:(\d+))?[- ]?decimal"
        )
        policy = load_policy(json.dumps(doc).encode())["policy"]
        entry = extract(
            {
                "reward_components": {
                    "task": 1,
                    "total": 1,
                    "notes": "approximately decimal",
                    "scale": "calibrated 1 unit = no normalized unit",
                }
            },
            policy,
            1,
        )
        self.assertEqual(entry["classification"]["rule_id"], "S07")

    def test_policy_identity_and_reference_results(self):
        reference = load_policy(EXAMPLE.read_bytes())
        self.assertEqual(digest(canonical(reference["policy"])), POLICY_DIGEST)
        data = report(EXAMPLE, Path("examples/sample.jsonl"))
        self.assertEqual(data["mapping_version"], "reward-mapping-v1")
        self.assertEqual(data["policy_sha256"], POLICY_DIGEST)
        self.assertEqual(
            digest(canonical(data)),
            REFERENCE_REPORT_DIGEST,
        )
        self.assertEqual(
            [r["classification"]["rule_id"] for r in data["files"][0]["records"]],
            ["S08", "P08", "S02"],
        )

        doc = load_independent()
        load_policy(json.dumps(doc).encode())
        for mutate, message in (
            (lambda d: d.update(mapping_version="reward-mapping-v1"), "pinned"),
            (lambda d: d.update(document_type="other"), "conversion policy"),
            (
                lambda d: d.update(ontology_version="reward-ontology-v2"),
                "conversion policy",
            ),
            (lambda d: d.update(mapping_version=""), "mapping_version"),
            (lambda d: d.pop("mapping_version"), "mapping_version"),
            (lambda d: d.update(policy=[]), "policy"),
        ):
            bad = copy.deepcopy(doc)
            mutate(bad)
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                load_policy(json.dumps(bad).encode())

        other = copy.deepcopy(reference)
        other["mapping_version"] = "other-mapping-v1"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            load_policy(json.dumps(other).encode())

    def test_invalid_policy_rules(self):
        doc = load_independent()

        def rule(policy, rule_id):
            return next(r for r in policy["comparability_rules"] if r["id"] == rule_id)

        def mutations():
            def duplicate_rule(p):
                p["comparability_rules"].append(
                    copy.deepcopy(p["comparability_rules"][0])
                )

            def missing_rule(p):
                p["comparability_rules"] = [
                    r for r in p["comparability_rules"] if r["id"] != "S07"
                ]

            def unknown_rule(p):
                extra = copy.deepcopy(p["comparability_rules"][0])
                extra["id"] = "S99"
                p["comparability_rules"].append(extra)

            def wrong_scope(p):
                rule(p, "P01")["scope"] = "any"

            def wrong_class(p):
                rule(p, "P05")["comparability"] = "sign_order_only"

            def uncatalogued_code(p):
                rule(p, "P01")["reason_codes"] = ["unknown_reason"]

            def orphan_code(p):
                p["reason_codes"]["unused_reason"] = "Never cited."

            def duplicate_code(p):
                rule(p, "P01")["reason_codes"] = [
                    "ambiguous_preference_reward_scopes",
                    "ambiguous_preference_reward_scopes",
                ]

            def missing_optional(p):
                rule(p, "P05").pop("optional_reason_codes")

            def repeated_optional(p):
                rule(p, "P05")["optional_reason_codes"] = ["preference_order_verified"]

            def nonpositive_scale(p):
                p["conversion"]["canonical_unit_scale"] = 0

            def duplicate_scale_keys(p):
                p["conversion"]["canonical_unit_usd"] = 1

            def same_unit_fields(p):
                p["conversion"]["text_unit_field"] = "scale_factor"

            def bad_pattern(p):
                p["conversion"]["unit_pattern"] = "("

            def pattern_without_group(p):
                p["conversion"]["unit_pattern"] = "calibrated"

            def external_calibration(p):
                p["conversion"]["external_calibration"] = []

            def missing_declaration_pattern(p):
                p["conversion"].pop("unit_declaration_pattern")

            def bad_calibration_code(p):
                p["conversion"]["calibration_reason_code"] = "unknown_reason"

            def calibration_code_not_optional(p):
                p["conversion"]["calibration_reason_code"] = (
                    "reward_arithmetic_verified"
                )

            def unrelated_optional_code(p):
                p["conversion"].pop("calibration_reason_code")
                p["reason_codes"]["other_optional"] = "Unrelated code."
                rule(p, "P05")["optional_reason_codes"].insert(0, "other_optional")

            def canonical_under_preference(p):
                p["canonical_scope"] = "/chosen/reward_components"

            def canonical_not_reward_key(p):
                p["canonical_scope"] = "/score"

            def preference_not_reward_key(p):
                p["preference_scope"]["preferred"] = "/chosen/score"

            def structured_not_reserved(p):
                p["arithmetic"]["non_component_keys"]["unit_calibration"].remove(
                    "scale_factor"
                )

            def text_not_reserved(p):
                p["arithmetic"]["non_component_keys"]["unit_calibration"].remove(
                    "scale"
                )

            def structured_is_reserved(p):
                p["conversion"]["structured_unit_field"] = "total"

            def bad_factor_formula(p):
                p["conversion"]["conversion_factor"] = (
                    "source_scale_factor * canonical_unit_scale"
                )

            def bad_value_formula(p):
                p["conversion"]["canonical_value"] = "source_total / conversion_factor"

            def wrong_aggregation(p):
                p["conversion"]["aggregation"] = "affine"

            def nonpositive_tolerance(p):
                p["arithmetic"]["default_tolerance"] = 0

            def wrong_total(p):
                p["arithmetic"]["non_component_keys"]["declared_total"] = ["score"]

            def missing_units_key(p):
                p["arithmetic"]["non_component_keys"]["unit_calibration"].remove(
                    "weights"
                )

            def nested_not_container(p):
                p["arithmetic"]["nested_component_key"] = "nope"

            def alias_overlap(p):
                p["arithmetic"]["weight_aliases"]["task"].append("safety")

            def alias_missing_self(p):
                p["arithmetic"]["weight_aliases"]["task"].remove("task")

            def bad_rounding_pattern(p):
                p["arithmetic"]["rounding_declaration_pattern"] = "\\d+"

            def missing_method(p):
                p["arithmetic"]["methods"].pop("no_numeric_total")

            def annotation_is_reward_key(p):
                p["annotation_field"] = "reward"

            def bad_pointer(p):
                p["canonical_scope"] = "reward_components"

            def bad_relation(p):
                p["preference_scope"]["relation"] = "preferred_lt_dispreferred"

            def same_pointers(p):
                p["preference_scope"]["dispreferred"] = p["preference_scope"][
                    "preferred"
                ]

            def same_root(p):
                p["preference_scope"]["preferred"] = "/chosen/a"
                p["preference_scope"]["dispreferred"] = "/chosen/b"

            def empty_dispositions(p):
                p["component_dispositions"] = {}

            def missing_class(p):
                p["comparability_classes"].pop("sign_order_only")

            def bad_reason_name(p):
                p["reason_codes"]["Bad-Code"] = "Invalid code format."

            def duplicate_reward_key(p):
                p["reward_keys"].append(p["reward_keys"][0])

            yield "duplicate rule", duplicate_rule
            yield "missing rule", missing_rule
            yield "unknown rule", unknown_rule
            yield "wrong scope", wrong_scope
            yield "wrong class", wrong_class
            yield "uncatalogued code", uncatalogued_code
            yield "orphan code", orphan_code
            yield "duplicate code", duplicate_code
            yield "missing optional", missing_optional
            yield "repeated optional", repeated_optional
            yield "nonpositive scale", nonpositive_scale
            yield "duplicate scale keys", duplicate_scale_keys
            yield "same unit fields", same_unit_fields
            yield "bad pattern", bad_pattern
            yield "pattern without group", pattern_without_group
            yield "external calibration", external_calibration
            yield "missing declaration pattern", missing_declaration_pattern
            yield "bad calibration code", bad_calibration_code
            yield "calibration code not optional", calibration_code_not_optional
            yield "unrelated optional code", unrelated_optional_code
            yield "canonical under preference", canonical_under_preference
            yield "canonical not reward key", canonical_not_reward_key
            yield "preference not reward key", preference_not_reward_key
            yield "structured not reserved", structured_not_reserved
            yield "text not reserved", text_not_reserved
            yield "structured is reserved", structured_is_reserved
            yield "bad factor formula", bad_factor_formula
            yield "bad value formula", bad_value_formula
            yield "wrong aggregation", wrong_aggregation
            yield "nonpositive tolerance", nonpositive_tolerance
            yield "wrong total", wrong_total
            yield "missing units key", missing_units_key
            yield "nested not container", nested_not_container
            yield "alias overlap", alias_overlap
            yield "alias missing self", alias_missing_self
            yield "bad rounding pattern", bad_rounding_pattern
            yield "missing method", missing_method
            yield "annotation is reward key", annotation_is_reward_key
            yield "bad pointer", bad_pointer
            yield "bad relation", bad_relation
            yield "same pointers", same_pointers
            yield "same root", same_root
            yield "empty dispositions", empty_dispositions
            yield "missing class", missing_class
            yield "bad reason name", bad_reason_name
            yield "duplicate reward key", duplicate_reward_key

        for name, mutate in mutations():
            bad = copy.deepcopy(doc)
            mutate(bad["policy"])
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_policy(json.dumps(bad).encode())


if __name__ == "__main__":
    unittest.main()
