import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from reward_ontology import canonical, digest, load_policy, restore
from reward_ontology.compat import build_export, compatibility_report, normalized_json
from reward_ontology.standins import load_standin_policy

REFERENCE_POLICY = Path("examples/policy.json")
INDEPENDENT_POLICY = Path("examples/compatibility/independent_policy.json")
REFERENCE_INPUT = Path("examples/compatibility/reference.jsonl")
INDEPENDENT_INPUT = Path("examples/compatibility/independent.jsonl")


def run_cli(reference_policy, reference_input, independent_policy, independent_input):
    return subprocess.check_output(
        [
            sys.executable,
            "-m",
            "reward_ontology.compat",
            "--reference",
            str(reference_policy),
            str(reference_input),
            "--independent",
            str(independent_policy),
            str(independent_input),
        ]
    )


def build(
    reference_policy=REFERENCE_POLICY,
    reference_input=REFERENCE_INPUT,
    independent_policy=INDEPENDENT_POLICY,
    independent_input=INDEPENDENT_INPUT,
):
    return compatibility_report(
        build_export(reference_policy, reference_input, producer="reference"),
        build_export(independent_policy, independent_input, producer="independent"),
    )


def write_temp(tmp, name, content):
    path = Path(tmp) / name
    path.write_text(content)
    return path


class Compatibility(unittest.TestCase):
    def test_example_report(self):
        raw = run_cli(
            REFERENCE_POLICY,
            REFERENCE_INPUT,
            INDEPENDENT_POLICY,
            INDEPENDENT_INPUT,
        )
        data = json.loads(raw)
        self.assertEqual(data["report_version"], "reward-compatibility-v1")
        reference = data["producers"]["reference"]
        independent = data["producers"]["independent"]
        self.assertEqual(
            reference["admission"],
            {"admitted": True, "reason_codes": ["schema_verified"]},
        )
        self.assertEqual(
            independent["admission"],
            {"admitted": True, "reason_codes": ["schema_verified"]},
        )
        self.assertEqual(
            reference["counts"], {"comparable": 2, "rank_only": 1, "excluded": 1}
        )
        self.assertEqual(
            independent["counts"], {"comparable": 2, "rank_only": 1, "excluded": 1}
        )
        policy = load_policy(REFERENCE_POLICY.read_bytes())["policy"]
        self.assertEqual(reference["policy"]["identifier"], "reward-mapping-v1")
        self.assertEqual(
            reference["policy"]["policy_sha256"], digest(canonical(policy))
        )
        self.assertEqual(independent["policy"]["identifier"], "independent-0-100")
        self.assertEqual(independent["policy"]["version"], "1.0")
        self.assertEqual(
            independent["policy"]["mapping_version"], "independent-mapping-v1"
        )
        self.assertNotEqual(
            reference["policy"]["policy_sha256"],
            independent["policy"]["policy_sha256"],
        )
        self.assertEqual(
            [record["comparability"] for record in reference["records"]],
            ["comparable", "comparable", "rank_only", "excluded"],
        )
        self.assertEqual(reference["records"][2]["rule_id"], "P08")
        self.assertEqual(
            reference["records"][2]["reason_codes"],
            ["preference_order_verified", "magnitude_calibration_missing"],
        )
        self.assertEqual(independent["records"][3]["rule_id"], "S05")
        self.assertEqual(
            independent["records"][3]["reason_codes"],
            ["magnitude_calibration_conflict"],
        )
        self.assertEqual(
            reference["reason_codes"],
            {
                "explicit_usd_unit_calibration": 2,
                "magnitude_calibration_missing": 1,
                "preference_order_verified": 2,
                "reward_arithmetic_mismatch": 1,
                "reward_arithmetic_verified": 2,
            },
        )
        self.assertEqual(
            data["comparison"],
            {"comparable": True, "reason_codes": ["canonical_units_match"]},
        )

    def test_reproducible_normalized_report(self):
        args = (
            REFERENCE_POLICY,
            REFERENCE_INPUT,
            INDEPENDENT_POLICY,
            INDEPENDENT_INPUT,
        )
        first = run_cli(*args)
        second = run_cli(*args)
        self.assertEqual(first, second)
        data = json.loads(first)
        body = {key: value for key, value in data.items() if key != "report_digest"}
        self.assertEqual(data["report_digest"], digest(canonical(body)))
        self.assertEqual(normalized_json(data) + "\n", first.decode())
        self.assertEqual(normalized_json(build()) + "\n", first.decode())

    def test_mismatched_schema(self):
        doc = json.loads(INDEPENDENT_POLICY.read_text())
        doc["ontology_version"] = "reward-ontology-v2"
        with tempfile.TemporaryDirectory() as tmp:
            policy = write_temp(tmp, "policy.json", json.dumps(doc))
            report = build(independent_policy=policy)
        independent = report["producers"]["independent"]
        self.assertEqual(
            independent["admission"],
            {"admitted": False, "reason_codes": ["schema_mismatch"]},
        )
        self.assertIsNone(independent["counts"])
        self.assertIsNone(independent["reason_codes"])
        self.assertEqual(independent["records"], [])
        self.assertEqual(
            report["producers"]["reference"]["counts"],
            {"comparable": 2, "rank_only": 1, "excluded": 1},
        )
        self.assertEqual(
            report["comparison"],
            {"comparable": False, "reason_codes": ["schema_mismatch"]},
        )
        with tempfile.TemporaryDirectory() as tmp:
            bad_input = write_temp(
                tmp, "bad.jsonl", '{"reward_training":{"reward":5}}\n'
            )
            report = build(reference_input=bad_input)
        reference = report["producers"]["reference"]
        self.assertEqual(
            reference["admission"],
            {"admitted": False, "reason_codes": ["schema_mismatch"]},
        )
        self.assertIsNone(reference["counts"])
        self.assertEqual(
            report["comparison"],
            {"comparable": False, "reason_codes": ["schema_mismatch"]},
        )

    def test_altered_calibration(self):
        rows = [json.loads(line) for line in INDEPENDENT_INPUT.read_text().splitlines()]
        del rows[0]["reward_components"]["unit_usd"]
        del rows[0]["reward_components"]["units"]
        with tempfile.TemporaryDirectory() as tmp:
            altered = write_temp(
                tmp,
                "altered.jsonl",
                "".join(json.dumps(row) + "\n" for row in rows),
            )
            report = build(independent_input=altered)
        independent = report["producers"]["independent"]
        self.assertEqual(
            independent["counts"], {"comparable": 1, "rank_only": 1, "excluded": 2}
        )
        self.assertEqual(independent["records"][0]["rule_id"], "S07")
        self.assertEqual(
            independent["records"][0]["reason_codes"],
            ["magnitude_calibration_missing"],
        )
        doc = json.loads(INDEPENDENT_POLICY.read_text())
        doc["policy"]["conversion"]["canonical_unit"] = (
            "independent_score_0_100_risk_adjusted_delta"
        )
        with tempfile.TemporaryDirectory() as tmp:
            policy = write_temp(tmp, "policy.json", json.dumps(doc))
            report = build(independent_policy=policy)
        independent = report["producers"]["independent"]
        self.assertEqual(
            independent["counts"], {"comparable": 2, "rank_only": 1, "excluded": 1}
        )
        self.assertEqual(
            independent["canonical_unit"],
            "independent_score_0_100_risk_adjusted_delta",
        )
        self.assertEqual(
            report["comparison"],
            {"comparable": False, "reason_codes": ["calibration_mismatch"]},
        )

    def test_cross_policy_mixing(self):
        report = build(independent_policy=REFERENCE_POLICY)
        self.assertEqual(
            report["producers"]["independent"]["admission"],
            {"admitted": False, "reason_codes": ["cross_policy_mixing"]},
        )
        self.assertIsNone(report["producers"]["independent"]["counts"])
        self.assertEqual(
            report["comparison"],
            {"comparable": False, "reason_codes": ["cross_policy_mixing"]},
        )
        report = build(reference_policy=INDEPENDENT_POLICY)
        self.assertEqual(
            report["producers"]["reference"]["admission"],
            {"admitted": False, "reason_codes": ["cross_policy_mixing"]},
        )
        self.assertEqual(
            report["comparison"],
            {"comparable": False, "reason_codes": ["cross_policy_mixing"]},
        )

    def test_unknown_fields_restored(self):
        cases = (
            (
                "reference",
                REFERENCE_POLICY,
                REFERENCE_INPUT,
                load_policy(REFERENCE_POLICY.read_bytes())["policy"],
                (
                    (
                        ("producer_meta",),
                        {
                            "export": "ref-2027-01",
                            "operator": "offline",
                            "flags": ["keep"],
                        },
                    ),
                    (("reward_components", "provenance_tag"), "ref-a"),
                ),
            ),
            (
                "independent",
                INDEPENDENT_POLICY,
                INDEPENDENT_INPUT,
                load_standin_policy(INDEPENDENT_POLICY.read_bytes())["policy"],
                (
                    (
                        ("producer_meta",),
                        {
                            "export": "independent-2027-01",
                            "origin": {"vendor": "alpha", "scale": "0-100"},
                        },
                    ),
                    (("reward_components", "rubric"), "v2"),
                ),
            ),
        )
        for producer, policy_path, input_path, policy, unknown_paths in cases:
            with self.subTest(producer=producer):
                export = build_export(policy_path, input_path, producer=producer)
                self.assertTrue(export["admission"]["admitted"])
                rows = input_path.read_bytes().splitlines()
                for file in export["files"]:
                    for line, (row, entry) in enumerate(
                        zip(rows, file["records"], strict=True), 1
                    ):
                        location = {
                            "file": file["file"],
                            "file_sha256": file["sha256"],
                            "line": line,
                        }
                        restored = restore(entry, policy, location)
                        self.assertEqual(restored, json.loads(row))
                        if line == 1:
                            for path, expected in unknown_paths:
                                value = restored
                                for key in path:
                                    value = value[key]
                                self.assertEqual(value, expected)


if __name__ == "__main__":
    unittest.main()
