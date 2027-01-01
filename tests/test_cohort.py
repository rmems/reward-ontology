import copy
import json
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from reward_ontology import (
    CohortError,
    build_cohort,
    format_magnitudes,
    load_policy,
    numeric_cohort,
    parse_magnitudes,
    report,
    restore,
)

EXAMPLE = Path("examples/policy.json")
POLICY = load_policy(EXAMPLE.read_bytes())["policy"]
BUCKETS = ("comparable", "order_only", "excluded")

# Factory 94f7a20a reference classification for the five historical fixtures.
EXPECTED_FIXTURE_SPLIT = {
    "bridge-r02-001": ("excluded", "S02", ["noncanonical_reward_scope"]),
    "bridge-r02-002": ("excluded", "S01", ["multiple_reward_scopes"]),
    "code-r02-001": ("excluded", "S07", ["magnitude_calibration_missing"]),
    "code-r02-002": ("excluded", "S02", ["noncanonical_reward_scope"]),
    "code-r02-003": ("excluded", "S01", ["multiple_reward_scopes"]),
    "code-r02-004": ("excluded", "R00", ["no_source_reward"]),
    "ffpc-r02-001": (
        "comparable",
        "P05",
        [
            "preference_order_verified",
            "reward_arithmetic_verified",
            "explicit_usd_unit_calibration",
        ],
    ),
    "ffpc-r02-002": (
        "comparable",
        "P05",
        [
            "preference_order_verified",
            "reward_arithmetic_verified",
            "explicit_usd_unit_calibration",
        ],
    ),
    "ffpc-r02-003": (
        "order_only",
        "P07",
        ["preference_order_verified", "magnitude_calibration_incomplete"],
    ),
    "ffpc-r02-004": (
        "order_only",
        "P08",
        ["preference_order_verified", "magnitude_calibration_missing"],
    ),
    "ffpc-r02-005": (
        "order_only",
        "P06",
        ["preference_order_verified", "magnitude_calibration_conflict"],
    ),
    "ffpc-r02-006": ("excluded", "P04", ["reward_order_conflicts_with_preference"]),
    "ffpc-r02-007": ("excluded", "P02", ["reward_arithmetic_mismatch"]),
    "ffpc-r02-008": ("excluded", "P03", ["unsupported_reward_layout"]),
    "ffpc-r02-009": ("excluded", "P01", ["ambiguous_preference_reward_scopes"]),
    "swarm-r02-001": ("excluded", "S07", ["magnitude_calibration_missing"]),
    "swarm-r02-002": ("excluded", "S07", ["magnitude_calibration_missing"]),
    "swarm-r02-003": ("excluded", "S01", ["multiple_reward_scopes"]),
    "swarm-r02-004": ("excluded", "S04", ["unsupported_reward_layout"]),
    "swarm-r02-005": ("excluded", "S04", ["unsupported_reward_layout"]),
    "thal-r02-001": ("excluded", "S07", ["magnitude_calibration_missing"]),
    "thal-r02-002": (
        "comparable",
        "S08",
        ["reward_arithmetic_verified", "explicit_usd_unit_calibration"],
    ),
    "thal-r02-003": ("excluded", "S06", ["magnitude_semantics_missing"]),
    "thal-r02-004": ("excluded", "S05", ["magnitude_calibration_conflict"]),
    "thal-r02-005": ("excluded", "S03", ["reward_arithmetic_mismatch"]),
    "thal-r02-006": ("excluded", "S07", ["magnitude_calibration_missing"]),
    "thal-r02-007": ("excluded", "S04", ["unsupported_reward_layout"]),
    "thal-r02-008": ("excluded", "S04", ["unsupported_reward_layout"]),
}


def build_report(records):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "mini.jsonl"
        lines = [json.dumps(record, allow_nan=False) for record in records]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        data = report(EXAMPLE, path)
    return data


def summary(cohort):
    result = {}
    for bucket in BUCKETS:
        for member in cohort[bucket]:
            record_id = member["record_id"]
            if record_id in result:
                raise AssertionError(f"duplicate record id {record_id!r}")
            result[record_id] = (
                bucket,
                member["rule_id"],
                member["reason_codes"],
            )
    return result


class Cohort(unittest.TestCase):
    def test_sample_partition(self):
        data = report(EXAMPLE, Path("examples/sample.jsonl"))
        cohort = build_cohort(data)
        self.assertEqual(
            cohort["counts"], {"comparable": 1, "order_only": 1, "excluded": 1}
        )
        self.assertEqual(sum(cohort["counts"].values()), 3)
        self.assertEqual(
            summary(cohort),
            {
                "parcel": (
                    "comparable",
                    "S08",
                    ["reward_arithmetic_verified", "explicit_usd_unit_calibration"],
                ),
                "route": (
                    "order_only",
                    "P08",
                    ["preference_order_verified", "magnitude_calibration_missing"],
                ),
                "inspection": ("excluded", "S02", ["noncanonical_reward_scope"]),
            },
        )
        self.assertEqual(
            cohort["comparable"][0]["magnitudes"], {"/reward_components": "1"}
        )
        self.assertNotIn("magnitudes", cohort["order_only"][0])
        self.assertNotIn("magnitudes", cohort["excluded"][0])
        self.assertEqual(
            [member["location"]["line"] for member in cohort["comparable"]], [1]
        )
        self.assertEqual(
            [member["location"]["line"] for member in cohort["order_only"]], [2]
        )
        self.assertEqual(
            [member["location"]["line"] for member in cohort["excluded"]], [3]
        )
        selected = numeric_cohort(cohort, ["parcel"])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["record_id"], "parcel")
        self.assertEqual(selected[0]["magnitudes"], {"/reward_components": Decimal(1)})
        by_location = numeric_cohort(cohort, ["sample.jsonl:1"])
        self.assertEqual(by_location, selected)

    def test_mixed_cohort_rejected(self):
        data = report(EXAMPLE, Path("examples/sample.jsonl"))
        cohort = build_cohort(data)
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort)
        error = ctx.exception
        self.assertEqual(len(error.rejected), 2)
        self.assertEqual(
            [member["record_id"] for member in error.rejected],
            ["route", "inspection"],
        )
        message = str(error)
        self.assertIn(
            "cannot build a numeric cohort: 2 of 3 selected records "
            "lack comparable magnitudes",
            message,
        )
        self.assertIn(
            "route (sample.jsonl:2): sign_order_only via P08 "
            "[preference_order_verified, magnitude_calibration_missing]",
            message,
        )
        self.assertIn(
            "inspection (sample.jsonl:3): exclude_from_reward_training via S02 "
            "[noncanonical_reward_scope]",
            message,
        )
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort, ["parcel", "route"])
        self.assertEqual(len(ctx.exception.rejected), 1)
        self.assertEqual(ctx.exception.rejected[0]["record_id"], "route")
        self.assertIn("1 of 2 selected records lack", str(ctx.exception))

    def test_selection_errors(self):
        data = report(EXAMPLE, Path("examples/sample.jsonl"))
        cohort = build_cohort(data)
        cases = [
            (["missing"], "unknown record selection 'missing'"),
            (["parcel", "parcel"], "duplicate record selection 'parcel'"),
            (
                ["parcel", "sample.jsonl:1"],
                "duplicate record selection 'sample.jsonl:1'",
            ),
            ([], "selection is empty"),
            ("parcel", "selection must be a list"),
            (123, "selection must be a list"),
            (iter(["parcel"]), "selection must be a list"),
            ([1], "invalid selection key 1"),
        ]
        for selected, message in cases:
            with self.subTest(selected=selected):
                with self.assertRaises(CohortError) as ctx:
                    numeric_cohort(cohort, selected)
                self.assertIn(message, str(ctx.exception))
        for bad in ({}, {"comparable": []}, {"comparable": [], "order_only": []}):
            with self.subTest(cohort=bad), self.assertRaises(CohortError):
                numeric_cohort(bad)

    def test_rejections_and_reasons(self):
        records = [
            {
                "id": "unknown-units",
                "reward_components": {
                    "task_progress": 2,
                    "total": 2,
                    "units": "2.0 reward tokens",
                },
            },
            {
                "id": "uncalibrated",
                "reward_components": {"task_progress": 1, "total": 1},
            },
            {
                "id": "order-only",
                "chosen": {"reward_components": {"task_progress": 2, "total": 2}},
                "rejected": {"reward_components": {"task_progress": 1, "total": 1}},
            },
            {
                "id": "bad-total",
                "reward_components": {
                    "task_progress": 2,
                    "total": 3,
                    "unit_usd": 10000,
                    "units": "risk-adjusted",
                },
            },
            {
                "id": "bad-pair",
                "chosen": {"reward_components": {"task_progress": 2, "total": 4}},
                "rejected": {"reward_components": {"task_progress": 1, "total": 1}},
            },
            {
                "id": "multi",
                "reward_components": {"task_progress": 1, "total": 1},
                "other": {"reward_components": {"task_progress": 1, "total": 1}},
            },
            {
                "id": "multi-pair",
                "chosen": {"reward_components": {"task_progress": 2, "total": 2}},
                "rejected": {"reward_components": {"task_progress": 1, "total": 1}},
                "future_outcome": {
                    "reward_components": {"task_progress": 0.5, "total": 0.5}
                },
            },
            {
                "id": "nominal",
                "reward_components": {
                    "task_progress": 2,
                    "total": 2,
                    "unit_usd": 10000,
                    "units": "1.0 = $10,000 nominal booked revenue",
                },
            },
            {
                "id": "conflict",
                "reward_components": {
                    "task_progress": 2,
                    "total": 2,
                    "unit_usd": 10000,
                    "units": "1.0 = $20,000; risk-adjusted",
                },
            },
        ]
        data = build_report(records)
        cohort = build_cohort(data)
        self.assertEqual(len(summary(cohort)), len(records))
        self.assertEqual(
            cohort["counts"], {"comparable": 0, "order_only": 1, "excluded": 8}
        )
        self.assertEqual(
            summary(cohort),
            {
                "unknown-units": (
                    "excluded",
                    "S07",
                    ["magnitude_calibration_missing"],
                ),
                "uncalibrated": (
                    "excluded",
                    "S07",
                    ["magnitude_calibration_missing"],
                ),
                "order-only": (
                    "order_only",
                    "P08",
                    ["preference_order_verified", "magnitude_calibration_missing"],
                ),
                "bad-total": (
                    "excluded",
                    "S03",
                    ["reward_arithmetic_mismatch"],
                ),
                "bad-pair": (
                    "excluded",
                    "P02",
                    ["reward_arithmetic_mismatch"],
                ),
                "multi": (
                    "excluded",
                    "S01",
                    ["multiple_reward_scopes"],
                ),
                "multi-pair": (
                    "excluded",
                    "P01",
                    ["ambiguous_preference_reward_scopes"],
                ),
                "nominal": (
                    "excluded",
                    "S06",
                    ["magnitude_semantics_missing"],
                ),
                "conflict": (
                    "excluded",
                    "S05",
                    ["magnitude_calibration_conflict"],
                ),
            },
        )
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort)
        error = ctx.exception
        self.assertEqual(len(error.rejected), len(records))
        self.assertEqual(
            [
                member["record_id"]
                for member in sorted(
                    error.rejected, key=lambda member: member["location"]["line"]
                )
            ],
            [record["id"] for record in records],
        )
        message = str(error)
        self.assertIn(
            f"cannot build a numeric cohort: {len(records)} of {len(records)} "
            "selected records lack comparable magnitudes",
            message,
        )
        for member in error.rejected:
            self.assertIn(
                f"{member['record_id']} (mini.jsonl:{member['location']['line']})",
                message,
            )
            self.assertIn(member["rule_id"], message)
            self.assertIn(member["reason_codes"][0], message)
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort, ["order-only"])
        message = str(ctx.exception)
        self.assertIn("1 of 1 selected record lacks comparable magnitudes", message)
        self.assertIn("P08 [preference_order_verified", message)

    def test_exact_decimal_round_trips(self):
        big = 10**20 + 1
        records = [
            {
                "id": "big",
                "reward_components": {
                    "task_progress": big,
                    "total": big,
                    "unit_usd": 3,
                    "units": "risk-adjusted",
                },
            },
            {
                "id": "decimal",
                "chosen": {
                    "reward_components": {
                        "task_progress": 0.1,
                        "safety": 0.2,
                        "total": 0.3,
                        "unit_usd": 1,
                        "units": "risk-adjusted",
                    }
                },
                "rejected": {
                    "reward_components": {
                        "task_progress": -0.1,
                        "total": -0.1,
                        "unit_usd": 1,
                        "units": "risk-adjusted",
                    }
                },
            },
            {
                "id": "exact",
                "reward_components": {
                    "task_progress": 3.11,
                    "total": 3.11,
                    "unit_usd": 20000,
                    "units": "risk-adjusted",
                },
            },
        ]
        data = build_report(records)
        cohort = build_cohort(data)
        self.assertEqual(
            cohort["counts"], {"comparable": 3, "order_only": 0, "excluded": 0}
        )
        numeric = numeric_cohort(cohort)
        self.assertEqual(
            [member["record_id"] for member in numeric],
            ["big", "decimal", "exact"],
        )
        by_id = {member["record_id"]: member for member in numeric}
        self.assertEqual(set(by_id), {"big", "decimal", "exact"})
        expected = {
            "big": {"/reward_components": Decimal(big) * Decimal(3) / Decimal(10000)},
            "decimal": {
                "/chosen/reward_components": Decimal("0.3")
                * Decimal(1)
                / Decimal(10000),
                "/rejected/reward_components": Decimal("-0.1")
                * Decimal(1)
                / Decimal(10000),
            },
            "exact": {
                "/reward_components": Decimal("3.11") * Decimal(20000) / Decimal(10000)
            },
        }
        self.assertEqual(
            expected["big"]["/reward_components"], Decimal("30000000000000000.0003")
        )
        self.assertEqual(
            expected["decimal"]["/chosen/reward_components"], Decimal("0.00003")
        )
        self.assertEqual(expected["exact"]["/reward_components"], Decimal("6.22"))
        for member in numeric:
            record_id = member["record_id"]
            self.assertEqual(member["magnitudes"], expected[record_id])
            original = next(
                item["magnitudes"]
                for item in cohort["comparable"]
                if item["record_id"] == record_id
            )
            formatted = format_magnitudes(member["magnitudes"])
            self.assertEqual(formatted, original)
            serialized = json.loads(json.dumps(formatted, allow_nan=False))
            self.assertEqual(serialized, original)
            self.assertEqual(parse_magnitudes(serialized), member["magnitudes"])
            for value in member["magnitudes"].values():
                self.assertEqual(Decimal(str(value)).as_tuple(), value.as_tuple())
                self.assertEqual(Decimal(str(value)), value)
        entries = data["files"][0]["records"]
        for entry, record in zip(entries, records, strict=True):
            location = entry["sidecar"]["location"]
            self.assertEqual(restore(entry, POLICY, location), record)

    def test_id_equal_to_location_key(self):
        record = {
            "id": "mini.jsonl:1",
            "reward_components": {
                "task_progress": 1,
                "total": 1,
                "unit_usd": 10000,
                "units": "risk-adjusted",
            },
        }
        data = build_report([record])
        cohort = build_cohort(data)
        self.assertEqual(cohort["counts"]["comparable"], 1)
        selected = numeric_cohort(cohort, ["mini.jsonl:1"])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["record_id"], "mini.jsonl:1")
        self.assertEqual(selected[0]["magnitudes"], {"/reward_components": Decimal(1)})
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort, ["mini.jsonl:1", "mini.jsonl:1"])
        self.assertIn("duplicate record selection", str(ctx.exception))
        duplicate_cohort = build_cohort(
            build_report(
                [
                    dict(record, id="shared"),
                    dict(record, id="shared"),
                ]
            )
        )
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(duplicate_cohort, ["shared"])
        self.assertIn("ambiguous record selection 'shared'", str(ctx.exception))
        selected = numeric_cohort(duplicate_cohort, ["mini.jsonl:1", "mini.jsonl:2"])
        self.assertEqual(len(selected), 2)

    def test_validation(self):
        data = report(EXAMPLE, Path("examples/sample.jsonl"))
        entry = data["files"][0]["records"][0]
        unknown = copy.deepcopy(entry)
        unknown["classification"]["comparability"] = "not-a-class"
        with self.assertRaisesRegex(ValueError, "unknown comparability class"):
            build_cohort({"files": [{"records": [unknown]}]})
        missing = copy.deepcopy(entry)
        del missing["classification"]["magnitudes"]
        with self.assertRaisesRegex(ValueError, "lacks canonical magnitudes"):
            build_cohort({"files": [{"records": [missing]}]})
        for bad in ("01", "1e3", "NaN", " 1", 1, None):
            with self.subTest(bad=bad), self.assertRaises(CohortError):
                parse_magnitudes({"/reward_components": bad})
        with self.assertRaises(CohortError):
            parse_magnitudes({})
        with self.assertRaises(CohortError):
            parse_magnitudes({"": "1"})
        for reasons in ([], [123], ["ok", 123], "reason"):
            with self.subTest(reasons=reasons):
                invalid = copy.deepcopy(entry)
                invalid["classification"]["reason_codes"] = reasons
                with self.assertRaisesRegex(ValueError, "lacks valid reason codes"):
                    build_cohort({"files": [{"records": [invalid]}]})
        noncanonical = copy.deepcopy(entry)
        noncanonical["classification"]["magnitudes"]["/reward_components"] = "01"
        with self.assertRaises(CohortError):
            build_cohort({"files": [{"records": [noncanonical]}]})
        with self.assertRaises(CohortError):
            format_magnitudes({"/reward_components": 1})
        with self.assertRaises(CohortError):
            format_magnitudes({})
        with self.assertRaises(TypeError):
            build_cohort({"files": "nope"})
        with self.assertRaises(TypeError):
            build_cohort({"files": [{"records": ["nope"]}]})
        no_location = copy.deepcopy(entry)
        del no_location["sidecar"]
        with self.assertRaises(TypeError):
            build_cohort({"files": [{"records": [no_location]}]})

    @unittest.skipUnless(
        os.environ.get("FACTORY_ROOT"), "optional local Factory checkout"
    )
    def test_factory_fixture_split(self):
        root = Path(os.environ["FACTORY_ROOT"]).resolve()
        fixtures = root / "tests/fixtures/reward-ontology"
        data = report(EXAMPLE, fixtures)
        cohort = build_cohort(data)
        self.assertEqual(
            cohort["counts"], {"comparable": 3, "order_only": 3, "excluded": 22}
        )
        self.assertEqual(sum(cohort["counts"].values()), 28)
        self.assertEqual(summary(cohort), EXPECTED_FIXTURE_SPLIT)
        locations = set()
        for bucket in BUCKETS:
            for member in cohort[bucket]:
                location = member["location"]
                locations.add((location["file"], location["line"]))
        self.assertEqual(len(locations), 28)
        total = sum(len(file["records"]) for file in data["files"])
        self.assertEqual(total, 28)
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort)
        error = ctx.exception
        self.assertEqual(len(error.rejected), 25)
        self.assertEqual(
            {member["record_id"] for member in error.rejected},
            set(EXPECTED_FIXTURE_SPLIT)
            - {"ffpc-r02-001", "ffpc-r02-002", "thal-r02-002"},
        )
        message = str(error)
        self.assertIn(
            "cannot build a numeric cohort: 25 of 28 selected records "
            "lack comparable magnitudes",
            message,
        )
        self.assertIn(
            "ffpc-r02-003 (ffpc-preferences.jsonl:3): sign_order_only via P07 "
            "[preference_order_verified, magnitude_calibration_incomplete]",
            message,
        )
        self.assertIn(
            "bridge-r02-001 (bridge-pairs.jsonl:1): "
            "exclude_from_reward_training via S02 [noncanonical_reward_scope]",
            message,
        )
        selected = numeric_cohort(
            cohort, ["ffpc-r02-001", "ffpc-r02-002", "thal-r02-002"]
        )
        self.assertEqual(
            [member["record_id"] for member in selected],
            ["ffpc-r02-001", "ffpc-r02-002", "thal-r02-002"],
        )
        self.assertEqual(
            {
                member["record_id"]: format_magnitudes(member["magnitudes"])
                for member in selected
            },
            {
                "ffpc-r02-001": {
                    "/chosen/reward_components": "6.22",
                    "/rejected/reward_components": "-9.88",
                },
                "ffpc-r02-002": {
                    "/chosen/reward_components": "1.816",
                    "/rejected/reward_components": "1.096",
                },
                "thal-r02-002": {"/reward_components": "2.76"},
            },
        )
        by_location = numeric_cohort(cohort, ["thalamic-trajectories.jsonl:2"])
        self.assertEqual(by_location, [selected[2]])
        with self.assertRaises(CohortError) as ctx:
            numeric_cohort(cohort, ["ffpc-r02-001", "ffpc-r02-004"])
        self.assertEqual(len(ctx.exception.rejected), 1)
        self.assertEqual(ctx.exception.rejected[0]["record_id"], "ffpc-r02-004")
        entries = {}
        for file in data["files"]:
            for entry in file["records"]:
                entries[entry["record"]["id"]] = entry
        for member in selected:
            entry = entries[member["record_id"]]
            original = json.loads(
                (fixtures / member["location"]["file"])
                .read_bytes()
                .splitlines()[member["location"]["line"] - 1]
            )
            self.assertEqual(
                restore(entry, POLICY, entry["sidecar"]["location"]), original
            )


if __name__ == "__main__":
    unittest.main()
