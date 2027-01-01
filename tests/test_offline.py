import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from reward_ontology import extract, load_policy, parse, restore

EXAMPLE = Path("examples/policy.json")
POLICY = load_policy(EXAMPLE.read_bytes())["policy"]


def run_cli(policy, path):
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "reward_ontology",
                "--policy",
                str(policy),
                str(path),
            ]
        )
    )


class Offline(unittest.TestCase):
    def test_example(self):
        path = Path("examples/sample.jsonl")
        data = run_cli(EXAMPLE, path)
        self.assertEqual(data["mapping_version"], "reward-mapping-v1")
        file = data["files"][0]
        self.assertEqual(
            [r["classification"]["rule_id"] for r in file["records"]],
            ["S08", "P08", "S02"],
        )
        self.assertEqual(
            file["records"][0]["classification"]["magnitudes"],
            {"/reward_components": "1"},
        )
        for i, (row, entry) in enumerate(
            zip(path.read_bytes().splitlines(), file["records"], strict=True), 1
        ):
            location = {"file": path.name, "file_sha256": file["sha256"], "line": i}
            self.assertEqual(restore(entry, POLICY, location), json.loads(row))

    def test_integrity(self):
        src = {"a~/": [{"reward": {"reward": 5}}]}
        entry = extract(src, POLICY, 1)
        self.assertEqual(restore(entry, POLICY, 1), src)
        self.assertEqual(entry["classification"]["rule_id"], "S01")
        entry["sidecar"]["rewards"]["/a~0~1/0/reward"]["reward"] = 6
        with self.assertRaises(ValueError):
            restore(entry, POLICY, 1)
        entry["sidecar"] = extract(src, POLICY, 2)["sidecar"]
        with self.assertRaises(ValueError):
            restore(entry, POLICY, 1)
        entry = extract(src, POLICY, 1)
        entry["record"]["a~/"][0]["reward"] = 7
        with self.assertRaises(ValueError):
            restore(entry, POLICY, 1)

    def test_rejections(self):
        for bad in (b'{"x":0,"x":1}', b"NaN", b"1e500", b"0.1234567890123456789"):
            with self.assertRaises(ValueError):
                parse(bad)
        with self.assertRaises(ValueError):
            load_policy(EXAMPLE.read_bytes().replace(b"10000", b"10001"))
        for source in ([], {"reward_training": None}):
            with self.assertRaises(ValueError):
                extract(source, POLICY, 1)

    def test_calibrated_order(self):
        def arm(total, unit):
            return {
                "reward_components": {
                    "total": total,
                    "task": total,
                    "unit_usd": unit,
                    "units": "risk-adjusted",
                }
            }

        src = {"chosen": arm(3, 1), "rejected": arm(2, 2)}
        self.assertEqual(extract(src, POLICY, 1)["classification"]["rule_id"], "P04")
        src["chosen"]["reward_components"]["unit_usd"] = 3
        self.assertEqual(extract(src, POLICY, 1)["classification"]["rule_id"], "P05")

    def test_arithmetic(self):
        reward = {
            "total": 0.3,
            "weights": {"task": 0.5},
            "components": {"task_progress": {"value": 0.61}},
        }

        def rule():
            return extract({"reward_components": reward}, POLICY, 1)["classification"][
                "rule_id"
            ]

        self.assertEqual(rule(), "S03")
        reward["rounding_decimals"] = 2
        self.assertEqual(rule(), "S07")
        reward["components"]["task_progress"] = True
        self.assertEqual(rule(), "S04")

    @unittest.skipUnless(
        os.environ.get("FACTORY_ROOT"), "optional local Factory checkout"
    )
    def test_factory(self):
        root = Path(os.environ["FACTORY_ROOT"]).resolve()
        fixtures = root / "tests/fixtures/reward-ontology"
        mapping = root / "schemas/reward-ontology-v1.mapping.json"
        data = run_cli(mapping, fixtures)
        # Import the reference only after running the standalone CLI.
        sys.path.insert(0, str(root))
        self.addCleanup(sys.path.pop, 0)
        from pipelines.curate_rewards import parse_finite_json_float
        from pipelines.reward_document import curate_record

        self.assertEqual(len(data["files"]), 5)
        count = 0
        rules = set()
        for file in data["files"]:
            path = fixtures / file["file"]
            rows = path.read_bytes().splitlines()
            for line, (row, entry) in enumerate(
                zip(rows, file["records"], strict=True), 1
            ):
                location = {
                    "file": path.name,
                    "file_sha256": file["sha256"],
                    "line": line,
                }
                source = json.loads(row, parse_float=parse_finite_json_float)
                _, reference = curate_record(
                    source, source_path=path.name, source_line=line
                )
                actual = entry["classification"]
                rules.add(actual["rule_id"])
                self.assertEqual(
                    {k: actual[k] for k in ("comparability", "reason_codes")},
                    reference["classification"],
                    location,
                )
                self.assertEqual(
                    entry["source_sha256"],
                    reference["source"]["record_sha256"],
                    location,
                )
                self.assertEqual(
                    restore(entry, POLICY, location), json.loads(row), location
                )
                count += 1
        self.assertEqual(count, 28)
        self.assertEqual(rules, {r["id"] for r in POLICY["comparability_rules"]})
