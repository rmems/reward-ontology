import hashlib
import json
import os
import subprocess
import sys
import unittest
from decimal import localcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from reward_ontology import extract, load_policy, parse, report, restore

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
        entry = extract(src, POLICY, 2)
        self.assertEqual(restore(entry, POLICY, 2), src)
        with self.assertRaises(ValueError):
            restore(entry, POLICY, 1)
        entry = extract(src, POLICY, 1)
        entry["record"]["a~/"][0]["reward"] = 7
        with self.assertRaises(ValueError):
            restore(entry, POLICY, 1)

    def test_text_unit_token(self):
        for token in ("1e4", "1.2.3", "1,00", "10k", "1_000", "1/2", "-5", "unknown"):
            with self.subTest(token=token):
                reward = {
                    "task": 1,
                    "total": 1,
                    "units": f"1 reward unit = USD {token} (risk-adjusted)",
                }
                for extra in ({}, {"unit_usd": 1}):
                    entry = extract({"reward_components": reward | extra}, POLICY, 1)
                    self.assertNotIn("magnitudes", entry["classification"])
        reward = {
            "task": 1,
            "total": 1,
            "units": "1 reward unit = USD 10,000 (risk-adjusted)",
        }
        entry = extract({"reward_components": reward}, POLICY, 1)
        self.assertEqual(
            entry["classification"]["magnitudes"], {"/reward_components": "1"}
        )

    def test_invalid_pair_matches_factory(self):
        pair = {
            side: {"reward_components": {"task": n, "total": n, "unit_usd": 0}}
            for side, n in (("chosen", 2), ("rejected", 1))
        }
        self.assertEqual(extract(pair, POLICY, 1)["classification"]["rule_id"], "P07")

    def test_complete_source_quantity(self):
        for quantity in ("0.1", ".1", "-1", "1/1", "1e-1", "11", "2"):
            with self.subTest(quantity=quantity):
                units = f"{quantity} reward unit = USD 1000 (risk-adjusted)"
                reward = {"task": 1, "total": 1, "units": units}
                for extra in ({}, {"unit_usd": 1000}):
                    entry = extract({"reward_components": reward | extra}, POLICY, 1)
                    self.assertNotIn("magnitudes", entry["classification"])

    def test_sentence_punctuation(self):
        for amount in ("10000.", "10,000.00.", "10000,", "10000.1.2", "10000.."):
            with self.subTest(amount=amount):
                units = f"1 reward unit = USD {amount} The unit is risk-adjusted."
                reward = {"task": 1, "total": 1, "units": units}
                result = extract({"reward_components": reward}, POLICY, 1)[
                    "classification"
                ]
                if amount in ("10000.1.2", "10000.."):
                    self.assertNotIn("magnitudes", result)
                else:
                    self.assertEqual(result["rule_id"], "S08")

    def test_negation_scope(self):
        for units in (
            "Values are risk-adjusted; no fees apply to risk-adjusted rewards",
            "no fees apply to risk-adjusted rewards",
        ):
            self.assertEqual(
                self.verdict(task=1, total=1, units=units)["rule_id"], "S08"
            )
        for units in (
            "not actually risk-adjusted",
            "no risk-adjusted value",
            "isn\u2019t risk-adjusted",
        ):
            self.assertEqual(
                self.verdict(task=1, total=1, units=units)["rule_id"], "S06"
            )

    def test_exact_names_before_aliases(self):
        weights = {"task": 1, "task_progress": 1}
        for order in (weights, dict(reversed(weights.items()))):
            result = self.verdict(
                weights=order, task_progress=2, components={"task": 3}, total=5
            )
            self.assertEqual(result["rule_id"], "S08")

    def test_weight_paths(self):
        weights = {"task": 1, "task_progress": 1}
        for keys in (weights, dict(reversed(weights.items()))):
            result = self.verdict(
                weights=keys, components={"task_progress": 2}, total=4
            )
            self.assertEqual(result["rule_id"], "S04")
        result = self.verdict(
            weights=weights, task=2, components={"task_progress": 2}, total=4
        )
        self.assertEqual(result["rule_id"], "S08")

    def test_decimal_context(self):
        src = {
            "reward_components": {
                "task": 2,
                "total": 2,
                "unit_usd": 5000,
                "units": "risk-adjusted",
            }
        }
        entry = extract(src, POLICY, 1)
        with localcontext() as ctx:
            ctx.Emax = 3
            ctx.prec = 2
            self.assertEqual(restore(entry, POLICY, 1), src)

    def test_snapshot(self):
        src = {"reward": {"value": [5]}}
        location = {"line": 1}
        entry = extract(src, POLICY, location)
        src["reward"]["value"].append(6)
        location["line"] = 2
        restored = restore(entry, POLICY, {"line": 1})
        self.assertEqual(restored, {"reward": {"value": [5]}})
        restored["reward"]["value"].clear()
        self.assertEqual(
            restore(entry, POLICY, {"line": 1}), {"reward": {"value": [5]}}
        )

    def test_jsonl_boundaries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_bytes(b'{"x":\r1}\r\n{}\n')
            self.assertEqual(len(run_cli(EXAMPLE, path)["files"][0]["records"]), 2)
            for bad in (b"{}\r{}", b"{}\n\n", b"\n{}"):
                path.write_bytes(bad)
                with self.assertRaises(ValueError):
                    report(EXAMPLE, path)

    def test_only_jsonl_files(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "archive.jsonl").mkdir()
            with self.assertRaisesRegex(ValueError, "no JSONL files"):
                report(EXAMPLE, root)
            (root / "sample.jsonl").write_bytes(b"{}")
            self.assertEqual(len(run_cli(EXAMPLE, root)["files"]), 1)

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

    def verdict(self, **fields):
        reward = {"unit_usd": 10000, "units": "risk-adjusted", **fields}
        entry = extract({"reward_components": reward}, POLICY, 1)
        return entry["classification"]

    def test_unresolved_weights(self):
        for bad in (None, True, "bad", {}, []):
            for weights in ({"task": 1, "safety": bad}, bad):
                with self.subTest(weights=weights):
                    result = self.verdict(task=2, safety=0, total=2, weights=weights)
                    self.assertEqual(result["rule_id"], "S04")
                    self.assertNotIn("magnitudes", result)
        bad = {"task": 2, "total": 2, "weights": {"task": 1, "safety": None}}
        pair = {
            "chosen": {"reward_components": bad},
            "rejected": {"reward_components": {"task": 1, "total": 1}},
        }
        self.assertEqual(extract(pair, POLICY, 1)["classification"]["rule_id"], "P03")

    def test_reserved_components(self):
        for key in ("total", "unit_usd", "rounding_decimals", "notes"):
            result = self.verdict(
                total=10000, weights={key: 1}, components={key: 10000}
            )
            self.assertEqual(result["rule_id"], "S04")
            self.assertEqual(
                self.verdict(total=2, components={key: 2})["rule_id"], "S04"
            )

    def test_negated_semantics(self):
        for units in ("not risk-adjusted", "non-risk-adjusted", "risk-adjustedness"):
            self.assertEqual(
                self.verdict(task=1, total=1, units=units)["rule_id"], "S06"
            )

    def test_large_and_cancelling_components(self):
        n = 10**30 + 1
        self.assertEqual(self.verdict(task=n, total=n - 1)["rule_id"], "S03")
        result = self.verdict(task=n, total=n * n, weights={"task": n})
        self.assertEqual(result["magnitudes"], {"/reward_components": str(n * n)})
        src = {"reward_components": {"a": 1e30, "c": -1e30, "b": 1, "total": 1}}
        entry = extract(src, POLICY, 1)
        self.assertEqual(entry["classification"]["rule_id"], "S07")
        self.assertEqual(
            restore(json.loads(json.dumps(entry, sort_keys=True)), POLICY, 1), src
        )

    def test_nested_annotation(self):
        src = {"metadata": {"reward_training": {"reward": 5}}}
        entry = extract(src, POLICY, 1)
        self.assertEqual(entry["classification"]["rule_id"], "S02")
        self.assertEqual(
            entry["sidecar"]["rewards"], {"/metadata/reward_training/reward": 5}
        )
        self.assertIsNone(entry["record"]["metadata"]["reward_training"]["reward"])
        self.assertEqual(restore(entry, POLICY, 1), src)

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
        from pipelines.reward_document import _classify, curate_record

        self.assertEqual(len(data["files"]), 5)
        count = 0
        rules = set()
        for file in data["files"]:
            path = fixtures / file["file"]
            raw = path.read_bytes()
            self.assertEqual(
                file["sha256"], "sha256:" + hashlib.sha256(raw).hexdigest()
            )
            rows = raw.splitlines()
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
                expected = _classify(
                    reference["source_rewards"], reference["arithmetic"]
                )
                self.assertEqual(actual["rule_id"], expected[3], location)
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
