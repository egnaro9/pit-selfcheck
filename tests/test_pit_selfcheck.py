"""Unit tests for the point-in-time self-check utility."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pit_selfcheck import (  # noqa: E402
    PitSelfcheckError,
    audit_csv,
    audit_rows,
    main,
)


CLEAN_CSV = """entity,period_end,feature_available_at,decision_time,split
GE,2022-06-30,2022-07-26,2022-07-27,train
GE,2022-09-30,2022-10-25,2022-10-26,train
GE,2022-12-31,2023-02-10,2023-02-13,holdout
NVDA,2022-07-31,2022-08-24,2022-08-25,train
NVDA,2022-10-30,2022-11-18,2022-11-21,train
NVDA,2023-01-29,2023-02-22,2023-02-23,holdout
"""

LOOKAHEAD_CSV = """entity,period_end,feature_available_at,decision_time,split
GE,2022-06-30,2022-07-26,2022-06-30,train
GE,2022-09-30,2022-10-25,2022-10-26,train
NVDA,2022-07-31,2022-08-24,2022-08-25,train
"""

OVERLAP_CSV = """entity,feature_available_at,decision_time,split
GE,2022-07-26,2022-07-27,train
GE,2022-12-20,2022-12-21,train
GE,2022-12-15,2022-12-16,holdout
NVDA,2023-02-22,2023-02-23,holdout
"""

BAD_TS_CSV = """entity,feature_available_at,decision_time
GE,2022-07-26,2022-07-27
GE,not-a-date,2022-10-26
NVDA,,2022-08-25
AMZN,2022-11-01,
"""

DUPLICATE_CSV = """entity,feature_available_at,decision_time
GE,2022-07-26,2022-07-27
GE,2022-07-26,2022-07-27
NVDA,2022-08-24,2022-08-25
"""

UNSORTED_CSV = """entity,feature_available_at,decision_time
GE,2022-10-25,2022-10-26
GE,2022-07-26,2022-07-27
NVDA,2022-08-24,2022-08-25
"""

CONTAMINATED_LABEL_CSV = """entity,feature_available_at,decision_time,split
GE,2022-07-26,2022-07-27,train
GE,2023-02-10,2023-02-13,train
NVDA,2023-02-22,2023-02-23,holdout
"""


def _write(dirpath: Path, name: str, text: str) -> Path:
    path = dirpath / name
    path.write_text(text, encoding="utf-8")
    return path


class CleanDataTests(unittest.TestCase):
    def test_clean_data_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "clean.csv", CLEAN_CSV)
            report = audit_csv(
                path,
                train_end="2022-12-31",
                holdout_start="2023-01-01",
            )
            self.assertTrue(report.ok)
            self.assertEqual(report.row_count, 6)
            self.assertEqual(report.failed_checks, [])
            statuses = {c.name: c.status for c in report.checks}
            self.assertEqual(statuses["look-ahead leakage"], "pass")
            self.assertEqual(statuses["timestamps"], "pass")
            self.assertEqual(statuses["train / holdout split"], "pass")
            self.assertEqual(statuses["duplicate keys"], "pass")

    def test_example_clean_file_passes(self) -> None:
        example = ROOT / "examples" / "clean_signals.csv"
        report = audit_csv(example, train_end="2022-12-31", holdout_start="2023-01-01")
        self.assertTrue(report.ok)
        self.assertEqual(report.row_count, 6)


class LookAheadTests(unittest.TestCase):
    def test_look_ahead_leakage_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "leaky.csv", LOOKAHEAD_CSV)
            report = audit_csv(path)
            self.assertFalse(report.ok)
            self.assertIn("look-ahead leakage", report.failed_checks)
            look = next(c for c in report.checks if c.name == "look-ahead leakage")
            self.assertEqual(look.count, 1)
            self.assertEqual(look.examples[0].entity, "GE")
            self.assertIn("period_end", look.examples[0].message)

    def test_example_leaky_file_fails(self) -> None:
        example = ROOT / "examples" / "leaky_signals.csv"
        report = audit_csv(example, train_end="2022-12-31", holdout_start="2023-01-01")
        self.assertFalse(report.ok)
        self.assertIn("look-ahead leakage", report.failed_checks)
        self.assertIn("train / holdout split", report.failed_checks)
        look = next(c for c in report.checks if c.name == "look-ahead leakage")
        self.assertGreaterEqual(look.count, 2)

    def test_equal_available_and_decision_is_allowed(self) -> None:
        rows = [
            {
                "entity": "GE",
                "feature_available_at": "2022-07-26",
                "decision_time": "2022-07-26",
            }
        ]
        report = audit_rows(
            rows,
            entity_col="entity",
            decision_col="decision_time",
            available_col="feature_available_at",
        )
        self.assertTrue(report.ok)
        look = next(c for c in report.checks if c.name == "look-ahead leakage")
        self.assertEqual(look.count, 0)


class TrainHoldoutTests(unittest.TestCase):
    def test_train_holdout_date_overlap_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "overlap.csv", OVERLAP_CSV)
            report = audit_csv(path)
            self.assertFalse(report.ok)
            self.assertIn("train / holdout split", report.failed_checks)
            split = next(c for c in report.checks if c.name == "train / holdout split")
            self.assertGreaterEqual(split.count, 1)
            self.assertIn("overlap", split.examples[0].message)

    def test_overlapping_windows_fail_even_without_labels(self) -> None:
        rows = [
            {
                "entity": "GE",
                "feature_available_at": "2022-07-26",
                "decision_time": "2022-07-27",
            }
        ]
        report = audit_rows(
            rows,
            entity_col="entity",
            decision_col="decision_time",
            available_col="feature_available_at",
            train_end="2022-12-31",
            holdout_start="2022-12-15",
        )
        self.assertFalse(report.ok)
        self.assertIn("train / holdout split", report.failed_checks)
        split = next(c for c in report.checks if c.name == "train / holdout split")
        self.assertIn("Windows overlap", split.summary)

    def test_holdout_row_in_train_window_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "contam.csv", CONTAMINATED_LABEL_CSV)
            report = audit_csv(
                path,
                train_end="2022-12-31",
                holdout_start="2023-01-01",
            )
            self.assertFalse(report.ok)
            split = next(c for c in report.checks if c.name == "train / holdout split")
            self.assertEqual(split.status, "fail")
            self.assertTrue(any("after train end" in ex.message for ex in split.examples))

    def test_same_entity_timestamp_in_both_splits_fails(self) -> None:
        rows = [
            {
                "entity": "GE",
                "feature_available_at": "2022-07-26",
                "decision_time": "2022-07-27",
                "split": "train",
            },
            {
                "entity": "GE",
                "feature_available_at": "2022-07-26",
                "decision_time": "2022-07-27",
                "split": "holdout",
            },
        ]
        report = audit_rows(
            rows,
            entity_col="entity",
            decision_col="decision_time",
            available_col="feature_available_at",
            split_col="split",
        )
        self.assertFalse(report.ok)
        split = next(c for c in report.checks if c.name == "train / holdout split")
        self.assertTrue(any("both train and holdout" in ex.message for ex in split.examples))

    def test_split_check_skipped_without_windows_or_labels(self) -> None:
        rows = [
            {
                "entity": "GE",
                "feature_available_at": "2022-07-26",
                "decision_time": "2022-07-27",
            }
        ]
        report = audit_rows(
            rows,
            entity_col="entity",
            decision_col="decision_time",
            available_col="feature_available_at",
        )
        self.assertTrue(report.ok)
        split = next(c for c in report.checks if c.name == "train / holdout split")
        self.assertEqual(split.status, "skipped")


class TimestampTests(unittest.TestCase):
    def test_bad_timestamps_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "bad.csv", BAD_TS_CSV)
            report = audit_csv(path)
            self.assertFalse(report.ok)
            self.assertIn("timestamps", report.failed_checks)
            ts = next(c for c in report.checks if c.name == "timestamps")
            self.assertEqual(ts.count, 3)
            messages = " ".join(ex.message for ex in ts.examples)
            self.assertIn("unparseable", messages)
            self.assertIn("missing", messages)

    def test_unsorted_time_order_is_reported_as_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "unsorted.csv", UNSORTED_CSV)
            report = audit_csv(path)
            self.assertTrue(report.ok)
            ts = next(c for c in report.checks if c.name == "timestamps")
            self.assertEqual(ts.status, "warn")
            self.assertGreaterEqual(ts.count, 1)
            self.assertIn("out of time order", ts.summary)
            self.assertIn("timestamps", report.warning_checks)


class DuplicateTests(unittest.TestCase):
    def test_duplicate_entity_timestamp_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "dups.csv", DUPLICATE_CSV)
            report = audit_csv(path)
            self.assertFalse(report.ok)
            self.assertIn("duplicate keys", report.failed_checks)
            dups = next(c for c in report.checks if c.name == "duplicate keys")
            self.assertEqual(dups.count, 1)
            self.assertEqual(dups.examples[0].entity, "GE")


class CliAndErrorsTests(unittest.TestCase):
    def test_cli_clean_example_exits_zero_and_writes_json(self) -> None:
        example = ROOT / "examples" / "clean_signals.csv"
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "report.json"
            out_path = Path(tmp) / "stdout.txt"
            with out_path.open("w", encoding="utf-8") as handle:
                code = main(
                    [
                        str(example),
                        "--train-end",
                        "2022-12-31",
                        "--holdout-start",
                        "2023-01-01",
                        "--json-out",
                        str(json_path),
                    ],
                    file=handle,
                )
            self.assertEqual(code, 0)
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("Result: PASS", text)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["row_count"], 6)

    def test_cli_leaky_example_exits_one(self) -> None:
        example = ROOT / "examples" / "leaky_signals.csv"
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "stdout.txt"
            with out_path.open("w", encoding="utf-8") as handle:
                code = main(
                    [
                        str(example),
                        "--train-end",
                        "2022-12-31",
                        "--holdout-start",
                        "2023-01-01",
                    ],
                    file=handle,
                )
            self.assertEqual(code, 1)
            text = out_path.read_text(encoding="utf-8")
            self.assertIn("Result: FAIL", text)
            self.assertIn("look-ahead leakage", text)

    def test_missing_file_and_missing_columns(self) -> None:
        with self.assertRaises(PitSelfcheckError):
            audit_csv("/tmp/does-not-exist-pit-selfcheck.csv")
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "emptyish.csv", "foo,bar\n1,2\n")
            with self.assertRaises(PitSelfcheckError):
                audit_csv(path)

    def test_cli_missing_file_exits_two(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "stdout.txt"
            with out_path.open("w", encoding="utf-8") as handle:
                code = main([str(Path(tmp) / "missing.csv")], file=handle)
            self.assertEqual(code, 2)
            self.assertIn("ERROR:", out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
