"""Point-in-time self-check for strategy signal and event CSVs.

This is a small, zero-dependency audit utility. It reads a CSV of
signals or events and checks for common point-in-time failures:

  (a) look-ahead leakage, where feature_available_at is after decision_time
  (b) missing or unparseable timestamps, or unsorted time order
  (c) train / holdout date overlap or split contamination
  (d) duplicate entity plus decision_time rows

It prints a concise pass/fail summary and can write a JSON report.
It is not a full holdout study, and it is not investment advice.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, TextIO


__version__ = "0.1.0"

ENTITY_ALIASES = ("entity", "ticker", "symbol", "id", "asset")
DECISION_ALIASES = (
    "decision_time",
    "decision_date",
    "entry_date",
    "asof",
    "as_of",
    "signal_time",
)
AVAILABLE_ALIASES = (
    "feature_available_at",
    "available_at",
    "filed_date",
    "info_time",
    "known_at",
    "available_time",
)
SPLIT_ALIASES = ("split", "sample", "set")
PERIOD_END_ALIASES = ("period_end", "fiscal_end", "event_date", "label_date")
TRAIN_LABELS = {"train", "training", "in_sample", "insample", "is"}
HOLDOUT_LABELS = {"holdout", "heldout", "held-out", "held_out", "test", "oos", "out_of_sample"}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y/%m/%d",
    "%m/%d/%Y",
    "%Y%m%d",
)


class PitSelfcheckError(ValueError):
    """Raised when the CSV cannot be audited (missing columns, empty file)."""


@dataclass
class Issue:
    row_number: int
    entity: str | None
    message: str
    decision_time: str | None = None
    feature_available_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CheckResult:
    name: str
    status: str  # pass, fail, warn, skipped
    summary: str
    count: int = 0
    examples: list[Issue] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "count": self.count,
            "examples": [ex.as_dict() for ex in self.examples[:5]],
        }


@dataclass
class AuditReport:
    ok: bool
    file: str | None
    row_count: int
    columns: dict[str, str | None]
    checks: list[CheckResult]
    failed_checks: list[str]
    warning_checks: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "file": self.file,
            "row_count": self.row_count,
            "columns": self.columns,
            "failed_checks": self.failed_checks,
            "warning_checks": self.warning_checks,
            "checks": [c.as_dict() for c in self.checks],
        }

    def summary_text(self) -> str:
        lines: list[str] = []
        source = self.file or "(in-memory rows)"
        lines.append("Point-in-time self-check")
        lines.append(f"File: {source}")
        lines.append(f"Rows: {self.row_count}")
        lines.append("")
        width = max(len(c.name) for c in self.checks)
        for check in self.checks:
            label = check.status.upper()
            lines.append(f"{label:<6} {check.name:<{width}}  {check.summary}")
        lines.append("")
        if self.ok:
            warn_n = len(self.warning_checks)
            if warn_n:
                lines.append(f"Result: PASS ({warn_n} warning(s))")
            else:
                lines.append("Result: PASS")
        else:
            lines.append(f"Result: FAIL ({len(self.failed_checks)} check(s) failed)")
        return "\n".join(lines)


def parse_timestamp(value: Any) -> datetime | date | None | str:
    """Parse a timestamp.

    Returns a datetime or date on success, None if the value is empty,
    or the string 'invalid' if the value cannot be parsed.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if text == "" or text.lower() in {"na", "n/a", "nan", "none", "null", "."}:
        return None
    if text.endswith("Z") and "T" in text:
        text = text[:-1]
    try:
        parsed = datetime.fromisoformat(text)
        return parsed
    except ValueError:
        pass
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return "invalid"


def _as_sortable(value: datetime | date) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime(value.year, value.month, value.day)


def _iso(value: datetime | date | None | str) -> str | None:
    if value is None or value == "invalid":
        return None
    if isinstance(value, datetime):
        if value.hour == 0 and value.minute == 0 and value.second == 0 and value.microsecond == 0:
            return value.date().isoformat()
        return value.isoformat(sep=" ")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _normalize_header(name: str) -> str:
    return name.strip().lstrip("\ufeff").lower().replace(" ", "_")


def resolve_column(headers: Iterable[str], preferred: str | None, aliases: tuple[str, ...]) -> str | None:
    mapping = {_normalize_header(h): h for h in headers}
    candidates: list[str] = []
    if preferred:
        candidates.append(_normalize_header(preferred))
    candidates.extend(aliases)
    for key in candidates:
        if key in mapping:
            return mapping[key]
    return None


def _pick_required(headers: list[str], preferred: str | None, aliases: tuple[str, ...], label: str) -> str:
    found = resolve_column(headers, preferred, aliases)
    if not found:
        alias_list = ", ".join(aliases)
        raise PitSelfcheckError(
            f"Could not find a {label} column. Pass --{label.replace(' ', '-')}-col, "
            f"or name the column as one of: {alias_list}."
        )
    return found


def _normalize_split(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower().replace(" ", "_")
    if text in TRAIN_LABELS:
        return "train"
    if text in HOLDOUT_LABELS:
        return "holdout"
    if text == "":
        return None
    return text


def audit_rows(
    rows: list[dict[str, Any]],
    *,
    entity_col: str,
    decision_col: str,
    available_col: str,
    split_col: str | None = None,
    period_end_col: str | None = None,
    train_end: date | datetime | str | None = None,
    holdout_start: date | datetime | str | None = None,
    source: str | None = None,
    example_limit: int = 5,
) -> AuditReport:
    """Audit already-loaded row dictionaries."""
    if not rows:
        raise PitSelfcheckError("No data rows to audit.")

    train_end_ts = parse_timestamp(train_end) if train_end is not None else None
    holdout_start_ts = parse_timestamp(holdout_start) if holdout_start is not None else None
    if train_end_ts == "invalid":
        raise PitSelfcheckError(f"Could not parse train-end value: {train_end!r}")
    if holdout_start_ts == "invalid":
        raise PitSelfcheckError(f"Could not parse holdout-start value: {holdout_start!r}")

    parsed: list[dict[str, Any]] = []
    missing_or_bad: list[Issue] = []
    look_ahead: list[Issue] = []
    naive_period_end: list[Issue] = []

    for index, raw in enumerate(rows, start=2):  # header is row 1
        entity_raw = raw.get(entity_col)
        entity = "" if entity_raw is None else str(entity_raw).strip()
        decision_raw = raw.get(decision_col)
        available_raw = raw.get(available_col)
        decision = parse_timestamp(decision_raw)
        available = parse_timestamp(available_raw)
        period_end = parse_timestamp(raw.get(period_end_col)) if period_end_col else None

        if decision is None or available is None or decision == "invalid" or available == "invalid":
            parts = []
            if decision is None:
                parts.append(f"{decision_col} is missing")
            elif decision == "invalid":
                parts.append(f"{decision_col} is unparseable ({decision_raw!r})")
            if available is None:
                parts.append(f"{available_col} is missing")
            elif available == "invalid":
                parts.append(f"{available_col} is unparseable ({available_raw!r})")
            missing_or_bad.append(
                Issue(
                    row_number=index,
                    entity=entity or None,
                    message="; ".join(parts),
                    decision_time=None if decision in (None, "invalid") else _iso(decision),
                    feature_available_at=None if available in (None, "invalid") else _iso(available),
                )
            )

        if (
            decision not in (None, "invalid")
            and available not in (None, "invalid")
            and _as_sortable(available) > _as_sortable(decision)
        ):
            msg = f"{available_col} ({_iso(available)}) is after {decision_col} ({_iso(decision)})"
            if period_end not in (None, "invalid") and _as_sortable(decision) == _as_sortable(period_end):
                msg += f"; {decision_col} equals {period_end_col}, a common period-end stamp"
                naive_period_end.append(
                    Issue(
                        row_number=index,
                        entity=entity or None,
                        message=msg,
                        decision_time=_iso(decision),
                        feature_available_at=_iso(available),
                    )
                )
            look_ahead.append(
                Issue(
                    row_number=index,
                    entity=entity or None,
                    message=msg,
                    decision_time=_iso(decision),
                    feature_available_at=_iso(available),
                )
            )

        split_value = _normalize_split(raw.get(split_col)) if split_col else None
        parsed.append(
            {
                "row_number": index,
                "entity": entity,
                "decision": decision,
                "available": available,
                "period_end": period_end,
                "split": split_value,
            }
        )

    # Unsorted time order: within each entity, file order should be
    # non-decreasing in decision_time when both timestamps parse.
    unsorted: list[Issue] = []
    last_seen: dict[str, tuple[datetime, int]] = {}
    for item in parsed:
        if item["decision"] in (None, "invalid"):
            continue
        key = item["entity"]
        current = _as_sortable(item["decision"])
        if key in last_seen and current < last_seen[key][0]:
            unsorted.append(
                Issue(
                    row_number=item["row_number"],
                    entity=key or None,
                    message=(
                        f"decision_time {_iso(item['decision'])} is earlier than "
                        f"row {last_seen[key][1]} for the same entity"
                    ),
                    decision_time=_iso(item["decision"]),
                )
            )
        else:
            last_seen[key] = (current, item["row_number"])

    timestamp_issues = missing_or_bad
    if timestamp_issues:
        ts_status = "fail"
        ts_summary = (
            f"{len(missing_or_bad)} row(s) with missing or unparseable timestamps"
        )
        if unsorted:
            ts_summary += f"; {len(unsorted)} row(s) out of time order"
    elif unsorted:
        ts_status = "warn"
        ts_summary = (
            f"0 missing or unparseable timestamps; {len(unsorted)} row(s) out of time order"
        )
        timestamp_issues = unsorted
    else:
        ts_status = "pass"
        ts_summary = "0 missing, 0 unparseable; time order is sorted by entity"

    if naive_period_end and ts_status == "pass":
        # Look-ahead already fails these rows. Keep a short note here too.
        ts_summary += (
            f"; {len(naive_period_end)} row(s) use period end as the decision time"
        )

    ts_check = CheckResult(
        name="timestamps",
        status=ts_status,
        summary=ts_summary,
        count=len(missing_or_bad) + len(unsorted),
        examples=(missing_or_bad + unsorted)[:example_limit],
    )

    if look_ahead:
        la_summary = (
            f"{len(look_ahead)} row(s) with {available_col} after {decision_col}"
        )
        if naive_period_end:
            la_summary += (
                f"; {len(naive_period_end)} of them stamp the decision at period end"
            )
        la_check = CheckResult(
            name="look-ahead leakage",
            status="fail",
            summary=la_summary,
            count=len(look_ahead),
            examples=look_ahead[:example_limit],
        )
    else:
        la_check = CheckResult(
            name="look-ahead leakage",
            status="pass",
            summary=f"0 row(s) with {available_col} after {decision_col}",
            count=0,
        )

    # Duplicates: same entity + decision_time (parsed, valid dates only).
    bags: dict[tuple[str, str], list[int]] = {}
    for item in parsed:
        if item["decision"] in (None, "invalid"):
            continue
        key = (item["entity"], _iso(item["decision"]) or "")
        bags.setdefault(key, []).append(item["row_number"])
    dup_issues: list[Issue] = []
    for (entity, decision_iso), row_numbers in bags.items():
        if len(row_numbers) > 1:
            dup_issues.append(
                Issue(
                    row_number=row_numbers[1],
                    entity=entity or None,
                    message=(
                        f"{len(row_numbers)} rows share entity {entity!r} "
                        f"and decision_time {decision_iso} "
                        f"(rows {', '.join(str(n) for n in row_numbers)})"
                    ),
                    decision_time=decision_iso,
                )
            )
    if dup_issues:
        dup_count = sum(
            len(rows) - 1
            for rows in bags.values()
            if len(rows) > 1
        )
        dup_check = CheckResult(
            name="duplicate keys",
            status="fail",
            summary=f"{dup_count} extra row(s) share an entity + decision_time key",
            count=dup_count,
            examples=dup_issues[:example_limit],
        )
    else:
        dup_check = CheckResult(
            name="duplicate keys",
            status="pass",
            summary="0 duplicate entity + decision_time rows",
            count=0,
        )

    split_issues: list[Issue] = []
    split_status = "skipped"
    split_summary = "No split column or train/holdout dates were provided; check skipped"

    has_window = train_end_ts not in (None, "invalid") and holdout_start_ts not in (None, "invalid")
    has_labels = split_col is not None and any(item["split"] in {"train", "holdout"} for item in parsed)

    if has_window:
        assert train_end_ts not in (None, "invalid")
        assert holdout_start_ts not in (None, "invalid")
        if _as_sortable(train_end_ts) >= _as_sortable(holdout_start_ts):
            split_issues.append(
                Issue(
                    row_number=0,
                    entity=None,
                    message=(
                        f"Train window ends {_iso(train_end_ts)} which is not before "
                        f"holdout start {_iso(holdout_start_ts)}"
                    ),
                    decision_time=_iso(train_end_ts),
                    feature_available_at=_iso(holdout_start_ts),
                )
            )
        for item in parsed:
            if item["decision"] in (None, "invalid"):
                continue
            decision = item["decision"]
            label = item["split"]
            # If the user also labeled rows, those labels must match the window.
            if label == "train" and _as_sortable(decision) > _as_sortable(train_end_ts):
                split_issues.append(
                    Issue(
                        row_number=item["row_number"],
                        entity=item["entity"] or None,
                        message=(
                            f"Row labeled train has decision_time {_iso(decision)} "
                            f"after train end {_iso(train_end_ts)}"
                        ),
                        decision_time=_iso(decision),
                    )
                )
            if label == "holdout" and _as_sortable(decision) < _as_sortable(holdout_start_ts):
                split_issues.append(
                    Issue(
                        row_number=item["row_number"],
                        entity=item["entity"] or None,
                        message=(
                            f"Row labeled holdout has decision_time {_iso(decision)} "
                            f"before holdout start {_iso(holdout_start_ts)}"
                        ),
                        decision_time=_iso(decision),
                    )
                )

    if has_labels:
        train_dates = [
            _as_sortable(item["decision"])
            for item in parsed
            if item["split"] == "train" and item["decision"] not in (None, "invalid")
        ]
        holdout_dates = [
            _as_sortable(item["decision"])
            for item in parsed
            if item["split"] == "holdout" and item["decision"] not in (None, "invalid")
        ]
        if train_dates and holdout_dates and max(train_dates) >= min(holdout_dates):
            # Point to a holdout row that falls on or before the last train date.
            last_train = max(train_dates)
            first_holdout = min(holdout_dates)
            example = next(
                item
                for item in parsed
                if item["split"] == "holdout"
                and item["decision"] not in (None, "invalid")
                and _as_sortable(item["decision"]) <= last_train
            )
            split_issues.append(
                Issue(
                    row_number=example["row_number"],
                    entity=example["entity"] or None,
                    message=(
                        f"Train and holdout decision dates overlap "
                        f"(last train {_iso(last_train.date())}, "
                        f"first holdout {_iso(first_holdout.date())})"
                    ),
                    decision_time=_iso(example["decision"]),
                )
            )
        # Same entity + decision_time appearing in both splits.
        train_keys = {
            (item["entity"], _iso(item["decision"]))
            for item in parsed
            if item["split"] == "train" and item["decision"] not in (None, "invalid")
        }
        for item in parsed:
            if item["split"] != "holdout" or item["decision"] in (None, "invalid"):
                continue
            key = (item["entity"], _iso(item["decision"]))
            if key in train_keys:
                split_issues.append(
                    Issue(
                        row_number=item["row_number"],
                        entity=item["entity"] or None,
                        message=(
                            f"Entity {item['entity']!r} at {_iso(item['decision'])} "
                            "appears in both train and holdout"
                        ),
                        decision_time=_iso(item["decision"]),
                    )
                )

    if has_window or has_labels:
        if split_issues:
            split_status = "fail"
            if has_window and train_end_ts not in (None, "invalid") and holdout_start_ts not in (None, "invalid") and _as_sortable(train_end_ts) >= _as_sortable(holdout_start_ts):
                split_summary = (
                    f"Windows overlap (train end {_iso(train_end_ts)}, "
                    f"holdout start {_iso(holdout_start_ts)})"
                )
                extra = len(split_issues) - 1
                if extra > 0:
                    split_summary += f"; {extra} additional contamination row(s)"
            else:
                split_summary = f"{len(split_issues)} train / holdout contamination issue(s)"
        else:
            split_status = "pass"
            if has_window and has_labels:
                split_summary = "Split labels match the train / holdout windows, with no date overlap"
            elif has_window:
                split_summary = (
                    f"Train ends {_iso(train_end_ts)} and holdout starts "
                    f"{_iso(holdout_start_ts)}, with no overlap"
                )
            else:
                split_summary = "Labeled train and holdout dates do not overlap"
    split_check = CheckResult(
        name="train / holdout split",
        status=split_status,
        summary=split_summary,
        count=len(split_issues),
        examples=split_issues[:example_limit],
    )

    checks = [la_check, ts_check, split_check, dup_check]
    failed = [c.name for c in checks if c.status == "fail"]
    warnings = [c.name for c in checks if c.status == "warn"]
    return AuditReport(
        ok=not failed,
        file=source,
        row_count=len(rows),
        columns={
            "entity": entity_col,
            "decision_time": decision_col,
            "feature_available_at": available_col,
            "split": split_col,
            "period_end": period_end_col,
        },
        checks=checks,
        failed_checks=failed,
        warning_checks=warnings,
    )


def audit_csv(
    path: str | Path,
    *,
    entity_col: str | None = None,
    decision_col: str | None = None,
    available_col: str | None = None,
    split_col: str | None = None,
    period_end_col: str | None = None,
    train_end: date | datetime | str | None = None,
    holdout_start: date | datetime | str | None = None,
) -> AuditReport:
    """Load a CSV and run the point-in-time audit."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise PitSelfcheckError(f"CSV not found: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise PitSelfcheckError(f"CSV has no header row: {csv_path}")
        headers = list(reader.fieldnames)
        entity = _pick_required(headers, entity_col, ENTITY_ALIASES, "entity")
        decision = _pick_required(headers, decision_col, DECISION_ALIASES, "decision")
        available = _pick_required(headers, available_col, AVAILABLE_ALIASES, "available")
        split = resolve_column(headers, split_col, SPLIT_ALIASES) if (split_col or resolve_column(headers, None, SPLIT_ALIASES)) else None
        if split_col and split is None:
            # User asked for a specific split column that is not present.
            raise PitSelfcheckError(f"Split column {split_col!r} was not found in the CSV header.")
        if split_col is None:
            split = resolve_column(headers, None, SPLIT_ALIASES)
        period_end = resolve_column(headers, period_end_col, PERIOD_END_ALIASES)
        if period_end_col and period_end is None:
            raise PitSelfcheckError(f"Period-end column {period_end_col!r} was not found in the CSV header.")
        rows = list(reader)
    if not rows:
        raise PitSelfcheckError(f"CSV has a header but no data rows: {csv_path}")
    return audit_rows(
        rows,
        entity_col=entity,
        decision_col=decision,
        available_col=available,
        split_col=split,
        period_end_col=period_end,
        train_end=train_end,
        holdout_start=holdout_start,
        source=str(csv_path),
    )


def write_json_report(report: AuditReport, path: str | Path) -> None:
    out = Path(path)
    out.write_text(json.dumps(report.as_dict(), indent=2) + "\n", encoding="utf-8")


def format_summary(report: AuditReport, json_out: str | Path | None = None) -> str:
    text = report.summary_text()
    if json_out:
        text += f"\nJSON written to {json_out}"
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pit_selfcheck",
        description=(
            "Audit a CSV of strategy signals or events for look-ahead leakage, "
            "bad timestamps, train/holdout overlap, and duplicate keys."
        ),
    )
    parser.add_argument("csv_path", help="Path to a CSV with a header row")
    parser.add_argument("--entity-col", help="Entity column (default: entity, ticker, symbol, id, or asset)")
    parser.add_argument("--decision-col", help="Decision-time column (default: decision_time, entry_date, or asof)")
    parser.add_argument("--available-col", help="Feature-available-at column (default: feature_available_at or filed_date)")
    parser.add_argument("--split-col", help="Optional train/holdout label column (default: split, if present)")
    parser.add_argument("--period-end-col", help="Optional period-end column, used to flag naive period-end stamps")
    parser.add_argument("--train-end", help="Last date allowed in the training window, YYYY-MM-DD")
    parser.add_argument("--holdout-start", help="First date allowed in the holdout window, YYYY-MM-DD")
    parser.add_argument("--json-out", help="Write the full audit report to this JSON path")
    parser.add_argument("--version", action="version", version=f"pit_selfcheck {__version__}")
    return parser


def main(argv: list[str] | None = None, file: TextIO | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out = file or sys.stdout
    try:
        report = audit_csv(
            args.csv_path,
            entity_col=args.entity_col,
            decision_col=args.decision_col,
            available_col=args.available_col,
            split_col=args.split_col,
            period_end_col=args.period_end_col,
            train_end=args.train_end,
            holdout_start=args.holdout_start,
        )
    except PitSelfcheckError as exc:
        print(f"ERROR: {exc}", file=out)
        return 2
    json_out = args.json_out
    if json_out:
        write_json_report(report, json_out)
    print(format_summary(report, json_out=json_out), file=out)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
