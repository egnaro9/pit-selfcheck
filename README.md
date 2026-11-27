# Point-in-time self-check

A small, zero-dependency Python utility that audits a CSV of strategy
signals or events for common point-in-time failures:

- look-ahead leakage, where `feature_available_at` is after `decision_time`
- missing or unparseable timestamps, plus a warning when time order is unsorted
- train / holdout date overlap or split contamination
- duplicate entity plus `decision_time` rows

It prints a concise pass/fail summary and can write a JSON report. It is
a first-pass hygiene check, not a full holdout study, and it is not
investment advice.

Licensed under the MIT License. Copyright (c) 2026 Erik Hill / Phi Machina.

For a full independent holdout report or custom holdout design, see
[Holdout Kit](https://holdoutkit.com).

## Requirements

Python 3.10 or later. Standard library only. No third-party packages.

## Usage

```bash
python3 pit_selfcheck.py path/to/signals.csv \
  --train-end 2022-12-31 \
  --holdout-start 2023-01-01 \
  --json-out report.json
```

Exit codes: `0` if every hard check passed, `1` if a check failed, `2`
if the CSV could not be read or required columns are missing.

You can also import it:

```python
from pit_selfcheck import audit_csv

report = audit_csv(
    "signals.csv",
    train_end="2022-12-31",
    holdout_start="2023-01-01",
)
print(report.summary_text())
print(report.ok)
```

### Expected columns

The script accepts a header row and will recognize common aliases if
you do not pass explicit column flags.

| Role | Flags | Default names |
| --- | --- | --- |
| Entity | `--entity-col` | `entity`, `ticker`, `symbol`, `id`, `asset` |
| Decision time | `--decision-col` | `decision_time`, `decision_date`, `entry_date`, `asof`, `signal_time` |
| Feature available at | `--available-col` | `feature_available_at`, `available_at`, `filed_date`, `info_time`, `known_at` |
| Split label (optional) | `--split-col` | `split`, `sample`, `set` |
| Period end (optional) | `--period-end-col` | `period_end`, `fiscal_end`, `event_date`, `label_date` |

A row fails the look-ahead check when the feature was only available
after the decision time. If a period-end column is present and the
decision time equals that period end, the report notes it. That is a
common way filing lag sneaks into a backtest.

Train and holdout labels such as `train`, `holdout`, `heldout`, `oos`,
or `test` are recognized. If you also pass `--train-end` and
`--holdout-start`, labeled rows must fall in the matching window, and
the two windows themselves must not overlap.

## Sample CLI output

The blocks below were captured from the example files in `examples/`.

Clean file, all checks passed:

```text
$ python3 pit_selfcheck.py examples/clean_signals.csv --train-end 2022-12-31 --holdout-start 2023-01-01 --json-out report.json
Point-in-time self-check
File: examples/clean_signals.csv
Rows: 6

PASS   look-ahead leakage     0 row(s) with feature_available_at after decision_time
PASS   timestamps             0 missing, 0 unparseable; time order is sorted by entity
PASS   train / holdout split  Split labels match the train / holdout windows, with no date overlap
PASS   duplicate keys         0 duplicate entity + decision_time rows

Result: PASS
JSON written to report.json
```

Leaky file, look-ahead and split contamination:

```text
$ python3 pit_selfcheck.py examples/leaky_signals.csv --train-end 2022-12-31 --holdout-start 2023-01-01
Point-in-time self-check
File: examples/leaky_signals.csv
Rows: 6

FAIL   look-ahead leakage     3 row(s) with feature_available_at after decision_time; 2 of them stamp the decision at period end
PASS   timestamps             0 missing, 0 unparseable; time order is sorted by entity; 2 row(s) use period end as the decision time
FAIL   train / holdout split  1 train / holdout contamination issue(s)
PASS   duplicate keys         0 duplicate entity + decision_time rows

Result: FAIL (2 check(s) failed)
```

## Tests

From this directory:

```bash
python3 -m unittest tests.test_pit_selfcheck -v
```

If `pytest` is installed:

```bash
pytest tests/test_pit_selfcheck.py -q
```
