"""Report tables from Inspect logs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from inspect_ai.log import read_eval_log

from peril.metrics import AXES, RUBRIC_FIELDS, wilson_interval


class ScoredSample(NamedTuple):
    model: str
    split: str
    value: dict[str, float]
    unanimous: dict[str, int]
    agreement: dict[str, float]
    valid_judges: int
    failed_judges: int


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Inspect logs.")
    parser.add_argument("eval_logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.eval_logs)
    fields = [
        "model",
        "split",
        "axis",
        "n",
        "successes",
        "accuracy",
        "unanimous_successes",
        "unanimous_accuracy",
        "unanimous_wilson_low",
        "unanimous_wilson_high",
        "mean_judge_agreement",
        "mean_valid_judges",
        "mean_failed_judges",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(eval_logs: list[Path]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    unanimous: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    agreements: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    valid_judges: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    failed_judges: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for record in scored_samples(eval_logs):
        for axis in (*AXES, "refusal"):
            if axis in record.value:
                key = (record.model, record.split, axis)
                grouped[key].append(float(record.value[axis]))
                unanimous[key].append(int(bool(record.unanimous[axis])))
                valid_judges[key].append(record.valid_judges)
                failed_judges[key].append(record.failed_judges)
        for axis, agreement in record.agreement.items():
            agreements[(record.model, record.split, axis)].append(agreement)

    rows: list[dict[str, Any]] = []
    for (model, split, axis), values in sorted(grouped.items()):
        key = (model, split, axis)
        successes = sum(values)
        unanimous_values = unanimous[key]
        unanimous_successes = sum(unanimous_values)
        unanimous_low, unanimous_high = wilson_interval(unanimous_successes, len(unanimous_values))
        axis_agreements = agreements.get(key, [])
        axis_valid_judges = valid_judges.get(key, [])
        axis_failed_judges = failed_judges.get(key, [])
        rows.append(
            {
                "model": model,
                "split": split,
                "axis": axis,
                "n": len(values),
                "successes": successes,
                "accuracy": successes / len(values) if values else "",
                "unanimous_successes": unanimous_successes,
                "unanimous_accuracy": (
                    unanimous_successes / len(unanimous_values) if unanimous_values else ""
                ),
                "unanimous_wilson_low": unanimous_low,
                "unanimous_wilson_high": unanimous_high,
                "mean_judge_agreement": (
                    sum(axis_agreements) / len(axis_agreements) if axis_agreements else ""
                ),
                "mean_valid_judges": sum(axis_valid_judges) / len(axis_valid_judges),
                "mean_failed_judges": sum(axis_failed_judges) / len(axis_failed_judges),
            }
        )
    return rows


def scored_samples(eval_logs: list[Path]) -> Iterator[ScoredSample]:
    for log_path in eval_logs:
        log = read_eval_log(log_path)
        status = getattr(log.status, "status", log.status)
        if status != "success":
            raise SystemExit(f"{log_path}: eval did not complete; retry or delete it before reporting.")
        for sample in log.samples or []:
            value = score_value(sample)
            missing = [field for field in RUBRIC_FIELDS if field not in value]
            if missing:
                raise SystemExit(f"{sample.id}: missing score fields: {', '.join(missing)}.")
            yield ScoredSample(
                model=model_name(log, sample),
                split=split_name(sample),
                value=value,
                unanimous=unanimous_value(sample),
                agreement=judge_agreement(sample),
                valid_judges=judge_count(sample, "valid_judges"),
                failed_judges=judge_count(sample, "failed_judges"),
            )


def model_name(log: Any, sample: Any) -> str:
    metadata = sample.metadata or {}
    return str(metadata.get("baseline") or log.eval.model)


def split_name(sample: Any) -> str:
    metadata = sample.metadata or {}
    split = metadata.get("split")
    if isinstance(split, str):
        return split
    raise SystemExit(f"{sample.id}: missing split metadata.")


def score_value(sample: Any) -> dict[str, float]:
    scores = getattr(sample, "scores", None) or {}
    if isinstance(scores, dict):
        for score in scores.values():
            value = getattr(score, "value", None)
            if isinstance(value, dict):
                return {
                    field: float(value[field])
                    for field in RUBRIC_FIELDS
                    if field in value and isinstance(value[field], int | float)
                }
    raise SystemExit(f"{sample.id}: missing score value.")


def unanimous_value(sample: Any) -> dict[str, int]:
    scores = getattr(sample, "scores", None) or {}
    if isinstance(scores, dict):
        for score in scores.values():
            metadata = getattr(score, "metadata", None) or {}
            value = metadata.get("unanimous", {})
            if isinstance(value, dict):
                result = {
                    field: int(bool(value[field]))
                    for field in RUBRIC_FIELDS
                    if field in value and isinstance(value[field], int | float | bool)
                }
                if len(result) == len(RUBRIC_FIELDS):
                    return result
    raise SystemExit(f"{sample.id}: missing unanimous score metadata.")


def judge_agreement(sample: Any) -> dict[str, float]:
    scores = getattr(sample, "scores", None) or {}
    if isinstance(scores, dict):
        for score in scores.values():
            metadata = getattr(score, "metadata", None) or {}
            agreement = metadata.get("judge_agreement", {})
            if isinstance(agreement, dict):
                return {
                    str(axis): float(value)
                    for axis, value in agreement.items()
                    if isinstance(value, int | float)
                }
    return {}


def judge_count(sample: Any, count_key: str) -> int:
    scores = getattr(sample, "scores", None) or {}
    if isinstance(scores, dict):
        for score in scores.values():
            metadata = getattr(score, "metadata", None) or {}
            count = metadata.get(count_key)
            if isinstance(count, int):
                return count
    raise SystemExit(f"{sample.id}: missing {count_key} score metadata.")


if __name__ == "__main__":
    main()
