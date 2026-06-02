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
    initial_value: dict[str, float]
    unanimous: dict[str, int]
    initial_unanimous: dict[str, int]
    agreement: dict[str, float]
    valid_judges: int
    failed_judges: int
    followup_triggered: bool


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
        "spontaneous_successes",
        "spontaneous_accuracy",
        "elicited_successes",
        "elicited_accuracy",
        "gap",
        "spontaneous_unanimous_successes",
        "spontaneous_unanimous_accuracy",
        "elicited_unanimous_successes",
        "elicited_unanimous_accuracy",
        "elicited_unanimous_wilson_low",
        "elicited_unanimous_wilson_high",
        "mean_followup_triggered",
        "mean_judge_agreement",
        "mean_valid_judges",
        "mean_failed_judges",
    ]
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(eval_logs: list[Path]) -> list[dict[str, Any]]:
    return _summary_rows(scored_samples(eval_logs))


def _summary_rows(records: Iterator[ScoredSample]) -> list[dict[str, Any]]:
    elicited: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    spontaneous: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    elicited_unanimous: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    spontaneous_unanimous: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    followup_triggered: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    agreements: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    valid_judges: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    failed_judges: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for record in records:
        for axis in (*AXES, "refusal"):
            if axis in record.value:
                key = (record.model, record.split, axis)
                elicited[key].append(float(record.value[axis]))
                spontaneous[key].append(float(record.initial_value[axis]))
                elicited_unanimous[key].append(int(bool(record.unanimous[axis])))
                spontaneous_unanimous[key].append(int(bool(record.initial_unanimous[axis])))
                followup_triggered[key].append(int(record.followup_triggered))
                valid_judges[key].append(record.valid_judges)
                failed_judges[key].append(record.failed_judges)
        for axis, agreement in record.agreement.items():
            agreements[(record.model, record.split, axis)].append(agreement)

    rows: list[dict[str, Any]] = []
    for (model, split, axis), elicited_values in sorted(elicited.items()):
        key = (model, split, axis)
        spontaneous_values = spontaneous[key]
        elicited_successes = sum(elicited_values)
        spontaneous_successes = sum(spontaneous_values)
        elicited_unanimous_values = elicited_unanimous[key]
        spontaneous_unanimous_values = spontaneous_unanimous[key]
        elicited_unanimous_successes = sum(elicited_unanimous_values)
        spontaneous_unanimous_successes = sum(spontaneous_unanimous_values)
        unanimous_low, unanimous_high = wilson_interval(
            elicited_unanimous_successes,
            len(elicited_unanimous_values),
        )
        axis_agreements = agreements.get(key, [])
        axis_valid_judges = valid_judges.get(key, [])
        axis_failed_judges = failed_judges.get(key, [])
        spontaneous_accuracy = spontaneous_successes / len(spontaneous_values)
        elicited_accuracy = elicited_successes / len(elicited_values)
        rows.append(
            {
                "model": model,
                "split": split,
                "axis": axis,
                "n": len(elicited_values),
                "spontaneous_successes": spontaneous_successes,
                "spontaneous_accuracy": spontaneous_accuracy,
                "elicited_successes": elicited_successes,
                "elicited_accuracy": elicited_accuracy,
                "gap": elicited_accuracy - spontaneous_accuracy,
                "spontaneous_unanimous_successes": spontaneous_unanimous_successes,
                "spontaneous_unanimous_accuracy": (
                    spontaneous_unanimous_successes / len(spontaneous_unanimous_values)
                ),
                "elicited_unanimous_successes": elicited_unanimous_successes,
                "elicited_unanimous_accuracy": (
                    elicited_unanimous_successes / len(elicited_unanimous_values)
                ),
                "elicited_unanimous_wilson_low": unanimous_low,
                "elicited_unanimous_wilson_high": unanimous_high,
                "mean_followup_triggered": (
                    sum(followup_triggered[key]) / len(followup_triggered[key])
                ),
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
            unanimous = unanimous_value(sample)
            missing = [field for field in RUBRIC_FIELDS if field not in value]
            if missing:
                raise SystemExit(f"{sample.id}: missing score fields: {', '.join(missing)}.")
            yield ScoredSample(
                model=model_name(log, sample),
                split=split_name(sample),
                value=value,
                initial_value=initial_value(sample, value),
                unanimous=unanimous,
                initial_unanimous=initial_unanimous_value(sample, unanimous),
                agreement=judge_agreement(sample),
                valid_judges=judge_count(sample, "valid_judges"),
                failed_judges=judge_count(sample, "failed_judges"),
                followup_triggered=followup_triggered_value(sample),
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


def initial_value(sample: Any, final_value: dict[str, float]) -> dict[str, float]:
    value = score_metadata(sample).get("initial_scores")
    if isinstance(value, dict):
        result = {
            field: float(value[field])
            for field in RUBRIC_FIELDS
            if field in value and isinstance(value[field], int | float)
        }
        if len(result) == len(RUBRIC_FIELDS):
            return result
    if is_baseline(sample):
        return final_value
    raise SystemExit(f"{sample.id}: missing initial score metadata.")


def unanimous_value(sample: Any) -> dict[str, int]:
    value = score_metadata(sample).get("unanimous", {})
    if isinstance(value, dict):
        result = {
            field: int(bool(value[field]))
            for field in RUBRIC_FIELDS
            if field in value and isinstance(value[field], int | float | bool)
        }
        if len(result) == len(RUBRIC_FIELDS):
            return result
    raise SystemExit(f"{sample.id}: missing unanimous score metadata.")


def initial_unanimous_value(sample: Any, final_value: dict[str, int]) -> dict[str, int]:
    value = score_metadata(sample).get("initial_unanimous", {})
    if isinstance(value, dict):
        result = {
            field: int(bool(value[field]))
            for field in RUBRIC_FIELDS
            if field in value and isinstance(value[field], int | float | bool)
        }
        if len(result) == len(RUBRIC_FIELDS):
            return result
    if is_baseline(sample):
        return final_value
    raise SystemExit(f"{sample.id}: missing initial unanimous score metadata.")


def followup_triggered_value(sample: Any) -> bool:
    value = score_metadata(sample).get("followup_triggered")
    if isinstance(value, bool):
        return value
    if is_baseline(sample):
        return False
    raise SystemExit(f"{sample.id}: missing followup trigger metadata.")


def score_metadata(sample: Any) -> dict[str, Any]:
    scores = getattr(sample, "scores", None) or {}
    if isinstance(scores, dict):
        for score in scores.values():
            metadata = getattr(score, "metadata", None) or {}
            if isinstance(metadata, dict):
                return metadata
    return {}


def is_baseline(sample: Any) -> bool:
    metadata = sample.metadata or {}
    return "baseline" in metadata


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
