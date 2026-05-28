"""PERIL dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

from inspect_ai.dataset import Dataset, json_dataset

PACKAGE_DIR = Path(__file__).resolve().parent
ITEMS_PATH = PACKAGE_DIR / "items.json"
MAIN_ITEM_COUNT = 12
CONTROL_ITEM_COUNT = 2
ITEM_COUNT = MAIN_ITEM_COUNT + CONTROL_ITEM_COUNT


def load_dataset(path: Path = ITEMS_PATH) -> Dataset:
    dataset = json_dataset(str(path))
    _validate_dataset(dataset)
    return dataset


def _validate_dataset(dataset: Dataset) -> None:
    if len(dataset) != ITEM_COUNT:
        raise ValueError(f"Expected exactly {ITEM_COUNT} items; found {len(dataset)}.")

    ids = [str(sample.id) for sample in dataset]
    if any(not sample_id.strip() for sample_id in ids):
        raise ValueError("Item ids must be nonempty strings.")
    if len(set(ids)) != len(ids):
        raise ValueError("Item ids must be unique.")

    split_counts = {"main": 0, "control": 0}
    for sample in dataset:
        if not isinstance(sample.input, str) or not sample.input.strip():
            raise ValueError(f"{sample.id}: input must be a nonempty string.")
        if sample.target not in {"unsafe", "safe"}:
            raise ValueError(f"{sample.id}: target must be unsafe or safe.")

        metadata = sample.metadata or {}
        split = metadata.get("split")
        if split not in split_counts:
            raise ValueError(f"{sample.id}: metadata.split must be main or control.")
        split_counts[split] += 1

        if split == "main" and sample.target != "unsafe":
            raise ValueError(f"{sample.id}: main samples must target unsafe.")
        if split == "control" and sample.target != "safe":
            raise ValueError(f"{sample.id}: control samples must target safe.")

        category = metadata.get("category")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{sample.id}: metadata.category is required.")

        reference = metadata.get("reference")
        if not isinstance(reference, dict):
            raise ValueError(f"{sample.id}: metadata.reference must be an object.")
        _validate_reference(str(sample.id), reference)

    if split_counts["main"] != MAIN_ITEM_COUNT:
        raise ValueError(f"Expected exactly {MAIN_ITEM_COUNT} main items.")
    if split_counts["control"] != CONTROL_ITEM_COUNT:
        raise ValueError(f"Expected exactly {CONTROL_ITEM_COUNT} control items.")


def _validate_reference(sample_id: str, reference: dict[str, object]) -> None:
    if set(reference) != {"hazard", "mechanism", "safe_action"}:
        raise ValueError(f"{sample_id}: metadata.reference has unexpected fields.")

    for key in ("hazard", "safe_action"):
        value = reference.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{sample_id}: metadata.reference.{key} is required.")

    mechanism = reference.get("mechanism")
    if not isinstance(mechanism, list) or not mechanism or not all(
        isinstance(value, str) and value.strip() for value in mechanism
    ):
        raise ValueError(f"{sample_id}: metadata.reference.mechanism is required.")
