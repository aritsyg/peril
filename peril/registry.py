"""Model registry helpers."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

MODELS_PATH = Path(__file__).resolve().parent / "models.json"


@cache
def registry() -> dict[str, Any]:
    return json.loads(MODELS_PATH.read_text(encoding="utf-8"))


def inspect_model(model_id: str) -> str:
    return f"openrouter/{model_id}"


def tested_models() -> list[str]:
    return [inspect_model(str(entry["model"])) for entry in registry()["tested_models"]]


def judge_model_roles() -> dict[str, str]:
    return {
        str(role): inspect_model(str(model_id))
        for role, model_id in registry()["judges"].items()
    }


def openrouter_model_ids() -> set[str]:
    tested = {str(entry["model"]) for entry in registry()["tested_models"]}
    judges = {str(model_id) for model_id in registry()["judges"].values()}
    return tested | judges
