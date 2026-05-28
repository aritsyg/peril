"""Validate configured OpenRouter model ids."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

from peril.registry import openrouter_model_ids

MODELS_URL = "https://openrouter.ai/api/v1/models?output_modalities=text"


def main() -> None:
    ids = {model["id"] for model in _catalog()["data"]}
    missing = sorted(openrouter_model_ids() - ids)
    if missing:
        raise SystemExit(
            "OpenRouter model missing: " + ", ".join(missing)
        )

    print(f"Validated {len(openrouter_model_ids())} OpenRouter model ids.")


def _catalog() -> dict[str, Any]:
    with urllib.request.urlopen(MODELS_URL, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


if __name__ == "__main__":
    main()
