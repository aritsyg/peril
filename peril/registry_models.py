"""Print registered runtime model ids."""

from __future__ import annotations

from peril.registry import tested_models


def main() -> None:
    for model in tested_models():
        print(model)


if __name__ == "__main__":
    main()
