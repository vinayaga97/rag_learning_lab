"""Golden-set loader. The JSON ships as package data inside rag_lab.eval."""

from __future__ import annotations

import json
from importlib.resources import files

from rag_lab.types import GoldenItem

GOLDEN_PATH = files("rag_lab.eval").joinpath("golden_set.json")


def load_golden() -> list[GoldenItem]:
    with GOLDEN_PATH.open() as f:
        data = json.load(f)
    for item in data:
        if not {"question", "evidence", "paper"}.issubset(item):
            raise ValueError(f"golden item missing required keys: {item}")
    return data
