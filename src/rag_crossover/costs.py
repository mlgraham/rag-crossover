"""Turn token usage into dollars, and model how caching depends on traffic."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from rag_crossover.config import ROOT

MILLION = 1_000_000
CACHE_SECONDS = {"5m": 300, "1h": 3600}


@dataclass(frozen=True)
class Prices:
    source: str
    input: float
    output: float
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float

    def cache_write(self, lifetime: str) -> float:
        return {"5m": self.cache_write_5m, "1h": self.cache_write_1h}[lifetime]


@dataclass(frozen=True)
class Usage:
    """Token counts as the API bills them. The four input and output kinds never overlap."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


def load_prices(date: str, root: Path = ROOT) -> dict[str, Prices]:
    raw = tomllib.loads((root / "prices" / f"{date}.toml").read_text(encoding="utf-8"))
    return {model: Prices(**values) for model, values in raw.items()}


def cost(usage: Usage, prices: Prices) -> float:
    """Dollars for usage whose cache writes used the 5-minute lifetime, as this harness does."""
    return (
        usage.input_tokens * prices.input
        + usage.output_tokens * prices.output
        + usage.cache_write_tokens * prices.cache_write_5m
        + usage.cache_read_tokens * prices.cache_read
    ) / MILLION


def full_prompt_input_cost(prompt_tokens: int, questions_per_hour: float, prices: Prices) -> tuple[float, str]:
    """Expected input cost per question at steady traffic, with the cheapest caching choice.

    Questions are assumed to arrive at random (Poisson). Each hit renews the cache, so a question
    finds it warm when the gap since the previous one is shorter than the cache lifetime.
    """
    options = {"no cache": prompt_tokens * prices.input / MILLION}
    for lifetime, seconds in CACHE_SECONDS.items():
        warm = 1 - math.exp(-questions_per_hour * seconds / 3600)
        rate = warm * prices.cache_read + (1 - warm) * prices.cache_write(lifetime)
        options[f"{lifetime} cache"] = prompt_tokens * rate / MILLION
    best = min(options, key=lambda name: options[name])
    return options[best], best
