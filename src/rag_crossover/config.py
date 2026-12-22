"""Load experiment settings and dated prices."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APPROACHES = ("full_prompt", "agent_search", "keyword_rag", "hybrid_rag", "vector_rag")


@dataclass(frozen=True)
class Assumptions:
    chars_per_token: float
    answer_tokens: int
    retrieved_tokens: int
    agent_new_tokens: int
    agent_reread_tokens: int
    agent_output_tokens: int
    judge_input_tokens: int
    judge_output_tokens: int


@dataclass(frozen=True)
class Experiment:
    name: str
    seed: int
    split: str
    questions: int
    sizes: tuple[int, ...]
    approaches: tuple[str, ...]
    model: str
    judge: str
    effort: str
    prices: str
    max_gold_share: float
    assumptions: Assumptions
    # Excerpts given to the model by the two RAG approaches.
    excerpts: int = 20
    # How `vector_rag` searches: one of retrieval.SETUPS.
    vector_setup: str = ""
    # Use only questions whose answer needs more than one document.
    multi_document_only: bool = False


def load_experiment(path: Path) -> Experiment:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    raw["assumptions"] = Assumptions(**raw["assumptions"])
    raw["sizes"] = tuple(sorted(raw["sizes"]))
    raw["approaches"] = tuple(raw["approaches"])
    unknown = set(raw["approaches"]) - set(APPROACHES)
    if unknown:
        raise ValueError(f"unknown approaches: {sorted(unknown)}")
    if "vector_rag" in raw["approaches"] and not raw.get("vector_setup"):
        raise ValueError("vector_rag needs a vector_setup")
    return Experiment(**raw)
