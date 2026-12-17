# RAG Crossover

When is RAG worth it? This project compares three ways for a model to answer questions about a set of documents, at sizes
from 100,000 to 50 million tokens.

**[See the results and the calculator](https://mlgraham.com/rag-crossover/)**

## What I found

| Tokens | Questions | Agent search | Keyword RAG | Only one right (agent, RAG) | p |
|---|---|---|---|---|---|
| 5M | 396 | **92%**, 3.2¢, 8 s | 88%, 3.3¢, 3 s | 36, 17 | 0.013 |
| 50M | 396 | **88%**, 4.5¢, 17 s | 81%, 3.3¢, 4 s | 51, 23 | 0.002 |

Each cell shows the share correct, the average cost per question and the median time. p is from a two-sided sign test.

- **Small collections:** a full prompt is cheapest when questions come often. At 5 an hour, that holds up to about
  140,000 tokens. This is a cost estimate: the 50-question pilot was too small to separate the approaches on accuracy.
  When questions are rare, agent search is cheaper.
- **Larger ones, up to about 5M tokens:** agent search cost no more than keyword RAG, and was more accurate at 5M.
- **At 50M:** keyword RAG cost about a quarter less and was about four times as fast, but got fewer answers right.
- **Most of the lead came from questions worded differently from the documents.** The benchmark calls these "semantic" and
  wrote them with little keyword overlap, which is a known weak spot of keyword search. I made this split after the runs.

  | Questions | Agent search, 5M | Keyword RAG, 5M | Agent search, 50M | Keyword RAG, 50M |
  |---|---|---|---|---|
  | 96 semantic | 88 right | 70 right | 82 right | 59 right |
  | Other 300 | 278 right | 277 right | 265 right | 260 right |

  The gap on semantic questions holds with second grades (p = 0.003 at 5M, p < 0.001 at 50M). The gap on the others isn't
  significant at either size.
- The lead also came from questions answered by one document. On the 79 that needed several, the two were about even
  (61 and 60 right at 5M, 50 and 51 at 50M).
- With second grades, agent search still led 33 to 12 at 5M and 47 to 20 at 50M where only one was right.
- Without the 50 questions also used in the pilot, agent search still led 320 to 304 of 346 at 5M (p = 0.026) and 305 to
  283 at 50M (p = 0.007).
- By the decision rule, agent search wins at both sizes. At 50M, RAG was cheaper but trailed by 7 points (90% range 3.5
  to 10.6), which is past the 3-point limit for "close enough".

## What it compares

| Approach | How it answers |
|---|---|
| Full prompt | Every document in the prompt, cached between questions |
| Agent search | The model searches and reads documents until it can answer |
| Keyword RAG | One BM25 search, then an answer from the 20 best excerpts |
| Hybrid RAG | Keyword and vector search, merged and reranked. Pilot only |

Claude Sonnet 5.5 answered every question. Claude Opus 5.5 graded the answers without seeing which approach wrote them.
[PROTOCOL.md](PROTOCOL.md) has the decision rule, written before any run, and every change made since.

## Limits

- An AI model did the grading, and I reviewed a sample of the grades. A second model, Claude Sonnet 5.5, regraded every 5M and 50M question where the two approaches got different grades. Both sets of grades are published.
- The documents are synthetic. Real ones are messier.
- Only one answering model was tested. Others may differ.
- The 5M and 50M results are for keyword RAG only. RAG with strong vector search might close much of the gap. Hybrid RAG used small open models and found no more of the needed documents than
  keyword search on practice questions.
- The search tool for the agent is a plain text search that scans every document, which accounts for part of its wait at
  50M.
- Costs leave out building and hosting a search index, which favors RAG.
- Sizes up to 500K used 50 questions, too few to separate the approaches.
- Cost estimates below 100K tokens assume search costs the same as at 100K.

## Data

- [`docs/summary.csv`](docs/summary.csv): accuracy, cost and time for each approach and size
- [`docs/answers.csv`](docs/answers.csv): the grade, cost and time of every answer
- [`results/`](results): the full answers, sources and grading notes

## Run it yourself

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync --extra dev --extra hybrid
uv run pytest
```

Documents and questions come from [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench) (MIT). Put
its `questions.jsonl` in `data/` and download `all_documents.zip` (1.26 GB) from its v1.0.0 release.

```bash
uv run rag-crossover index path/to/all_documents.zip
uv run rag-crossover plan experiments/pilot.toml                # estimated cost, calls no model
uv run rag-crossover run experiments/pilot.toml --max-usd 40    # paid
uv run rag-crossover report experiments/pilot.toml
```

`run` uses the Anthropic SDK's normal sign-in, so no key is stored here. It saves every answer and picks up where it
stopped. Treat the spending limit as close, not exact, and set one in the Claude Console too.

MIT licensed. The benchmark's documents are not included.
