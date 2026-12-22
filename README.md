# RAG Crossover

When is RAG worth it? This project compares four ways for a model to answer questions about a set of documents, at sizes
from 100,000 to 50 million tokens.

**[See the results and the calculator](https://mlgraham.com/rag-crossover/)**

## What I found

| Tokens | Questions | Vector RAG | Agent search | Keyword RAG |
|---|---|---|---|---|
| 5M | 396 | **96%**, 3.4¢, 4 s | 92%, 3.2¢, 8 s | 88%, 3.3¢, 3 s |
| 50M | 396 | **90%**, 3.4¢, 5 s | 88%, 4.5¢, 17 s | 81%, 3.3¢, 4 s |

Each cell shows the share correct, the average cost per question and the median time.

How often only one of two approaches got a question right, with p from a two-sided sign test:

| Tokens | Comparison | First grades | Second grades |
|---|---|---|---|
| 5M | Vector RAG, agent search | 25 to 12, p = 0.047 | 19 to 11, p = 0.20 |
| 5M | Vector RAG, keyword RAG | 37 to 5, p < 0.001 | 33 to 3, p < 0.001 |
| 5M | Agent search, keyword RAG | 36 to 17, p = 0.013 | 34 to 12, p = 0.002 |
| 50M | Vector RAG, agent search | 29 to 18, p = 0.14 | 27 to 16, p = 0.13 |
| 50M | Vector RAG, keyword RAG | 45 to 6, p < 0.001 | 41 to 3, p < 0.001 |
| 50M | Agent search, keyword RAG | 51 to 23, p = 0.002 | 48 to 21, p = 0.002 |

- **Small collections:** a full prompt is cheapest when questions come often. At 5 an hour, that holds up to about
  140,000 tokens. This is a cost estimate: the 50-question pilot was too small to separate the approaches on accuracy.
  When questions are rare, agent search is cheaper.
- **Vector RAG was at least as accurate as agent search at 5M and 50M.** It got more right at both sizes, but not by enough
  to call it a clear win. It took half the time at 5M and under a third at 50M, where it also cost about a quarter less.
- **At 50M, the choice depends on volume and speed.** Vector RAG saves about 1¢ per question. At 100 questions a day that's
  about $30 a month, which may not cover maintaining an index. At thousands a day, it probably does.
- **I wouldn't assume an agent needs a vector pipeline.** Start with the prompt, then let the model search. Add an index when
  speed, volume or measured accuracy justifies maintaining it.
- **Vector RAG clearly beat keyword RAG** at both sizes, for about the same cost.
- **Keyword RAG struggled with questions worded differently from the documents.** The benchmark calls these "semantic".

  | Questions | Vector RAG, 5M | Agent, 5M | Keyword, 5M | Vector RAG, 50M | Agent, 50M | Keyword, 50M |
  |---|---|---|---|---|---|---|
  | 96 semantic | 94 right | 88 right | 70 right | 82 right | 82 right | 59 right |
  | Other 300 | 285 right | 278 right | 277 right | 276 right | 265 right | 260 right |

- By the decision rule, which leaves out the cost of an index, vector RAG wins at 50M. 5M isn't settled: agent search was slightly cheaper, and its gap to vector
  RAG could be inside or outside the 3-point limit for "close enough".
- **This changes the first version of these results,** published 2026-12-16. It only tested keyword RAG at these sizes and
  found agent search more accurate. Vector RAG was added on 2026-12-21, with its setup and comparison published before it
  ran. [PROTOCOL.md](PROTOCOL.md) has the details.

## What it compares

| Approach | How it answers |
|---|---|
| Full prompt | Every document in the prompt, cached between questions |
| Agent search | The model searches the documents with grep-style patterns and reads them until it can answer, in up to 20 steps. It has no index or vector search |
| Vector RAG | One search that merges `voyage-4-large` embeddings with BM25 and reranks with `rerank-3`, then an answer from the 20 best excerpts. 5M and 50M only |
| Keyword RAG | One BM25 search, then an answer from the 20 best excerpts |
| Hybrid RAG | Like vector RAG, with small open models. Pilot only |

Claude Sonnet 5.5 answered every question. Claude Opus 5.5 graded the answers without seeing which approach wrote them.
[PROTOCOL.md](PROTOCOL.md) has the decision rule, written before any run, and every change made since.

## Limits

- An AI model did the grading, and I reviewed a sample of the grades. A second model, Claude Sonnet 5.5, regraded every 5M and 50M question where the approaches got different grades. Both sets of grades are published.
- The documents are synthetic. Real ones are messier.
- Only one answering model was tested. Others may differ.
- RAG was tuned on separate practice questions. Agent search wasn't tuned.
- Vector RAG ran five days after the other approaches, which can affect its times. They include calls to Voyage AI.
- The search tool for the agent is a plain text search that scans every document, which accounts for part of its wait at
  50M.
- Nothing was tested between 500K and 5M tokens. Neither was vector RAG below 5M or an agent with vector search as its tool.
- Costs leave out building and hosting a search index, which favors RAG. Embedding the 50M collection would cost under $5
  at Voyage's list price.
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
uv run rag-crossover recall experiments/tune-vector-50m.toml    # vector search setups, needs a Voyage key
uv run rag-crossover report experiments/pilot.toml
```

`run` uses the Anthropic SDK's normal sign-in, so no key is stored here. It saves every answer and picks up where it
stopped. Treat the spending limit as close, not exact, and set one in the Claude Console too.

MIT licensed. The benchmark's documents are not included.
