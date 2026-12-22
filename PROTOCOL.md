# Protocol

Draft of 2026-12-16, before any paid run. Once a run starts, changes go in a dated list at the end.

## Question

At each collection size and traffic level, which approach is cheapest among those about as accurate as the best?

## Collections

- Questions are put in groups. Each group's gold documents fill at most half of the smallest
  collection, which is enough to keep every question.
- A collection is a group's gold documents plus randomly chosen others, up to the target size. For one group, a
  larger collection contains all of a smaller one, so only size changes.
- Document order is shuffled, so the position of a gold document says nothing.
- Other documents may also help answer a question. That makes larger collections slightly easier, for every approach.
- High-level questions are left out: they describe the whole company, so their answer depends on the collection.

## Questions

A fixed 20% of questions (`dev`) are for tuning. Results use only the rest (`test`), in the benchmark's own mix of types.

## Fairness

- All approaches share one instruction, one model, one effort level and one answer format.
- Refusals, cut-off answers and empty answers count as wrong.
- There is no automatic switch to another model.

## Grading

Claude Opus 5.5 grades each answer against the benchmark's reference answer and facts, without seeing which approach
wrote it. No person checks the grades, and every published result must say so.

## Decision rule

- Accuracy is the share of correct answers. Approaches are compared on the same questions.
- The gap to the most accurate approach gets a 90% bootstrap range. **Close enough** means the whole range is within
  3 points. **Worse** means the whole range is beyond 3 points. Anything else is **unclear**.
- The winner is the cheapest approach that is close enough. If a cheaper one is unclear, the result is not settled.
- The range does not allow for questions in one group sharing documents, or for picking the best approach from the
  same data.

## Cost

Costs use the dated price file named in the experiment. For `full_prompt`, cost depends on traffic: questions are
assumed to arrive at random and the cheapest of no cache, a 5-minute cache or a 1-hour cache is used. Building and
hosting a search index is not included, which favors `keyword_rag` and `hybrid_rag`.

## Pilot

50 questions, one model, three sizes. It checks the harness and replaces the cost guesses. It is too small to settle
a 3-point difference, so it produces no published claim.

## Vector search test

Added 2026-12-21, after the results above were published and before any run of this test.

**Why:** the 5-million and 50-million-token results only cover keyword RAG. Most of agent search's lead came from questions
worded differently from the documents, which is where vector search should help most. This test asks whether agent search
still leads against RAG with a strong hosted embedding model.

- **New approach, `vector_rag`:** one search with Voyage AI's `voyage-4-large` embeddings, then an answer from the 20 best
  excerpts. Documents are split the same way as for keyword RAG. The instruction, answering model, effort, grader and
  prices stay the same.
- **Choosing the setup:** three are compared on the 94 tuning questions at 5 million tokens: vectors alone, vectors
  reranked by `rerank-3`, and vectors merged with keyword search and then reranked. Reranking picks from the 50 best
  excerpts. The setup that finds the largest share of needed documents is used at both sizes. If two are within 1 point,
  the one with fewer steps is used. No answers are generated for this, and it is settled before any test question is
  searched.
  - **Result at 5 million, 2026-12-21:** keyword search found 96.7% of needed documents, vectors alone 99.2%, vectors with
    reranking 99.5% and vectors merged with keywords and reranked 99.5%. The rule picks vectors alone.
  - **Added after seeing that result:** those scores are too close to 100% to separate the setups, and reranking could
    matter more in a larger collection. The same comparison is run on the same 94 tuning questions at 50 million tokens.
    Its winner, under the same 1-point rule, is used at both sizes, whichever setup that is.
  - **Result at 50 million, 2026-12-21:** keyword search 89.4%, vectors alone 87.0%, vectors with reranking 94.0% and
    vectors merged with keywords and reranked 95.7%. The last one wins by more than 1 point and is used at both sizes.
- **Test:** the same 396 questions and the same collections at 5 million and 50 million tokens. Agent search and keyword
  RAG are not run again.
- **Main comparison:** agent search against `vector_rag` at each size, with a two-sided sign test and the decision rule
  above.
- **Planned splits:** the 96 semantic questions and the other 300, since that is where the earlier gap was.
- **Second grades:** Claude Sonnet 5.5 regrades every question where the three approaches got different grades. Both sets of
  results are reported.
- **Cost:** embedding the question and reranking count toward the cost per question, at Voyage's list price. Embedding the
  documents is reported separately, because building an index is left out for every approach.
- **Limits known in advance:** these runs happen on a later day than the others, which can affect time per answer. The
  time also includes calls to Voyage over the network.
- Results are published whichever way they come out.

## Changes

- 2026-12-16, before any run: collections are sized with a measured 2.46 characters per token. The smallest went from
  50,000 to 100,000 tokens, because some questions' documents nearly filled the smaller one.
- 2026-12-16, after the pilot: two approaches with identical scores were reported as settled. The low end of the gap is
  now never closer to zero than 3 divided by the number of questions, so a tie on 50 questions is unclear.
- 2026-12-16, before the main tests: hybrid search was dropped. On tuning questions, without any model calls, it found no
  more of the needed documents than keyword search at 20 excerpts. Keyword RAG uses 20 excerpts: on 94 tuning questions at
  5 million tokens, 5, 10 and 20 excerpts gave 70%, 80% and 83% correct.
- 2026-12-16, before the main tests: they use all 396 test questions. Results are also reported without the 50 used in the
  pilot.
- 2026-12-16, during the 5-million-token test: the planned hand check of 30 answers was dropped. Instead, a second model
  regrades every answer where the two approaches got different grades, and both sets of results are reported.
- 2026-12-16, with 219 questions answered by both approaches at 5 million tokens: the 50-million-token test was set to all
  396 questions, and a planned full-prompt test on 79 multi-document questions was dropped as too small to settle anything.
- 2026-12-16, after the 5-million-token test: Claude Sonnet 5.5 was chosen as the second grader. It also wrote the answers,
  for both approaches.
- 2026-12-16, after publishing: the author reviewed a sample of the grades. No grades were changed.
- 2026-12-16, after publishing: results were split by question type, which was not planned. Most of agent search's lead came from
  the benchmark's "semantic" questions, so the findings now say so and name keyword RAG.
- 2026-12-21, before any run of it: the vector search test was added.
- 2026-12-21, after the 5-million setup comparison and before any test question was searched: the setup is chosen at
  50 million tokens instead, because all three were near 100% at 5 million.
