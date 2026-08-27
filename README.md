# Generative AI RAG Chatbot — with a retrieval evaluation

A retrieval-augmented chatbot answering questions about 25 lesser-known Italian
towns, built with Gemini and LangChain.

The interesting part is not the chatbot. It is the evaluation next to it: a
50-question golden set and a scoring harness that runs offline, with no API key,
so every number below can be reproduced by anyone who clones this repo. Building
it found a bug that had been silently disabling retrieval since the first commit.

```bash
pip install -r requirements.txt
python eval_retrieval.py            # reproduces every table below, no key needed
```

---

## Results

45 answerable questions, 5 unanswerable. `recall@k` = share of questions with a
correct chunk in the top *k*. `answer-bearing share` = of the text pasted into
the prompt, how much of it is the entry that actually answers the question.

**Before — `CharacterTextSplitter(chunk_size=1000)`, 2 chunks**

| retriever | recall@1 | recall@3 | recall@10 | MRR | context tokens/query | answer-bearing share |
|---|---|---|---|---|---|---|
| bm25 | 95.6% | 100.0% | 100.0% | 0.978 | 4,011 | 4.1% |
| dense | 100.0% | 100.0% | 100.0% | 1.000 | 4,011 | 4.1% |
| hybrid | 100.0% | 100.0% | 100.0% | 1.000 | 4,011 | 4.1% |

**After — one chunk per town, 26 chunks**

| retriever | recall@1 | recall@3 | recall@10 | MRR | context tokens/query | answer-bearing share |
|---|---|---|---|---|---|---|
| bm25 | 91.1% | 97.8% | 100.0% | 0.940 | 620 | 25.8% |
| dense | **95.6%** | 100.0% | 100.0% | **0.978** | 622 | 26.3% |
| hybrid | 91.1% | 100.0% | 100.0% | 0.952 | 620 | 26.3% |

Cost, at $0.30/M input and $2.50/M output (`gemini-2.5-flash`, August 2026),
assuming 120 tokens of prompt and question and a 60-token answer:

| pipeline | input tokens/turn | $/turn | $/8-turn conversation |
|---|---|---|---|
| before | 4,131 | $0.00139 | $0.0111 |
| after | 740 | $0.00037 | **$0.0030** |

Same answers, 3.7× cheaper.

---

## One failure mode the eval caught

**Retrieval was not running at all.**

`knowledge.txt` separates its 25 town entries with single newlines. LangChain's
`CharacterTextSplitter` splits on `"\n\n"` by default and only *then* merges
pieces up to `chunk_size` — it never subdivides a piece that is already larger
than the limit. The file contains exactly two blank lines, both inside entry 25.

So the "chunked" knowledge base was **2 chunks, the first of which is 15,606
characters containing all 25 town headings**. With a retriever returning the top
4, every single query retrieved the entire document. The vector store was real,
the embeddings were real, and the ranking they produced was decorative: there was
nothing to choose between.

It went unnoticed because the chatbot's answers were *fine*. A 16 KB corpus fits
comfortably in the context window, so stuffing all of it in works. It would have
collapsed the moment the knowledge base outgrew the window — which is precisely
the situation RAG exists for.

**The metric that missed it was recall@10.** It reads 100% before the fix and
100% after. It is the headline retrieval number and it was blind to the bug,
because a chunk containing every answer trivially contains the right one. Two
metrics caught it:

- **answer-bearing share: 4.1% → 26.3%.** Ninety-six percent of the retrieved
  context was irrelevant prose the model had to read past.
- **context tokens per query: 4,011 → 620.**

The lesson I took from this: a retrieval metric that only asks *"was the answer
in there?"* cannot distinguish working retrieval from no retrieval. Something has
to measure what else came along with it.

## A second thing it caught

The first version pinned `gemini-1.5-flash-latest` and `models/embedding-001`.
Both are retired — `gemini-2.0-flash`, which is *newer* than the pinned chat
model, was discontinued on 1 June 2026, and `text-embedding-004`, newer than the
pinned embedding model, shut down in January 2026. Anyone who cloned this repo
got a 404 before they got an answer.

Model IDs now come from `.env` with current defaults, and a failed startup prints
the changelog URL instead of a raw stack trace.

---

## Honest notes on these numbers

- **Hybrid retrieval does not win here, and I kept the result rather than the
  narrative.** Dense alone beats BM25+dense fusion at rank 1 (95.6% vs 91.1%). I
  suspected Reciprocal Rank Fusion's `k=60` was the problem, since it is tuned
  for web-scale corpora and this one has 26 documents — so I swept `k` over
  {1, 5, 10, 20, 60} and weighted the two retrievers up to 3:1. It made almost no
  difference. On a corpus this small and this topically clean, dense retrieval is
  already near ceiling and fusing a weaker ranking in can only drag correct
  answers down. Hybrid is implemented and reported because that picture should
  change as the corpus grows; it is not on by default in the eval's headline row.
- **45 questions is a small sample.** One question is 2.2 points. The 95%
  confidence interval on the 95.6% figure is roughly ±6 points, so dense-vs-BM25
  is *not* a statistically meaningful gap — treat the ranking as suggestive.
- **recall@10 is saturated** on a 26-chunk corpus, where the top 10 is 38% of
  everything. recall@1 and MRR are the columns that discriminate.
- **The dense retriever here is TF-IDF + SVD (LSA), not a neural embedding
  model**, so the eval needs no key and no download. `--dense google` runs the
  same harness against the Gemini embeddings the chatbot actually uses.
- **The "before" numbers come from a reimplementation of
  `CharacterTextSplitter`,** kept in `rag_core.legacy_split()` so the old and new
  pipelines can be scored side by side without the old dependency.
  `python verify_legacy_split.py` asserts it is byte-identical to the real
  library, and skips cleanly when that library is not installed.
- **`n_components` was not tuned on the golden set.** LSA is genuinely sensitive
  to it (recall@1 ranges from 55.6% at 5 components to 95.6% at 20), which makes
  it tempting to pick the winner — that would be fitting a hyperparameter to the
  test set. The default keeps the smallest number of components retaining 80% of
  variance, a rule fixed before scoring, which lands on 20.

---

## How the evaluation works

`golden_set.json` holds 50 hand-written questions, each labelled with the towns
that genuinely answer it:

| type | count | what it tests |
|---|---|---|
| `lexical` | 21 | reuses a rare word from the source ("Sagrantino", "Volare") — BM25's strength |
| `paraphrase` | 22 | no distinctive shared vocabulary — semantic matching |
| `multi` | 2 | more than one town is correct |
| `unanswerable` | 5 | not in the knowledge base; the bot should decline |

The five unanswerable questions never enter the retrieval metrics. They exist for
`eval_answers.py`, because "did it refuse to make something up?" is half of RAG
quality and no retrieval metric can see it.

```bash
python eval_retrieval.py                  # offline, no key
python eval_retrieval.py --failures       # every question ranked below 1
python eval_retrieval.py --dense google   # against the real Gemini embeddings
python eval_answers.py --limit 10         # LLM-as-judge, needs a key, costs cents
```

`eval_answers.py` splits its failures into *retrieval never supplied the right
chunk* versus *it did and the model still got it wrong*, which is the difference
between a retrieval problem and a prompting problem.

### The two questions nothing gets right at rank 1

Both survive as honest failures rather than being patched away:

- *"Which town is slowly being cut off as the cliffs around it crumble away?"* —
  ranks the guide's introduction above Civita di Bagnoregio. The intro paragraph
  is about hidden, isolated towns in general, so it is a genuinely reasonable
  match.
- *"Which town has a hilltop fortress with panoramic views and draws food lovers
  every year?"* — every method returns San Leo. Two towns have hilltop fortresses
  with panoramic views; only the truffle-fair clause separates Sant'Agata Feltria
  from it, and no retriever weights that clause highly enough.

---

## Layout

```
chatbot.py           interactive bot; prints tokens and cost on exit
rag_core.py          chunking + BM25, LSA dense, and RRF hybrid retrieval
eval_retrieval.py    recall@k, MRR, context economy, cost   (no API key)
eval_answers.py      LLM-as-judge grounding + abstention     (needs a key)
golden_set.json      50 labelled questions
knowledge.txt        the corpus: 25 Italian towns
verify_legacy_split.py   checks the "before" baseline against the real library
```

`chatbot.py` and `eval_retrieval.py` import the same retrievers from
`rag_core.py`, so the pipeline measured above is the pipeline that runs — not a
second implementation that happens to resemble it.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # add your key from https://aistudio.google.com/apikey
python chatbot.py
```

## Licence

MIT — see [LICENSE](LICENSE).
