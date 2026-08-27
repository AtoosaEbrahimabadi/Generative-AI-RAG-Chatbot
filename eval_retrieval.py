"""Retrieval evaluation for the Italian-towns RAG chatbot.

Runs offline with no API key by default, so every number in the README can be
reproduced by anyone who clones the repo:

    python eval_retrieval.py

Options:
    --dense {lsa,google}   embedding backend (google needs GOOGLE_API_KEY)
    --k N                  cut-off for the headline recall figure (default 10)
    --ctx-k N              how many chunks the chatbot actually stuffs into the
                           prompt; context economy is measured here (default 4,
                           which is LangChain's as_retriever() default)
    --failures             print every question the best method got wrong
    --markdown             emit the README results tables
"""

from __future__ import annotations

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

from rag_core import (
    BM25,
    GoogleDense,
    LsaDense,
    legacy_split,
    rank,
    rrf,
    town_split,
)

HERE = Path(__file__).parent
KS = [1, 3, 5, 10]
METHODS = ("bm25", "dense", "hybrid")


def load_questions() -> tuple[list[dict], list[dict]]:
    data = json.loads((HERE / "golden_set.json").read_text(encoding="utf-8"))
    qs = data["questions"]
    return [q for q in qs if q["towns"]], [q for q in qs if not q["towns"]]


def hit_indices(chunks, towns: list[str]) -> set[int]:
    """Which chunks count as correct for this question.

    A chunk is correct if it is the entry for one of the gold towns. Under the
    legacy splitter one chunk holds many towns; it still counts as correct if
    the gold town's text is inside it. That is deliberately generous to the old
    pipeline -- and the reason recall alone cannot tell the two apart.
    """
    out = set()
    for i, c in enumerate(chunks):
        if c.town in towns:
            out.add(i)
        elif c.town is None and any(f". {t}" in c.text for t in towns):
            out.add(i)
    return out


def build(texts, dense_backend):
    bm25 = BM25(texts)
    dense = dense_backend(texts)
    return {
        "bm25": lambda q: rank(bm25.scores(q)),
        "dense": lambda q: rank(dense.scores(q)),
        "hybrid": lambda q: rrf(
            [rank(bm25.scores(q)), rank(dense.scores(q))], n=len(texts)
        ),
    }


def evaluate(chunks, questions, dense_backend, k_report, ctx_k, gold_tokens_by_town):
    """Returns per-method metrics plus the per-question rank of the first hit."""
    texts = [c.text for c in chunks]
    retrievers = build(texts, dense_backend)

    stats = {
        m: {
            "hits": {k: 0 for k in KS},
            "mrr": 0.0,
            "ctx_tokens": 0,
            "answer_tokens": 0,
            "by_type": defaultdict(lambda: [0, 0]),
            "first_hit": {},
        }
        for m in METHODS
    }

    for q in questions:
        gold = hit_indices(chunks, q["towns"])
        # How many tokens of genuinely relevant prose exist for this question --
        # measured from the town entries themselves, not from whatever chunk
        # happens to contain them.
        answer_len = sum(gold_tokens_by_town[t] for t in q["towns"])

        for m in METHODS:
            r = retrievers[m](q["question"])
            s = stats[m]

            for k in KS:
                if gold & set(r[:k]):
                    s["hits"][k] += 1

            pos = next((i for i, d in enumerate(r) if d in gold), None)
            s["first_hit"][q["id"]] = pos
            if pos is not None:
                s["mrr"] += 1.0 / (pos + 1)

            bucket = s["by_type"][q["type"]]
            bucket[1] += 1
            if pos is not None and pos < k_report:
                bucket[0] += 1

            # Context economy at the k the chatbot really uses.
            s["ctx_tokens"] += sum(chunks[i].n_tokens for i in r[:ctx_k])
            s["answer_tokens"] += min(
                answer_len,
                sum(chunks[i].n_tokens for i in r[:ctx_k] if i in gold),
            )

    n = len(questions)
    for s in stats.values():
        s["recall"] = {k: v / n for k, v in s["hits"].items()}
        s["mrr"] /= n
        s["signal"] = s["answer_tokens"] / s["ctx_tokens"] if s["ctx_tokens"] else 0.0
        s["ctx_tokens"] /= n
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", choices=["lsa", "google"], default="lsa")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ctx-k", type=int, default=4)
    ap.add_argument("--failures", action="store_true")
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--prompt-tokens", type=int, default=120)
    ap.add_argument("--output-tokens", type=int, default=60)
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--input-price", type=float, default=0.30)
    ap.add_argument("--output-price", type=float, default=2.50)
    ap.add_argument("--price-note", default="gemini-2.5-flash, Aug 2026")
    args = ap.parse_args()

    raw = io.open(HERE / "knowledge.txt", encoding="utf-8").read()
    answerable, unanswerable = load_questions()
    backend = GoogleDense if args.dense == "google" else LsaDense

    town_chunks = town_split(raw)
    gold_tokens_by_town = {c.town: c.n_tokens for c in town_chunks if c.town}

    pipelines = {
        "legacy — CharacterTextSplitter(chunk_size=1000)": legacy_split(raw),
        "fixed — one chunk per town": town_chunks,
    }

    print(f"knowledge.txt : {len(raw):,} characters")
    print(f"golden set    : {len(answerable)} answerable + {len(unanswerable)} unanswerable")
    print(f"dense backend : {args.dense}")
    print(f"context at k  : {args.ctx_k} (what the chatbot pastes into the prompt)\n")

    results = {}
    for label, chunks in pipelines.items():
        sizes = [c.n_tokens for c in chunks]
        stats = evaluate(
            chunks, answerable, backend, args.k, args.ctx_k, gold_tokens_by_town
        )
        results[label] = (chunks, stats)

        print(f"=== {label} ===")
        print(f"  {len(chunks)} chunks | largest {max(sizes):,} tok | "
              f"median {sorted(sizes)[len(sizes) // 2]:,} tok")
        print("  {:<8}{}  {:>7}  {:>12}  {:>10}".format(
            "method", "".join(f"  R@{k:<4}" for k in KS), "MRR", "ctx tok/q", "signal"))
        for m in METHODS:
            s = stats[m]
            print(f"  {m:<8}" + "".join(f"  {s['recall'][k]:>6.1%}" for k in KS)
                  + f"  {s['mrr']:>7.3f}  {s['ctx_tokens']:>12,.0f}  {s['signal']:>10.1%}")
        print()

    # Per-type breakdown and failures for the fixed pipeline only.
    chunks, stats = results["fixed — one chunk per town"]
    print(f"=== fixed pipeline: recall@{args.k} by question type ===")
    types = sorted({q["type"] for q in answerable})
    print("  {:<12}{}".format("type", "".join(f"{m:>10}" for m in METHODS)))
    for t in types:
        row = f"  {t:<12}"
        for m in METHODS:
            hit, tot = stats[m]["by_type"][t]
            row += f"{hit}/{tot:<8}"
        print(row)
    print()

    if args.failures:
        print(f"=== questions not answered in the top {args.k} (fixed pipeline) ===")
        by_id = {q["id"]: q for q in answerable}
        any_fail = False
        for qid in sorted(by_id):
            miss = [m for m in METHODS
                    if (p := stats[m]["first_hit"][qid]) is None or p >= args.k]
            near = {m: stats[m]["first_hit"][qid] for m in METHODS}
            if miss:
                any_fail = True
                q = by_id[qid]
                print(f"  [{qid:>2}] ({q['type']}) {q['question']}")
                print(f"       gold: {', '.join(q['towns'])}  ranks: {near}  missed by: {miss}")
        # Also surface anything no method put first -- these are the near misses
        # that recall@10 hides completely.
        print(f"\n=== ranked below position 1 by every method (hidden by recall@{args.k}) ===")
        for qid in sorted(by_id):
            if all((p := stats[m]["first_hit"][qid]) is not None and p > 0 for m in METHODS):
                q = by_id[qid]
                ranks = {m: stats[m]["first_hit"][qid] + 1 for m in METHODS}
                print(f"  [{qid:>2}] ({q['type']}) {q['question']}")
                print(f"       gold: {', '.join(q['towns'])}  rank of first hit: {ranks}")
        if not any_fail:
            print("  (nothing missed outright)")
        print()

    # Token cost. Context size is measured; the rest are stated assumptions, so
    # the arithmetic is reproducible and the assumptions are visible.
    print("=== cost per conversation ===")
    print(f"  assumptions: {args.prompt_tokens} tokens of system prompt + question, "
          f"{args.output_tokens} tokens of answer, {args.turns} turns")
    print(f"  prices: ${args.input_price:.2f}/M input, ${args.output_price:.2f}/M output "
          f"({args.price_note})")
    print("  {:<44}{:>12}{:>13}{:>14}".format("pipeline", "tok/turn", "$/turn", f"${args.turns}-turn"))
    for label, (chunks, stats) in results.items():
        ctx = stats["hybrid"]["ctx_tokens"]
        tin = ctx + args.prompt_tokens
        per = (tin * args.input_price + args.output_tokens * args.output_price) / 1e6
        print(f"  {label:<44}{tin:>12,.0f}{per:>13.5f}{per * args.turns:>14.4f}")
    print()

    if args.markdown:
        print("--- README tables ---\n")
        for label, (chunks, stats) in results.items():
            print(f"**{label}** — {len(chunks)} chunks\n")
            print("| retriever | recall@1 | recall@3 | recall@10 | MRR | context tokens/query | answer-bearing share |")
            print("|---|---|---|---|---|---|---|")
            for m in METHODS:
                s = stats[m]
                print(f"| {m} | {s['recall'][1]:.1%} | {s['recall'][3]:.1%} | "
                      f"{s['recall'][10]:.1%} | {s['mrr']:.3f} | "
                      f"{s['ctx_tokens']:,.0f} | {s['signal']:.1%} |")
            print()


if __name__ == "__main__":
    main()
