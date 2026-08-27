"""RAG chatbot over a guide to 25 lesser-known Italian towns.

Retrieval lives in rag_core.py, which is the same module eval_retrieval.py
measures -- so the pipeline reported in the README is the pipeline that runs
here, not a second implementation that happens to look similar.

    cp .env.example .env      # then add your key
    python chatbot.py
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from rag_core import BM25, GoogleDense, rank, rrf, town_split

HERE = Path(__file__).parent

# Pinning a specific model version is what broke the first version of this
# project: gemini-1.5-flash-latest and models/embedding-001 were both retired.
# The IDs are configurable so a retirement is a one-line .env change, and the
# defaults are checked against ai.google.dev/gemini-api/docs/changelog.
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_EMBED_MODEL = "models/gemini-embedding-001"

# USD per 1M tokens for DEFAULT_CHAT_MODEL. Override in .env when prices move.
DEFAULT_INPUT_PRICE = 0.30
DEFAULT_OUTPUT_PRICE = 2.50

SYSTEM_PROMPT = """You answer questions about lesser-known Italian towns using \
only the context below.

Rules:
- Use only the context. Do not add facts from your own knowledge.
- If the context does not contain the answer, say exactly: "The guide doesn't \
cover that." Do not guess.
- If several towns fit, name all of them.
- Answer in at most three sentences.

Context:
{context}"""


class Chatbot:
    def __init__(self, k: int = 4, hybrid: bool = True, embed_model: str | None = None):
        from langchain_google_genai import ChatGoogleGenerativeAI

        raw = io.open(HERE / "knowledge.txt", encoding="utf-8").read()
        self.chunks = town_split(raw)
        self.texts = [c.text for c in self.chunks]
        self.k = k
        self.hybrid = hybrid

        self.dense = GoogleDense(self.texts, model=embed_model or DEFAULT_EMBED_MODEL)
        self.bm25 = BM25(self.texts) if hybrid else None

        self.llm = ChatGoogleGenerativeAI(
            model=os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL), temperature=0.0
        )
        self.in_tokens = 0
        self.out_tokens = 0

    def retrieve(self, query: str) -> list[int]:
        d = rank(self.dense.scores(query))
        if not self.hybrid:
            return d[: self.k]
        b = rank(self.bm25.scores(query))
        return rrf([b, d], n=len(self.texts))[: self.k]

    def ask(self, query: str) -> tuple[str, list[int]]:
        idx = self.retrieve(query)
        context = "\n\n".join(self.texts[i] for i in idx)
        messages = [
            ("system", SYSTEM_PROMPT.format(context=context)),
            ("human", query),
        ]
        response = self.llm.invoke(messages)

        usage = getattr(response, "usage_metadata", None) or {}
        self.in_tokens += usage.get("input_tokens", 0)
        self.out_tokens += usage.get("output_tokens", 0)
        return response.content, idx

    def cost_usd(self) -> float:
        pin = float(os.getenv("INPUT_PRICE_PER_M", DEFAULT_INPUT_PRICE))
        pout = float(os.getenv("OUTPUT_PRICE_PER_M", DEFAULT_OUTPUT_PRICE))
        return (self.in_tokens * pin + self.out_tokens * pout) / 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4, help="chunks pasted into the prompt")
    ap.add_argument("--no-hybrid", action="store_true", help="dense retrieval only")
    args = ap.parse_args()

    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY not set. Copy .env.example to .env and add your key.")

    try:
        bot = Chatbot(k=args.k, hybrid=not args.no_hybrid)
    except Exception as exc:  # noqa: BLE001
        sys.exit(
            f"Could not start: {exc}\n\n"
            "If this is a 404 on the model name, the pinned model has been retired. "
            "Set CHAT_MODEL / EMBED_MODEL in .env to a current one -- see "
            "https://ai.google.dev/gemini-api/docs/changelog"
        )

    print(f"{len(bot.chunks)} chunks indexed. Ask about the towns, or 'exit'.")
    print("-" * 60)

    turns = 0
    while True:
        try:
            query = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        answer, idx = bot.ask(query)
        turns += 1
        sources = ", ".join(bot.chunks[i].town or "(intro)" for i in idx)
        print(f"\n{answer}")
        print(f"\n  retrieved: {sources}")

    if turns:
        print(
            f"\n{turns} turns | {bot.in_tokens:,} in + {bot.out_tokens:,} out tokens "
            f"| ${bot.cost_usd():.4f} (${bot.cost_usd() / turns:.5f}/turn)"
        )


if __name__ == "__main__":
    main()
