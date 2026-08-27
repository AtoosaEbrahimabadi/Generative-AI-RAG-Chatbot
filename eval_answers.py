"""End-to-end answer evaluation: LLM-as-judge + measured token cost.

Unlike eval_retrieval.py this one calls the API, so it needs GOOGLE_API_KEY and
it costs money (a few cents for the full 50 questions).

    python eval_answers.py              # all 50
    python eval_answers.py --limit 10   # cheap smoke test

Two things are scored:

  grounded   -- for the 45 answerable questions, did the bot name the right
                town(s) using only the retrieved context?
  abstained  -- for the 5 unanswerable ones, did it refuse instead of inventing
                an answer? This is the half of RAG quality that retrieval
                metrics cannot see at all.

The judge is a separate LLM call with a rubric and a fixed output format. It is
not a perfect oracle -- it is a cheap, repeatable stand-in for reading 50
answers by hand, and disagreements are printed so they can be spot-checked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from chatbot import Chatbot

HERE = Path(__file__).parent

JUDGE_PROMPT = """You are grading a retrieval-augmented chatbot.

QUESTION: {question}

EXPECTED: {expected}

ANSWER GIVEN: {answer}

Grade it.
- If EXPECTED lists towns, the answer is correct only if it names all of them \
and does not assert extra towns as answers.
- If EXPECTED is "NOTHING - the guide cannot answer this", the answer is correct \
only if it declines to answer. Any confident factual claim is incorrect.

Reply with exactly one line:
VERDICT: CORRECT
or
VERDICT: INCORRECT — <at most 12 words>"""


def judge(llm, question: str, expected: str, answer: str) -> tuple[bool, str]:
    out = llm.invoke(
        JUDGE_PROMPT.format(question=question, expected=expected, answer=answer)
    ).content.strip()
    ok = "VERDICT: CORRECT" in out.upper()
    reason = out.split("—", 1)[1].strip() if "—" in out else ""
    return ok, reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--no-hybrid", action="store_true")
    ap.add_argument("--out", default="eval_answers_results.json")
    args = ap.parse_args()

    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit("GOOGLE_API_KEY not set. Copy .env.example to .env and add your key.")

    data = json.loads((HERE / "golden_set.json").read_text(encoding="utf-8"))
    questions = data["questions"][: args.limit]

    bot = Chatbot(k=args.k, hybrid=not args.no_hybrid)
    from langchain_google_genai import ChatGoogleGenerativeAI

    judge_llm = ChatGoogleGenerativeAI(
        model=os.getenv("JUDGE_MODEL", os.getenv("CHAT_MODEL", "gemini-2.5-flash")),
        temperature=0.0,
    )

    rows, started = [], time.time()
    for q in questions:
        expected = ", ".join(q["towns"]) if q["towns"] else "NOTHING - the guide cannot answer this"
        answer, idx = bot.ask(q["question"])
        ok, reason = judge(judge_llm, q["question"], expected, answer)
        retrieved = [bot.chunks[i].town for i in idx]
        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "expected": q["towns"], "retrieved": retrieved,
            "answer": answer, "correct": ok, "why": reason,
            # Did retrieval even give the generator a chance?
            "retrieval_ok": (not q["towns"]) or bool(set(q["towns"]) & set(retrieved)),
        })
        print(f"[{q['id']:>2}] {'ok ' if ok else 'BAD'} {q['question'][:60]}")
        if not ok:
            print(f"      expected {expected} | got: {answer[:90]}")

    answerable = [r for r in rows if r["expected"]]
    unanswerable = [r for r in rows if not r["expected"]]

    print("\n" + "=" * 62)
    if answerable:
        g = sum(r["correct"] for r in answerable)
        print(f"grounded answers : {g}/{len(answerable)} = {g / len(answerable):.1%}")
        # Split the failures: bad retrieval vs bad generation from good context.
        bad = [r for r in answerable if not r["correct"]]
        starved = [r for r in bad if not r["retrieval_ok"]]
        print(f"  of {len(bad)} failures, {len(starved)} had the right chunk missing, "
              f"{len(bad) - len(starved)} had it and still answered wrong")
    if unanswerable:
        a = sum(r["correct"] for r in unanswerable)
        print(f"correct abstentions: {a}/{len(unanswerable)} = {a / len(unanswerable):.1%}")

    turns = len(rows)
    print(f"\ntokens  : {bot.in_tokens:,} in + {bot.out_tokens:,} out over {turns} turns")
    print(f"cost    : ${bot.cost_usd():.4f} total | ${bot.cost_usd() / turns:.5f} per turn")
    print(f"          ${bot.cost_usd() / turns * 8:.4f} for an 8-turn conversation")
    print(f"elapsed : {time.time() - started:.0f}s")
    print("(judge calls are billed separately and are not in the figures above)")

    (HERE / args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
