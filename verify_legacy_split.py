"""Check that legacy_split() really matches LangChain's CharacterTextSplitter.

The README's central claim -- that the original pipeline produced 2 chunks, one
holding all 25 towns -- rests on rag_core.legacy_split() faithfully reproducing
the splitter the first version used. That function is a reimplementation, so
this script checks it against the real library when it is installed:

    pip install langchain-text-splitters
    python verify_legacy_split.py

Skips with a clear message if the library is absent, so it never fails a run
just because the optional dependency is missing.
"""

import io
import sys
from pathlib import Path

from rag_core import legacy_split

try:
    from langchain_text_splitters import CharacterTextSplitter
except ImportError:
    sys.exit("langchain-text-splitters not installed -- skipping.\n"
             "  pip install langchain-text-splitters")

raw = io.open(Path(__file__).parent / "knowledge.txt", encoding="utf-8").read()
# TextLoader opens in text mode, so CRLF is normalised to LF before splitting.
text = raw.replace("\r\n", "\n").replace("\r", "\n")

theirs = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0).split_text(text)
ours = [c.text for c in legacy_split(text)]

print(f"CharacterTextSplitter : {len(theirs)} chunks, sizes {[len(c) for c in theirs]}")
print(f"legacy_split()        : {len(ours)} chunks, sizes {[len(c) for c in ours]}")

if theirs == ours:
    print("\nIDENTICAL -- the README's 'before' numbers describe the real splitter.")
else:
    print("\nDIFFERENT. The reimplementation has drifted from the library.")
    for i, (a, b) in enumerate(zip(theirs, ours)):
        if a != b:
            print(f"  first difference at chunk {i}: {len(a)} vs {len(b)} chars")
            break
    sys.exit(1)
