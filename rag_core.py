"""Chunking and retrieval for the Italian-towns RAG chatbot.

Kept dependency-light on purpose: numpy and scikit-learn only, so the
evaluation in eval_retrieval.py runs offline, with no API key and no model
download, and anybody can reproduce the numbers in the README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Rough tokens-per-character for English prose. Used to report context size in
# tokens without pulling in a tokenizer.
CHARS_PER_TOKEN = 4.0


@dataclass
class Chunk:
    text: str
    town: str | None  # the town this chunk describes, or None for front matter

    @property
    def n_tokens(self) -> int:
        return round(len(self.text) / CHARS_PER_TOKEN)


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------

def legacy_split(text: str, chunk_size: int = 1000) -> list[Chunk]:
    """Reproduce LangChain's CharacterTextSplitter(chunk_size=1000, overlap=0).

    This is what the first version of the chatbot used. CharacterTextSplitter
    splits on its separator ("\\n\\n" by default) and only then merges the
    pieces up to chunk_size -- it never splits a piece that is already larger
    than chunk_size, it just emits it and logs a warning.

    knowledge.txt separates towns with single newlines, so there are almost no
    blank lines to split on and nearly the whole file survives as one piece.
    Keeping this function in the repo is what lets the eval measure the old
    behaviour against the new one instead of just asserting it got better.
    """
    pieces = [p for p in text.split("\n\n") if p.strip()]

    merged: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) + 2 + len(piece) <= chunk_size:
            buf = f"{buf}\n\n{piece}"
        else:
            merged.append(buf)
            buf = piece
    if buf:
        merged.append(buf)

    return [Chunk(text=m, town=_dominant_town(m)) for m in merged]


TOWN_HEADING = re.compile(r"^\s*(\d{1,2})\.\s*(.+?)\s*$")


def town_split(text: str) -> list[Chunk]:
    """Split knowledge.txt on its real structure: one chunk per numbered town.

    The document is a numbered list -- "1. Castelmezzano", "2. Sant'Agata
    Feltria", and so on. Each entry is a self-contained description, which is
    exactly the unit a question is asked about, so it is the right retrieval
    unit. Anything before entry 1 becomes a single front-matter chunk.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    chunks: list[Chunk] = []
    current_town: str | None = None
    buf: list[str] = []
    expected = 1

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            chunks.append(Chunk(text=body, town=current_town))

    for line in lines:
        m = TOWN_HEADING.match(line)
        # Only treat "N. Name" as a heading when N is the number we are waiting
        # for, so a sentence that happens to start with a digit cannot split a
        # town in half.
        if m and int(m.group(1)) == expected and len(m.group(2)) < 60:
            flush()
            current_town = m.group(2)
            buf = [line.strip()]
            expected += 1
        else:
            buf.append(line)
    flush()

    return chunks


def _dominant_town(block: str) -> str | None:
    """Which town does this block mostly describe? None if it spans many."""
    found = TOWN_HEADING.findall(block)
    names = [n for _, n in found if len(n) < 60]
    return names[0] if len(names) == 1 else None


# --------------------------------------------------------------------------
# Retrievers
# --------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9']+")


def _tokenize(s: str) -> list[str]:
    return _WORD.findall(s.lower())


class BM25:
    """Okapi BM25. ~30 lines, no dependency, and it is the strongest baseline
    for questions that reuse a rare word from the source ("Sagrantino")."""

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [_tokenize(d) for d in corpus]
        self.doc_len = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(self.docs) else 0.0
        self.n = len(self.docs)

        self.vocab: dict[str, int] = {}
        for d in self.docs:
            for w in d:
                self.vocab.setdefault(w, len(self.vocab))

        self.tf = np.zeros((self.n, len(self.vocab)), dtype=np.float32)
        for i, d in enumerate(self.docs):
            for w in d:
                self.tf[i, self.vocab[w]] += 1.0

        df = (self.tf > 0).sum(axis=0)
        # Robertson/Sparck-Jones idf with the +1 smoothing that keeps it positive.
        self.idf = np.log(1.0 + (self.n - df + 0.5) / (df + 0.5)).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        idx = [self.vocab[w] for w in _tokenize(query) if w in self.vocab]
        if not idx:
            return np.zeros(self.n, dtype=np.float32)
        tf = self.tf[:, idx]
        denom = tf + self.k1 * (1 - self.b + self.b * (self.doc_len / self.avgdl))[:, None]
        return (self.idf[idx] * (tf * (self.k1 + 1)) / denom).sum(axis=1)


class LsaDense:
    """Dense vector retrieval via TF-IDF + truncated SVD (latent semantic
    analysis), cosine similarity.

    This is deliberately NOT a neural embedding model: it needs no API key and
    no download, so the reported numbers are reproducible by anyone who clones
    the repo. `GoogleDense` below is the backend the chatbot itself uses; the
    eval can run either.
    """

    name = "lsa"

    def __init__(
        self,
        corpus: list[str],
        n_components: int | None = None,
        var_target: float = 0.80,
        seed: int = 0,
    ):
        """n_components is chosen by explained variance, not by eval score.

        Retrieval quality is genuinely sensitive to this value (see the sweep in
        the README), which makes it tempting to set it to whatever scores best
        on the golden set. That is fitting the hyperparameter to the test set.
        The default instead keeps the smallest number of components that retains
        `var_target` of the variance -- a rule fixed before looking at any
        score. Pass n_components explicitly to reproduce the sweep.
        """
        self.vec = TfidfVectorizer(sublinear_tf=True, stop_words="english")
        X = self.vec.fit_transform(corpus)
        full = max(min(X.shape) - 1, 1)

        if n_components is None:
            probe = TruncatedSVD(n_components=full, random_state=seed).fit(X)
            cumulative = probe.explained_variance_ratio_.cumsum()
            n_components = int((cumulative >= var_target).argmax() + 1)

        self.n_components = max(min(n_components, full), 1)
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=seed)
        self.emb = normalize(self.svd.fit_transform(X))
        self.explained_variance = float(self.svd.explained_variance_ratio_.sum())

    def scores(self, query: str) -> np.ndarray:
        q = normalize(self.svd.transform(self.vec.transform([query])))
        return (self.emb @ q.T).ravel()


class GoogleDense:
    """The embedding backend the deployed chatbot uses (models/embedding-001).

    Requires GOOGLE_API_KEY. Selected with `--dense google`; the offline LSA
    backend is the default so the eval always runs.
    """

    name = "google"

    def __init__(self, corpus: list[str], model: str = "models/embedding-001"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self.client = GoogleGenerativeAIEmbeddings(model=model)
        self.emb = normalize(np.array(self.client.embed_documents(corpus)))

    def scores(self, query: str) -> np.ndarray:
        q = normalize(np.array([self.client.embed_query(query)]))
        return (self.emb @ q.T).ravel()


def rank(scores: np.ndarray) -> list[int]:
    """Indices best-first. Ties broken by index so runs are deterministic."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf(rankings: list[list[int]], n: int, k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion.

    Fuses BM25 and dense results by rank rather than by score, so the two do
    not need their scores normalised onto a common scale -- which is the usual
    place a hand-rolled hybrid goes wrong. k=60 is the value from the original
    RRF paper.
    """
    fused = np.zeros(n, dtype=float)
    for ranking in rankings:
        for pos, doc in enumerate(ranking):
            fused[doc] += 1.0 / (k + pos + 1)
    return rank(fused)
