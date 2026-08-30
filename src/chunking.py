"""
Two chunking strategies, deliberately kept swappable so
tests/experiments/compare_chunking.py can A/B them on retrieval quality:

- fixed_size_chunks: naive fixed word-count windows with overlap. Cheap, but
  can slice a sentence (and a fact) in half at a chunk boundary.
- sentence_aware_chunks: packs whole sentences into a target size window with
  overlap measured in sentences, so it never splits a sentence, at the cost
  of some variance in chunk length.

Both operate on the article dicts produced by data/fetch_corpus.py:
{"id", "title", "cluster", "url", "text"}.
"""

import re
from dataclasses import dataclass

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    cluster: str
    url: str
    text: str


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]


def fixed_size_chunks(article: dict, chunk_words: int = 180, overlap_words: int = 30) -> list[Chunk]:
    words = re.sub(r"\s+", " ", article["text"]).strip().split(" ")
    chunks = []
    start = 0
    idx = 0
    step = max(chunk_words - overlap_words, 1)
    while start < len(words):
        window = words[start:start + chunk_words]
        if not window:
            break
        chunks.append(Chunk(
            chunk_id=f"{article['id']}_fx{idx:03d}",
            doc_id=article["id"],
            doc_title=article["title"],
            cluster=article["cluster"],
            url=article["url"],
            text=" ".join(window),
        ))
        idx += 1
        start += step
    return chunks


def sentence_aware_chunks(article: dict, target_words: int = 180, overlap_sentences: int = 1) -> list[Chunk]:
    sentences = split_sentences(article["text"])
    chunks = []
    idx = 0
    i = 0
    while i < len(sentences):
        window_sentences = []
        word_count = 0
        j = i
        while j < len(sentences) and (word_count < target_words or not window_sentences):
            window_sentences.append(sentences[j])
            word_count += len(sentences[j].split())
            j += 1
        chunks.append(Chunk(
            chunk_id=f"{article['id']}_sa{idx:03d}",
            doc_id=article["id"],
            doc_title=article["title"],
            cluster=article["cluster"],
            url=article["url"],
            text=" ".join(window_sentences),
        ))
        idx += 1
        if j >= len(sentences):
            break
        i = max(j - overlap_sentences, i + 1)
    return chunks


def chunk_corpus(articles: list[dict], strategy: str = "sentence_aware", **kwargs) -> list[Chunk]:
    fn = {"fixed_size": fixed_size_chunks, "sentence_aware": sentence_aware_chunks}[strategy]
    chunks = []
    for article in articles:
        chunks.extend(fn(article, **kwargs))
    return chunks
