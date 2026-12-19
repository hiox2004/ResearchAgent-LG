"""Lexical retrieval with BM25: rank chunks by how well their words match the query.

What: `Bm25Retriever` builds an in-memory BM25 index over chunk texts and satisfies the
`Retriever` protocol; `load_corpus_chunks` reads every chunk file named by a corpus
manifest. Why: BM25 is the classic keyword baseline. It matches exact words, so it is
strong on names, version numbers, acronyms and rare technical terms, which dense
embeddings often blur. Comparing it with the vector retriever shows where each one wins.
How it fits: the eval runner calls `Bm25Retriever.retrieve` through the same contract as
every other retriever, and Phase 5 fuses its ranked list with the vector list.
"""

from pathlib import Path

import bm25s

from research_agent.evals.retriever import RetrievedItem
from research_agent.ingestion.build_chunks import load_chunks
from research_agent.provenance.corpus_manifest import CorpusManifest
from research_agent.schemas import Chunk

# Concept: lexical vs semantic retrieval. Lexical retrieval scores a passage by the words
# it shares with the query. It is exact and cheap, and it needs no model, but it is blind
# to synonyms: "car" does not match "automobile". Semantic (vector) retrieval compares
# meanings through embeddings, so it handles synonyms but can miss an exact rare token
# such as a model name. The two fail in different places, which is why we keep both.
#
# Concept: BM25 in two sentences. Term frequency (TF) rewards a word that appears often in
# a chunk, with diminishing returns, so the tenth mention adds less than the first.
# Inverse document frequency (IDF) rewards words that are rare across the corpus, so
# "the" counts for almost nothing while "quantization" counts a lot.
#
# Concept: stopwords. Words such as "the", "of" and "and" carry no topic and would match
# almost every chunk. Passing stopwords="en" to the tokenizer drops them before indexing
# and before querying. A query made only of stopwords therefore has no usable terms.


# Concept: no persistence. BM25 is cheap to build: a few thousand short texts index in
# well under a second. Rebuilding on every run avoids a stale index file that could drift
# from the chunk files it was built from, so the index lives only in memory.
class Bm25Retriever:
    """Adapts a BM25 index over chunk texts to the `Retriever` protocol."""

    def __init__(self, chunks: list[Chunk], name: str = "bm25") -> None:
        # Keep the chunks in the same order as the index. bm25s returns integer positions
        # into the indexed list, and this list is how a position becomes a chunk again.
        self._chunks = list(chunks)
        # Concept: the name labels this retriever in eval reports, as in VectorRetriever.
        self.name = name

        # Concept: an empty corpus has nothing to index. bm25s would fail on zero documents,
        # so we leave the index as None and let retrieve() answer [] instead.
        self._index: bm25s.BM25 | None = None
        if self._chunks:
            tokens = bm25s.tokenize(
                [chunk.text for chunk in self._chunks],
                stopwords="en",
                show_progress=False,
            )
            self._index = bm25s.BM25()
            self._index.index(tokens, show_progress=False)

    def retrieve(self, query: str, k: int) -> list[RetrievedItem]:
        """Return up to k chunks, best first. Chunks with no lexical match are dropped."""
        if self._index is None or k <= 0:
            return []

        # Concept: clamping k. Asking an index for more results than it holds is an error,
        # and the eval asks for a fixed k regardless of corpus size. Clamping returns every
        # chunk when the corpus is small, and the same top k otherwise.
        k = min(k, len(self._chunks))

        # Concept: return_ids. bm25s.tokenize returns a Tokenized object (ids plus a vocab)
        # for a list of strings. Its ids are numbers local to the query's own vocab, and
        # retrieve() maps them onto the index's vocab, so the query never needs the index.
        query_tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        # Concept: a query whose words are all stopwords or unknown leaves no tokens to
        # score. Returning [] early says so plainly instead of relying on bm25s' behaviour
        # for an empty query. The isinstance check also narrows bm25s' union return type.
        if not isinstance(query_tokens, bm25s.tokenization.Tokenized):
            return []
        if not query_tokens.ids or not query_tokens.ids[0]:
            return []

        # docs[0] and scores[0] are the best k positions and their BM25 scores, best first.
        docs, scores = self._index.retrieve(query_tokens, k=k, show_progress=False)

        items: list[RetrievedItem] = []
        for position, score in zip(docs[0], scores[0], strict=True):
            # Concept: score 0 means no query word appears in this chunk. Such a chunk is
            # not a match, so it is dropped rather than returned as a weak "result".
            if float(score) <= 0.0:
                continue
            chunk = self._chunks[int(position)]
            items.append(
                RetrievedItem(
                    arxiv_id=chunk.arxiv_id,
                    page=chunk.page,
                    text=chunk.text,
                    score=float(score),
                    chunk_id=chunk.chunk_id,
                )
            )
        return items


def load_corpus_chunks(data_dir: Path, manifest: CorpusManifest) -> list[Chunk]:
    """Read the chunk file of every paper in the manifest, in sorted key order."""
    # Concept: sorted keys. The same manifest always yields the same chunk order, so BM25
    # positions and ties between equal scores come out the same on every run.
    chunks: list[Chunk] = []
    for key in sorted(manifest.entries):
        chunks.extend(load_chunks(data_dir, key))
    return chunks
