"""Candidate-local BM25 reranking for semantic retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Sequence


_TOKEN = re.compile(r"[\w]+", re.UNICODE)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did",
    "do", "does", "for", "from", "how", "in", "into", "is", "it", "of", "on",
    "or", "that", "the", "their", "these", "this", "those", "to", "was", "were",
    "what", "which", "with",
}
_BM25_K1 = 1.5
_BM25_B = 0.75


@dataclass(frozen=True)
class CandidateRank:
    """One candidate's position and lexical relevance score."""

    candidate_index: int
    score: float


def rerank_candidates(query: str, candidates: Sequence[object]) -> list[CandidateRank]:
    """Fuse dense, text BM25, and matching section ranks over candidates.

    Reciprocal-rank fusion combines dense order, text BM25, and a section
    BM25 signal when the section matches query vocabulary. Term proximity
    breaks ties in text BM25 order. Cosine distances are never rescaled or
    combined with lexical scores.
    """
    query_terms = _tokens(query)
    if not query_terms:
        return [CandidateRank(index, 0.0) for index in range(len(candidates))]
    tokenized_documents = [_tokens(getattr(candidate, "text", "")) for candidate in candidates]
    tokenized_sections = [
        _tokens(getattr(candidate, "section_name", "") or "")
        for candidate in candidates
    ]
    bm25_scores = _bm25_scores(query_terms, tokenized_documents)
    proximity_scores = [_term_proximity(query_terms, doc) for doc in tokenized_documents]
    section_scores = _bm25_scores(query_terms, tokenized_sections)
    section_ranks = _rank_indices(section_scores)
    # Keep nearby query terms as a tie-break within text relevance. This avoids
    # counting lexical proximity as a second full-strength ranking channel.
    bm25_ranks = sorted(
        range(len(candidates)),
        key=lambda index: (-bm25_scores[index], -proximity_scores[index], index),
    )
    bm25_position = _positive_rank_positions(bm25_scores, bm25_ranks)
    section_position = _positive_rank_positions(section_scores, section_ranks)

    fused_scores = {
        index: (1.0 / (index + 1))
        + (1.0 / bm25_position[index] if index in bm25_position else 0.0)
        # Section is a supporting signal only when it shares query vocabulary.
        + (1.0 / section_position[index] if section_scores[index] > 0 else 0.0)
        for index in range(len(candidates))
    }
    ordering = sorted(range(len(candidates)), key=lambda index: (-fused_scores[index], index))
    return [CandidateRank(index, fused_scores[index]) for index in ordering]


def _rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def _positive_rank_positions(scores: list[float], ranked: list[int]) -> dict[int, int]:
    """Rank candidates only where a channel has evidence; ignore zero-score ties."""
    return {
        candidate: rank
        for rank, candidate in enumerate(
            (index for index in ranked if scores[index] > 0),
            start=1,
        )
    }


def _term_proximity(query_terms: list[str], document: list[str]) -> float:
    terms = set(query_terms)
    positions: list[tuple[int, str]] = [
        (position, token)
        for position, token in enumerate(document)
        if token in terms
    ]
    covered = {token for _, token in positions}
    if not covered:
        return 0.0
    required = covered
    counts: Counter[str] = Counter()
    left = 0
    best_span = len(document) + 1
    for right, (position, token) in enumerate(positions):
        counts[token] += 1
        while required.issubset(counts.keys()):
            best_span = min(best_span, position - positions[left][0] + 1)
            counts[positions[left][1]] -= 1
            if counts[positions[left][1]] == 0:
                del counts[positions[left][1]]
            left += 1
    # Coverage is the primary signal; proximity only refines candidates with
    # similar coverage. A short match to one query term must not beat a text
    # passage that contains all of the query's meaningful terms.
    coverage = len(covered) / max(1, len(terms))
    return coverage * (1.0 + 1.0 / best_span)


def _bm25_scores(query_terms: list[str], documents: list[list[str]]) -> list[float]:
    if not documents:
        return []
    if not query_terms:
        return [0.0] * len(documents)

    document_frequencies: Counter[str] = Counter()
    frequencies = [Counter(document) for document in documents]
    for frequency in frequencies:
        document_frequencies.update(frequency.keys())
    average_length = sum(map(len, documents)) / len(documents) or 1.0

    scores: list[float] = []
    for document, term_frequencies in zip(documents, frequencies):
        length = len(document)
        score = 0.0
        for term in query_terms:
            frequency = term_frequencies.get(term, 0)
            if frequency == 0:
                continue
            document_frequency = document_frequencies[term]
            inverse_document_frequency = math.log(
                1.0
                + (len(documents) - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            denominator = frequency + _BM25_K1 * (
                1.0 - _BM25_B + _BM25_B * length / average_length
            )
            score += inverse_document_frequency * (
                frequency * (_BM25_K1 + 1.0) / denominator
            )
        scores.append(score)
    return scores


def _tokens(text: str) -> list[str]:
    tokens = []
    for item in _TOKEN.findall(text):
        token = item.casefold()
        if token in _STOPWORDS or len(token) < 2:
            continue
        tokens.append(_normalize_token(token))
    return tokens


def _normalize_token(token: str) -> str:
    irregular_forms = {"used": "use", "uses": "use", "using": "use"}
    if token in irregular_forms:
        return irregular_forms[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        stem = token[:-2]
        return stem[:-1] + "y" if stem.endswith("i") else stem
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token
