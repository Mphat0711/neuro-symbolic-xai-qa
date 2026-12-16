"""
NL-guided Premise Selection (LogicTree-inspired lexical/entity/TF-IDF ranking).
Works on pure Natural Language without requiring FOL, and handles `Uncertain` cases.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "and", "or", "in", "on", "at", "for", "with", "by", "from",
    "that", "this", "these", "those", "it", "its", "as", "if", "then", "not",
    "no", "yes", "do", "does", "did", "can", "could", "will", "would", "should",
    "may", "might", "must", "have", "has", "had", "which", "who", "whom",
    "what", "when", "where", "why", "how", "based", "above", "premises",
    "statement", "conclusion", "following", "correct", "true", "false",
    "according", "option", "cannot",
}

UNSTATED_RE = re.compile(
    r"\b(?:no premise states|not stated whether|not stated that|neither stated nor|unknown whether|no information (?:is )?given)\b",
    re.I,
)


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def _extract_entities(text: str) -> set[str]:
    # Capitalized words / alphanumeric IDs (e.g., Sophia, Orion, MedKit-7)
    ents = set(re.findall(r"\b[A-Z][A-Za-z0-9_-]*\b", text))
    return {e.lower() for e in ents if e.lower() not in STOPWORDS}


def score_premises_nl(
    premises_nl: Sequence[str],
    query: str,
    options: Optional[Sequence[str] | Dict[str, str]] = None,
) -> List[float]:
    """Compute TF-IDF cosine + entity overlap relevance score for each premise."""
    n = len(premises_nl)
    if n == 0:
        return []

    query_parts = [query]
    if isinstance(options, dict):
        query_parts.extend(options.values())
    elif isinstance(options, (list, tuple)):
        query_parts.extend(str(o) for o in options if o not in ("A", "B", "C", "D", "Yes", "No", "Uncertain"))
    full_query = " ".join(query_parts)

    q_toks = _tokenize(full_query)
    q_ents = _extract_entities(full_query)
    p_toks_list = [_tokenize(p) for p in premises_nl]

    df: Counter[str] = Counter()
    for toks in p_toks_list:
        df.update(set(toks))

    def tfidf_vec(toks: List[str]) -> Dict[str, float]:
        tf = Counter(toks)
        total = max(1, len(toks))
        return {
            w: (c / total) * (math.log((n + 1) / (df[w] + 1)) + 1.0)
            for w, c in tf.items()
        }

    q_vec = tfidf_vec(q_toks)
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scores: List[float] = []
    for idx, p_toks in enumerate(p_toks_list):
        p_vec = tfidf_vec(p_toks)
        p_norm = math.sqrt(sum(v * v for v in p_vec.values())) or 1.0
        dot = sum(q_vec[w] * p_vec.get(w, 0.0) for w in q_vec)
        cos_sim = dot / (q_norm * p_norm)

        p_ents = _extract_entities(premises_nl[idx])
        ent_bonus = 0.25 * (len(q_ents & p_ents) / max(1, len(q_ents))) if q_ents else 0.0
        unstated_bonus = 0.35 if UNSTATED_RE.search(premises_nl[idx]) else 0.0
        scores.append(cos_sim + ent_bonus + unstated_bonus)

    return scores


def select_nl_guided(
    premises_nl: Sequence[str],
    query: str,
    options: Optional[Sequence[str] | Dict[str, str]] = None,
    top_k: Optional[int] = None,
    threshold: float = 0.10,
) -> List[int]:
    """Select relevant premise indices using NL relevance ranking + 1-hop entity/keyword expansion."""
    if not premises_nl:
        return []

    scores = score_premises_nl(premises_nl, query, options)
    ranked: List[Tuple[int, float]] = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    if top_k is not None:
        return sorted(idx for idx, _ in ranked[:top_k])

    selected = [idx for idx, sc in ranked if sc >= threshold]
    if not selected and ranked:
        selected = [ranked[0][0]]
    return sorted(selected)
