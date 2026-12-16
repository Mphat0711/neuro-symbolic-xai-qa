"""
Neuro-Symbolic Premise Selection:
Combines NL semantic relevance ranking (`nl_guided`) with Z3 MUS verification (`fol_mus`):
  1. Uses NL scores to order deletion from lowest-relevance to highest-relevance,
     so Z3 MUS preserves semantically aligned premises over arbitrary shortcuts.
  2. Handles `Uncertain` (where Z3 UNSAT core is empty) using UNSTATED guards + top NL premises.
  3. Falls back to LLM (if provided) or NL-guided selection when Z3 cannot solve.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .fol_mus import select_fol_mus
from .native_llm import select_native_llm
from .nl_guided import UNSTATED_RE, score_premises_nl, select_nl_guided


def select_neuro_symbolic(
    premises_nl: Sequence[str],
    kb_fols: Sequence[str],
    query: str,
    query_type: str,
    options: Optional[Sequence[str] | Dict[str, str]] = None,
    target_fol: Optional[str] = None,
    opt_fols: Optional[Dict[str, str]] = None,
    llm_backend: Any = None,
    timeout_ms: int = 1500,
) -> Tuple[str, List[int], str]:
    """Returns (answer, premises_used, method_used)."""
    nl_scores = score_premises_nl(premises_nl, query, options)
    # Delete lowest NL-score premises first during MUS so relevant premises are preserved
    deletion_order = [idx for idx, _ in sorted(enumerate(nl_scores), key=lambda x: x[1])]

    ans, mus_used = select_fol_mus(
        kb_fols=kb_fols,
        query_type=query_type,
        target_fol=target_fol,
        opt_fols=opt_fols,
        deletion_order=deletion_order,
        timeout_ms=timeout_ms,
    )

    if ans not in ("Uncertain", "fallback_needed") and mus_used:
        return ans, mus_used, "z3_nl_guided_mus"

    if ans == "Uncertain":
        unstated = [i for i, p in enumerate(premises_nl) if UNSTATED_RE.search(p)]
        top_nl = select_nl_guided(premises_nl, query, options, top_k=min(2, len(premises_nl)))
        merged = sorted(set(unstated) | set(top_nl))
        return ans, merged, "z3_uncertain_nl_guided"

    if llm_backend is not None:
        llm_res = select_native_llm(llm_backend, premises_nl, query, query_type)
        if llm_res["answer"]:
            used = llm_res["premises_used"] or select_nl_guided(premises_nl, query, options, top_k=min(3, len(premises_nl)))
            return llm_res["answer"], used, "llm_fallback"

    return ans, select_nl_guided(premises_nl, query, options, top_k=min(3, len(premises_nl))), "nl_fallback"
