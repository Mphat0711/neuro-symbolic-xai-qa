"""
Neuro-Symbolic Premise Selection:
Combines NL semantic relevance ranking (`nl_guided`) with Z3 MUS verification (`fol_mus`):
  1. Uses NL scores to order deletion from lowest-relevance to highest-relevance,
     so Z3 MUS preserves semantically aligned premises over arbitrary shortcuts.
  2. Handles `Uncertain` (where Z3 UNSAT core is empty) using UNSTATED guards +
     FOL symbol overlap + relative NL relevance (without arbitrary hard `top_k=2`).
  3. On `fallback_needed`, preserves pipeline fallback or invokes LLM/NL fallback cleanly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from logic.fol_parser import parse_and_canonicalize

from .fol_mus import UNSTATED_PREMISE_RE, prepare_clean_kb, select_fol_mus
from .native_llm import select_native_llm
from .nl_guided import score_premises_nl, select_nl_guided


def _symbol_relevant_premises(
    kb_fols: Sequence[str],
    premises_nl: Sequence[str],
    target_fol: Optional[str],
    unstated_indices: Sequence[int],
) -> List[int]:
    cited = set(unstated_indices)
    if not target_fol:
        return sorted(cited)
    q_a = parse_and_canonicalize(target_fol)
    if not q_a.valid:
        return sorted(cited)
    q_preds = {p for p, _ in q_a.predicates}
    q_consts = set(q_a.constants)
    kb_clean, valid_map, _ = prepare_clean_kb(kb_fols, premises_nl=premises_nl)
    for kb_i, f in enumerate(kb_clean):
        a = parse_and_canonicalize(f)
        if not a.valid:
            continue
        if ({p for p, _ in a.predicates} & q_preds) or (set(a.constants) & q_consts):
            cited.add(valid_map[kb_i])
    return sorted(cited)


def select_neuro_symbolic(
    premises_nl: Sequence[str],
    kb_fols: Sequence[str],
    query: str,
    query_type: str,
    options: Optional[Sequence[str] | Dict[str, str]] = None,
    target_fol: Optional[str] = None,
    opt_fols: Optional[Dict[str, str]] = None,
    criterion: str = "ENTAILED",
    assume_fol: Optional[str] = None,
    fallback_answer: Optional[str] = None,
    fallback_premises: Optional[Sequence[int]] = None,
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
        premises_nl=premises_nl,
        query_nl=query,
        criterion=criterion,
        assume_fol=assume_fol,
        timeout_ms=timeout_ms,
    )

    if ans not in ("Uncertain", "fallback_needed") and mus_used:
        return ans, mus_used, "z3_nl_guided_mus"

    if ans == "Uncertain":
        unstated = [i for i, p in enumerate(premises_nl) if UNSTATED_PREMISE_RE.search(p)]
        sym_rel = _symbol_relevant_premises(kb_fols, premises_nl, target_fol, unstated)
        if sym_rel:
            return ans, sym_rel, "z3_uncertain_sym_nl"
        # General relative threshold fallback when no FOL symbols matched
        max_sc = max(nl_scores) if nl_scores else 0.0
        rel_idx = [i for i, s in enumerate(nl_scores) if max_sc > 0 and s >= 0.45 * max_sc]
        return ans, sorted(set(unstated) | set(rel_idx)), "z3_uncertain_nl_rel"

    if fallback_answer and fallback_premises:
        return str(fallback_answer), sorted(set(fallback_premises)), "pipeline_fallback"

    if llm_backend is not None:
        llm_res = select_native_llm(llm_backend, premises_nl, query, query_type)
        if llm_res["answer"]:
            used = llm_res["premises_used"] or select_nl_guided(premises_nl, query, options)
            return llm_res["answer"], used, "llm_fallback"

    return ans, select_nl_guided(premises_nl, query, options), "nl_fallback"
