"""
FOL-based Premise Selection:
  1. `select_fol_unsat_core`: Baseline raw Z3 unsat_core.
  2. `select_fol_mus`: Deletion-based Minimal Unsatisfiable Subset (MUS) over Z3
     to eliminate redundant premises from raw unsat_core.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple
from logic.z3_solver import Z3KBVerifier


def minimize_unsat_subset(
    kb_fols: Sequence[str],
    target_fol: str,
    negate_target: bool = True,
    candidate_indices: Optional[Sequence[int]] = None,
    deletion_order: Optional[Sequence[int]] = None,
    timeout_ms: int = 1500,
) -> List[int]:
    """
    Deletion-based MUS: starting from `candidate_indices` (or all KB indices),
    try removing each premise in `deletion_order`. Keep only premises whose removal
    breaks UNSAT entailment.
    """
    active = list(candidate_indices) if candidate_indices is not None else list(range(len(kb_fols)))
    if not active:
        return []

    def still_entails(indices: List[int]) -> bool:
        if not indices:
            return False
        sub_fols = [kb_fols[i] for i in indices]
        verifier = Z3KBVerifier(sub_fols, timeout_ms=timeout_ms)
        if not verifier.kb_nodes:
            return False
        status, _ = verifier.eval_target(target_fol)
        return status == ("ENTAILED" if negate_target else "CONTRADICTED")

    if not still_entails(active):
        return sorted(active)

    order = list(deletion_order) if deletion_order is not None else list(active)
    current = set(active)
    for idx in order:
        if idx not in current or len(current) <= 1:
            continue
        trial = sorted(current - {idx})
        if still_entails(trial):
            current.remove(idx)

    return sorted(current)


def select_fol_unsat_core(
    kb_fols: Sequence[str],
    query_type: str,
    target_fol: Optional[str] = None,
    opt_fols: Optional[dict[str, str]] = None,
    timeout_ms: int = 2000,
) -> Tuple[str, List[int]]:
    """Baseline: raw Z3KBVerifier answer + raw unsat_core premises_used."""
    verifier = Z3KBVerifier(list(kb_fols), timeout_ms=timeout_ms)
    if query_type == "YNU" and target_fol:
        return verifier.verify_ynu(target_fol)
    if query_type == "MCQ" and opt_fols:
        chosen, details = verifier.verify_mcq(opt_fols)
        if chosen and chosen in details:
            return chosen, details[chosen][1]
        return "fallback_needed", []
    if query_type == "OPEN" and target_fol:
        answers, used = verifier.verify_open(target_fol)
        return (answers[0] if answers else "fallback_needed"), used
    return "fallback_needed", []


def select_fol_mus(
    kb_fols: Sequence[str],
    query_type: str,
    target_fol: Optional[str] = None,
    opt_fols: Optional[dict[str, str]] = None,
    deletion_order: Optional[Sequence[int]] = None,
    timeout_ms: int = 1500,
) -> Tuple[str, List[int]]:
    """FOL-based Minimal Unsatisfiable Subset (MUS) selection."""
    ans, raw_used = select_fol_unsat_core(
        kb_fols, query_type, target_fol=target_fol, opt_fols=opt_fols, timeout_ms=timeout_ms
    )
    if ans in ("Uncertain", "fallback_needed") or not raw_used:
        return ans, raw_used

    if query_type == "YNU" and target_fol:
        if ans == "Yes":
            mus = minimize_unsat_subset(
                kb_fols, target_fol, negate_target=True, candidate_indices=raw_used,
                deletion_order=deletion_order, timeout_ms=timeout_ms
            )
            return ans, mus
        if ans == "No":
            mus = minimize_unsat_subset(
                kb_fols, target_fol, negate_target=False, candidate_indices=raw_used,
                deletion_order=deletion_order, timeout_ms=timeout_ms
            )
            return ans, mus

    if query_type == "MCQ" and opt_fols and ans in opt_fols:
        mus = minimize_unsat_subset(
            kb_fols, opt_fols[ans], negate_target=True, candidate_indices=raw_used,
            deletion_order=deletion_order, timeout_ms=timeout_ms
        )
        return ans, mus

    return ans, raw_used
