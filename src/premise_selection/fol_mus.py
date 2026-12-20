"""
FOL-based Premise Selection:
  1. `select_fol_unsat_core`: Baseline raw Z3 unsat_core.
  2. `select_fol_mus`: Deletion-based Minimal Unsatisfiable Subset (MUS) over Z3
     to eliminate redundant premises from raw unsat_core.

Shares the exact same Z3 KB preparation (`UNSTATED` guard, 0-ary normalization,
`Provable` epistemic wrapper, `criterion`/`assume_fol`, and `HOW_MANY` guard)
as `NL2FOLZ3Pipeline` so comparisons across methods are technically fair.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from logic.fol_parser import parse_and_canonicalize
from logic.z3_solver import Z3KBVerifier, validate_question_target

UNSTATED_PREMISE_RE = re.compile(
    r"\b(?:no premise states|not stated whether|not stated that|neither stated nor|unknown whether|no information (?:is )?given (?:on|about|whether))\b",
    re.I,
)
EPISTEMIC_YNU_RE = re.compile(
    r"\b(?:guarantee|guarantees|establish|establishes|established|provable|does it follow|can we conclude|meet all requirements|satisfy (?:every|all) requirement)\b",
    re.I,
)
HOW_MANY_RE = re.compile(r"^\s*how\s+(?:many|much)\b", re.I)
ZERO_ARY_PROP_RE = re.compile(r"^(¬?\s*)([A-Za-z][A-Za-z0-9_]*)$")


def _normalize_zero_ary(fol: str) -> str:
    s = fol.strip()
    m = ZERO_ARY_PROP_RE.match(s)
    if m and s != "UNFORMALIZABLE":
        return f"{m.group(1).strip()}{m.group(2)}(__prop__)"
    return s


def prepare_clean_kb(
    kb_fols: Sequence[str],
    premises_nl: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[int], List[int]]:
    """Filter UNSTATED and syntactically invalid FOLs; return (kb_clean, valid_map, unstated_indices)."""
    kb_clean: List[str] = []
    valid_map: List[int] = []
    unstated_indices: List[int] = []
    for idx, raw in enumerate(kb_fols):
        if premises_nl and idx < len(premises_nl) and UNSTATED_PREMISE_RE.search(premises_nl[idx]):
            unstated_indices.append(idx)
            continue
        f_norm = _normalize_zero_ary(str(raw).strip())
        a = parse_and_canonicalize(f_norm)
        if a.valid and not a.unbound_vars and a.predicates:
            kb_clean.append(a.canonical or f_norm)
            valid_map.append(idx)
    return kb_clean, valid_map, unstated_indices


def minimize_unsat_subset(
    kb_fols: Sequence[str],
    target_fol: str,
    negate_target: bool = True,
    candidate_indices: Optional[Sequence[int]] = None,
    deletion_order: Optional[Sequence[int]] = None,
    assume_fol: Optional[str] = None,
    premises_nl: Optional[Sequence[str]] = None,
    timeout_ms: int = 1500,
) -> List[int]:
    """
    Deletion-based MUS over valid original premise indices:
    try removing each premise in `deletion_order` while preserving Z3 entailment.
    """
    active = list(candidate_indices) if candidate_indices is not None else list(range(len(kb_fols)))
    if not active:
        return []

    def still_entails(orig_indices: List[int]) -> bool:
        if not orig_indices:
            return False
        sub_fols: List[str] = []
        for i in orig_indices:
            if premises_nl and i < len(premises_nl) and UNSTATED_PREMISE_RE.search(premises_nl[i]):
                continue
            sub_fols.append(_normalize_zero_ary(str(kb_fols[i]).strip()))
        if not sub_fols:
            return False
        verifier = Z3KBVerifier(sub_fols, timeout_ms=timeout_ms)
        if not verifier.kb_nodes:
            return False
        status, _ = verifier.eval_target(target_fol, assume_fol=assume_fol)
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
    opt_fols: Optional[Dict[str, str]] = None,
    premises_nl: Optional[Sequence[str]] = None,
    query_nl: str = "",
    criterion: str = "ENTAILED",
    assume_fol: Optional[str] = None,
    timeout_ms: int = 2000,
) -> Tuple[str, List[int]]:
    """Baseline: Z3KBVerifier answer + raw unsat_core mapped back to original premise indices."""
    kb_clean, valid_map, unstated_indices = prepare_clean_kb(kb_fols, premises_nl=premises_nl)
    verifier = Z3KBVerifier(kb_clean, timeout_ms=timeout_ms)

    def remap(core: Sequence[int]) -> List[int]:
        return sorted({valid_map[i] for i in core if 0 <= i < len(valid_map)})

    if query_type == "YNU" and target_fol:
        qf = _normalize_zero_ary(target_fol)
        ok_q, can_q, _ = validate_question_target(qf, kind="ynu")
        if not (ok_q and can_q):
            return "fallback_needed", []
        is_epistemic = bool(query_nl and EPISTEMIC_YNU_RE.search(query_nl))
        eval_q = f"Provable({can_q})" if (is_epistemic and "Provable(" not in can_q) else can_q
        verdict, core = verifier.verify_ynu(eval_q)
        if verdict not in ("Yes", "No", "Uncertain"):
            return "fallback_needed", []
        return verdict, remap(core)

    if query_type == "MCQ" and opt_fols:
        chosen, details = verifier.verify_mcq(opt_fols, criterion=criterion, assume_fol=assume_fol)
        if chosen and chosen in details:
            used = remap(details[chosen][1])
            if unstated_indices and "Provable(" in opt_fols.get(chosen, ""):
                used = sorted(set(used) | set(unstated_indices))
            return chosen, used
        return "fallback_needed", []

    if query_type == "OPEN" and target_fol and target_fol.startswith("?"):
        answers, core = verifier.verify_open(target_fol)
        if answers:
            ans_str = ", ".join(answers)
            if query_nl and HOW_MANY_RE.search(query_nl) and not re.fullmatch(r"\d+(?:\.\d+)?", ans_str.strip()):
                return "fallback_needed", []
            return answers[0], remap(core)
        return "fallback_needed", []

    return "fallback_needed", []


def select_fol_mus(
    kb_fols: Sequence[str],
    query_type: str,
    target_fol: Optional[str] = None,
    opt_fols: Optional[Dict[str, str]] = None,
    deletion_order: Optional[Sequence[int]] = None,
    premises_nl: Optional[Sequence[str]] = None,
    query_nl: str = "",
    criterion: str = "ENTAILED",
    assume_fol: Optional[str] = None,
    timeout_ms: int = 1500,
) -> Tuple[str, List[int]]:
    """FOL-based Minimal Unsatisfiable Subset (MUS) selection."""
    ans, raw_used = select_fol_unsat_core(
        kb_fols,
        query_type,
        target_fol=target_fol,
        opt_fols=opt_fols,
        premises_nl=premises_nl,
        query_nl=query_nl,
        criterion=criterion,
        assume_fol=assume_fol,
        timeout_ms=timeout_ms,
    )
    if ans in ("Uncertain", "fallback_needed") or not raw_used:
        return ans, raw_used

    if query_type == "YNU" and target_fol:
        qf = _normalize_zero_ary(target_fol)
        ok_q, can_q, _ = validate_question_target(qf, kind="ynu")
        if ok_q and can_q:
            is_epistemic = bool(query_nl and EPISTEMIC_YNU_RE.search(query_nl))
            eval_q = f"Provable({can_q})" if (is_epistemic and "Provable(" not in can_q) else can_q
            if ans == "Yes":
                mus = minimize_unsat_subset(
                    kb_fols, eval_q, negate_target=True, candidate_indices=raw_used,
                    deletion_order=deletion_order, premises_nl=premises_nl, timeout_ms=timeout_ms
                )
                return ans, mus
            if ans == "No":
                mus = minimize_unsat_subset(
                    kb_fols, eval_q, negate_target=False, candidate_indices=raw_used,
                    deletion_order=deletion_order, premises_nl=premises_nl, timeout_ms=timeout_ms
                )
                return ans, mus

    if query_type == "MCQ" and opt_fols and ans in opt_fols:
        neg = criterion.upper() != "CONTRADICTED"
        mus = minimize_unsat_subset(
            kb_fols, opt_fols[ans], negate_target=neg, candidate_indices=raw_used,
            deletion_order=deletion_order, assume_fol=assume_fol, premises_nl=premises_nl, timeout_ms=timeout_ms
        )
        return ans, mus

    return ans, raw_used
