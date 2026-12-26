"""
FoVer-style Formal Step & Trace Verifier (Pei et al., TACL 2025).
Provides a unified Z3 verifier for all Phase 2 reasoning configurations:
  - Checks that all referenced sources are valid & previously accepted
  - Checks consistency of sources (rejects contradictory source sets)
  - Checks entailment: sources + [Not(conclusion)] == UNSAT
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
from logic.fol_parser import parse_and_canonicalize
from logic.z3_solver import Z3KBVerifier


def verify_step(
    sources_fol: Sequence[str],
    conclusion_fol: str,
    timeout_ms: int = 2000,
) -> Dict[str, Any]:
    if not sources_fol:
        return {"status": "INVALID", "reason": "Empty source list."}

    c_ast = parse_and_canonicalize(conclusion_fol)
    if not c_ast.valid:
        return {"status": "UNVERIFIED", "reason": f"Conclusion FOL syntax error: {conclusion_fol}"}

    for idx, sf in enumerate(sources_fol):
        if not parse_and_canonicalize(sf).valid:
            return {"status": "UNVERIFIED", "reason": f"Source[{idx}] FOL syntax error: {sf}"}

    verifier = Z3KBVerifier(list(sources_fol), timeout_ms=timeout_ms)
    if len(verifier.kb_nodes) != len(sources_fol):
        return {"status": "UNVERIFIED", "reason": "One or more source formulas failed Z3 build."}

    dummy_st, _ = verifier.eval_target("__VerifyDummyAtom__(__verify_const__)")
    if dummy_st == "ENTAILED":
        return {"status": "INVALID", "reason": "Contradictory sources (KB is already UNSAT)."}

    status, _ = verifier.eval_target(conclusion_fol)
    if status == "ENTAILED":
        return {"status": "VALID", "reason": "Entailed by sources (UNSAT under negation)."}
    if status == "CONTRADICTED":
        return {"status": "INVALID", "reason": "Sources entail the negation of conclusion."}
    if status == "ERROR":
        return {"status": "UNVERIFIED", "reason": "Z3 evaluation error."}
    return {"status": "INVALID", "reason": "Conclusion is not entailed by the cited sources."}


def verify_trace(
    steps: Sequence[Dict[str, Any]],
    kb_fols: Sequence[str],
    gold_premises_used: Optional[Sequence[int]] = None,
    timeout_ms: int = 2000,
) -> Dict[str, Any]:
    accepted: Dict[str, str] = {f"P{i}": f for i, f in enumerate(kb_fols)}
    used_base_indices: set[int] = set()
    step_results: List[Dict[str, Any]] = []
    errors: List[str] = []
    valid_count = 0

    for idx, st in enumerate(steps):
        if not isinstance(st, dict):
            sid = f"D{idx + 1}"
            errors.append(f"Step {sid}: expected dict step object, got {type(st).__name__}.")
            step_results.append({
                "step_id": sid,
                "sources": [],
                "conclusion_fol": "",
                "status": "INVALID",
                "reason": "Malformed step entry (not a JSON object).",
            })
            continue
        sid = str(st.get("step_id") or f"D{idx + 1}")
        srcs = [str(s).strip() for s in st.get("sources", [])]
        conc_fol = str(st.get("conclusion_fol", "")).strip()

        missing = [s for s in srcs if s not in accepted]
        if missing:
            res = {"status": "INVALID", "reason": f"Unaccepted or unknown sources: {missing}"}
        else:
            for s in srcs:
                if s.startswith("P") and s[1:].isdigit():
                    used_base_indices.add(int(s[1:]))
            src_fols = [accepted[s] for s in srcs]
            res = verify_step(src_fols, conc_fol, timeout_ms=timeout_ms)

        if res["status"] == "VALID":
            valid_count += 1
            accepted[sid] = conc_fol
        else:
            errors.append(f"Step {sid} ({srcs} -> {conc_fol}): {res['status']} - {res['reason']}")

        step_results.append({
            "step_id": sid,
            "sources": srcs,
            "conclusion_fol": conc_fol,
            **res,
        })

    total = len(steps)
    step_validity = (valid_count / total) if total > 0 else 0.0
    proof_validity = 1.0 if (total > 0 and valid_count == total) else 0.0

    cov = 0.0
    if gold_premises_used:
        gs = set(gold_premises_used)
        cov = len(used_base_indices & gs) / len(gs)

    return {
        "step_validity_rate": round(step_validity, 4),
        "proof_validity": proof_validity,
        "premise_coverage": round(cov, 4),
        "used_premises": sorted(used_base_indices),
        "step_results": step_results,
        "errors": errors,
    }
