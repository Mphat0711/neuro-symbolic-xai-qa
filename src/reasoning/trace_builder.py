"""
Phase 2B Reasoning Trace & Explanation Builders (Paper-Faithful Implementations):
  A. `run_pure_nl_cot`         : Pure NL CoT baseline (+ optional FoVer NL2FOL post-translation).
  B. `run_symbolic_trace`      : SymBa / LogicTree-style symbolic proof search
                                 (multi-var rules, conjunctive antecedents, Derivation HashMap,
                                  topological reconstruction) -> LLM verbalization.
  C. `run_joint_nl_fol_cot`    : SymbCoT (Xu et al., ACL 2024): Planner+Solver -> LLM Verifier.
  D. `run_verified_refinement` : FoVer (Pei et al., TACL 2025) + Explanation-Refiner (Quan et al., EMNLP 2024):
                                 Z3 step verification -> targeted repair loop (max_iters=2).
"""

from __future__ import annotations

import itertools
import json
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from verifier.fover_verifier import verify_step, verify_trace


def _extract_json(raw: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {"steps": [], "explanation": raw.strip()}


def run_pure_nl_cot(
    llm_backend: Any,
    premises_nl: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
    nl2fol_fn: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    prem_txt = "\n".join(f"P{i}: {premises_nl[i]}" for i in selected_indices)
    sys_p = (
        "You are an explainable logical reasoning assistant. Given numbered premises, a question, and the predicted answer, "
        "produce a step-by-step reasoning trace and a concise, faithful explanation.\n"
        "Return ONLY valid JSON:\n"
        "{\"steps\": [{\"step_id\": \"D1\", \"sources\": [\"P0\", \"P1\"], \"conclusion_nl\": \"...\"}], \"explanation\": \"...\"}"
    )
    usr_p = f"Selected Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}"
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=768,
        temperature=0.0,
    )
    obj = _extract_json(raw)
    steps = obj.get("steps", [])
    if nl2fol_fn is not None and isinstance(steps, list):
        for st in steps:
            if isinstance(st, dict) and not st.get("conclusion_fol") and st.get("conclusion_nl"):
                st["conclusion_fol"] = nl2fol_fn(str(st["conclusion_nl"]))
    return {
        "method": "A_pure_nl_cot",
        "steps": steps,
        "explanation": str(obj.get("explanation", "")).strip(),
        "num_llm_calls": 1,
        "latency_sec": round(time.perf_counter() - t0, 3),
    }


def _parse_universal_or_ground_implication(formula: str) -> Tuple[List[str], str, str] | None:
    """
    Parse `∀x ∀y (A ∧ B → C)`, `∀x, y (A -> C)`, or ground `A → C`.
    Returns `(bound_vars, antecedent, consequent)` or `None`.
    """
    f = formula.strip()
    q_match = re.match(r"^((?:∀\s*[A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*\s*)+)\((.+)\)$", f)
    bound_vars: List[str] = []
    body = f
    if q_match:
        q_prefix, body = q_match.group(1), q_match.group(2).strip()
        bound_vars = re.findall(r"[A-Za-z_]\w*", q_prefix.replace("∀", " "))

    # Split top-level implication `→` or `->`
    depth = 0
    for idx, ch in enumerate(body):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0:
            if body[idx : idx + 1] == "→":
                return bound_vars, body[:idx].strip(), body[idx + 1 :].strip()
            if body[idx : idx + 2] == "->":
                return bound_vars, body[:idx].strip(), body[idx + 2 :].strip()
    return None


def _split_conjunction(expr: str) -> List[str]:
    parts: List[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and ch in ("∧", "&"):
            parts.append(expr[start:idx].strip())
            start = idx + 1
    parts.append(expr[start:].strip())
    return [p for p in parts if p]


def _substitute_vars(expr: str, mapping: Dict[str, str]) -> str:
    out = expr
    for var, const in mapping.items():
        out = re.sub(rf"\b{re.escape(var)}\b", const, out)
    return out


def _topological_reconstruct(
    target_id: str,
    steps_by_id: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """LogicTree-style topological reconstruction from goal node back to base premises."""
    visited: set[str] = set()
    ordered: List[Dict[str, Any]] = []

    def dfs(node_id: str) -> None:
        if node_id in visited or node_id not in steps_by_id:
            return
        visited.add(node_id)
        for src in steps_by_id[node_id]["sources"]:
            if src in steps_by_id:
                dfs(src)
        ordered.append(steps_by_id[node_id])

    dfs(target_id)
    return ordered


def build_symbolic_derivation_trace(
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    max_steps: int = 10,
    target_fol: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    SymBa / LogicTree-style symbolic proof search with Derivation HashMap (`D_k <- [sources]`):
      - Supports multi-variable universal rules `∀x ∀y (...)`, ground implications, and conjunctive antecedents.
      - Caches derived formulas in a Derivation HashMap to avoid duplicate branches.
      - If `target_fol` is provided and reached, prunes irrelevant branches via topological reconstruction.
    """
    facts: Dict[str, str] = {}
    rules: List[Tuple[str, List[str], str, str]] = []  # (pid, vars, ant, cons)

    for i in selected_indices:
        pid = f"P{i}"
        f = premises_fol[i].strip()
        parsed = _parse_universal_or_ground_implication(f)
        if parsed is not None:
            bvars, ant, cons = parsed
            rules.append((pid, bvars, ant, cons))
        else:
            facts[pid] = f

    consts: set[str] = set()
    for f in facts.values():
        for args in re.findall(r"\(([A-Za-z0-9_,\s]+)\)", f):
            for tok in args.split(","):
                t = tok.strip()
                if t and not re.fullmatch(r"[x-z]", t):
                    consts.add(t)
    const_list = sorted(consts)[:5]  # cap combinatorial grounding

    derived_formulas = set(facts.values())
    steps_by_id: Dict[str, Dict[str, Any]] = {}
    all_steps: List[Dict[str, Any]] = []
    step_num = 0
    changed = True
    goal_step_id: Optional[str] = None

    while changed and step_num < max_steps and goal_step_id is None:
        changed = False
        for pid, bvars, ant, cons in rules:
            if len(bvars) > 2:
                continue
            bindings_iter = (
                [{}] if not bvars else (
                    dict(zip(bvars, prod)) for prod in itertools.product(const_list, repeat=len(bvars))
                )
            )
            for bmap in bindings_iter:
                ant_g = _substitute_vars(ant, bmap)
                cons_g = _substitute_vars(cons, bmap)
                if cons_g in derived_formulas:
                    continue

                ant_atoms = _split_conjunction(ant_g)
                cand_srcs: List[str] = []
                for atom in ant_atoms:
                    for fid, ff in facts.items():
                        if atom == ff or (bmap and any(c in ff for c in bmap.values())):
                            if fid not in cand_srcs:
                                cand_srcs.append(fid)
                if not cand_srcs:
                    continue

                rule_fol = premises_fol[int(pid[1:])]
                res = verify_step([facts[s] for s in cand_srcs] + [rule_fol], cons_g, timeout_ms=1000)
                if res["status"] == "VALID":
                    step_num += 1
                    sid = f"D{step_num}"
                    srcs = sorted(set(cand_srcs + [pid]))
                    st_obj = {
                        "step_id": sid,
                        "sources": srcs,
                        "conclusion_fol": cons_g,
                        "conclusion_nl": cons_g,
                    }
                    steps_by_id[sid] = st_obj
                    all_steps.append(st_obj)
                    facts[sid] = cons_g
                    derived_formulas.add(cons_g)
                    changed = True

                    if target_fol and verify_step([cons_g], target_fol, timeout_ms=800)["status"] == "VALID":
                        goal_step_id = sid
                    break
            if step_num >= max_steps or goal_step_id is not None:
                break

    if goal_step_id is not None:
        return _topological_reconstruct(goal_step_id, steps_by_id)
    return all_steps


def run_symbolic_trace(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
    target_fol: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    steps = build_symbolic_derivation_trace(premises_fol, selected_indices, target_fol=target_fol)
    if llm_backend is None or not steps:
        exp = (
            " ".join(f"{st['step_id']} ({', '.join(st['sources'])}) -> {st['conclusion_fol']}." for st in steps)
            if steps
            else "No symbolic derivation chain could be constructed from the selected premises."
        )
        return {
            "method": "B_symbolic_trace",
            "steps": steps,
            "explanation": exp,
            "num_llm_calls": 0,
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    prem_txt = "\n".join(f"P{i}: {premises_nl[i]}" for i in selected_indices)
    trace_txt = "\n".join(f"{st['step_id']}: from {st['sources']} deduce {st['conclusion_fol']}" for st in steps)
    sys_p = (
        "You are a faithful verbalizer. Convert the provided symbolic proof trace into a clear, "
        "natural-language explanation citing the exact premise IDs (e.g., P0, P1). "
        "Do NOT invent any facts outside the given premises and trace."
    )
    usr_p = (
        f"Premises:\n{prem_txt}\n\nSymbolic Trace:\n{trace_txt}\n\n"
        f"Question: {query}\nPredicted Answer: {predicted_answer}\nExplanation:"
    )
    exp = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=300,
        temperature=0.0,
    )
    return {
        "method": "B_symbolic_trace",
        "steps": steps,
        "explanation": exp.strip(),
        "num_llm_calls": 1,
        "latency_sec": round(time.perf_counter() - t0, 3),
    }


def _run_symbcot_planner_solver(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
) -> Dict[str, Any]:
    prem_txt = "\n".join(
        f"P{i}:\n  NL : {premises_nl[i]}\n  FOL: {premises_fol[i]}" for i in selected_indices
    )
    sys_p = (
        "You are a SymbCoT reasoning assistant (Planner + Solver). Given paired NL & FOL premises, a question, and the predicted answer:\n"
        "1. First create a concise reasoning `plan` breaking the goal into subgoals.\n"
        "2. Then solve step-by-step: each step cites source IDs (`P0`, `D1`, ...) and states both `conclusion_fol` and `conclusion_nl`.\n"
        "3. Finally write a concise, faithful NL `explanation`.\n"
        "Return ONLY valid JSON:\n"
        "{\"plan\": [\"...\"], \"steps\": [{\"step_id\": \"D1\", \"sources\": [\"P0\", \"P1\"], \"conclusion_fol\": \"...\", \"conclusion_nl\": \"...\"}], \"explanation\": \"...\"}"
    )
    usr_p = f"Paired Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}"
    raw = llm_backend.generate(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
        max_new_tokens=800,
        temperature=0.0,
    )
    obj = _extract_json(raw)
    return {
        "plan": obj.get("plan", []),
        "steps": [st for st in obj.get("steps", []) if isinstance(st, dict)],
        "explanation": str(obj.get("explanation", "")).strip(),
    }


def run_joint_nl_fol_cot(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
) -> Dict[str, Any]:
    """
    SymbCoT (Xu et al., ACL 2024):
      Planner + Solver -> LLM Self-Verifier (without external theorem prover).
    """
    t0 = time.perf_counter()
    draft = _run_symbcot_planner_solver(
        llm_backend, premises_nl, premises_fol, selected_indices, query, predicted_answer
    )
    prem_txt = "\n".join(
        f"P{i}:\n  NL : {premises_nl[i]}\n  FOL: {premises_fol[i]}" for i in selected_indices
    )
    ver_sys_p = (
        "You are the SymbCoT Verifier. Review the proposed reasoning plan, steps, and explanation against the paired NL & FOL premises.\n"
        "Fix any logical leap, unsupported source ID, or inconsistency between FOL and NL, WITHOUT adding outside knowledge.\n"
        "Return ONLY valid JSON with `plan`, `steps`, and `explanation`."
    )
    ver_usr_p = (
        f"Paired Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}\n\n"
        f"Draft Output:\n{json.dumps(draft, ensure_ascii=False)}"
    )
    raw_ver = llm_backend.generate(
        [{"role": "system", "content": ver_sys_p}, {"role": "user", "content": ver_usr_p}],
        max_new_tokens=800,
        temperature=0.0,
    )
    verified = _extract_json(raw_ver)
    v_steps = [st for st in verified.get("steps", []) if isinstance(st, dict)]
    return {
        "method": "C_joint_nl_fol_cot",
        "plan": verified.get("plan", draft.get("plan", [])),
        "steps": v_steps or draft.get("steps", []),
        "explanation": str(verified.get("explanation", draft.get("explanation", ""))).strip(),
        "draft": draft,
        "num_llm_calls": 2,
        "latency_sec": round(time.perf_counter() - t0, 3),
    }


def run_verified_refinement(
    llm_backend: Any,
    premises_nl: Sequence[str],
    premises_fol: Sequence[str],
    selected_indices: Sequence[int],
    query: str,
    predicted_answer: str,
    max_iters: int = 2,
    initial_draft: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    FoVer (Pei et al., TACL 2025) + Explanation-Refiner (Quan et al., EMNLP 2024):
      Initial Planner+Solver trace -> Z3 step verification -> targeted repair loop.
    """
    t0 = time.perf_counter()
    llm_calls = 0
    if initial_draft is not None:
        cur = {
            "steps": initial_draft.get("steps", []),
            "explanation": initial_draft.get("explanation", ""),
        }
    else:
        cur = _run_symbcot_planner_solver(
            llm_backend, premises_nl, premises_fol, selected_indices, query, predicted_answer
        )
        llm_calls += 1

    ver = verify_trace(cur.get("steps", []), premises_fol, gold_premises_used=selected_indices)

    for _ in range(max_iters):
        if ver["proof_validity"] == 1.0:
            break
        err_list = ver["errors"] or [
            "Previous output produced empty or unparseable `steps`. Return complete valid JSON with `steps` and `explanation`."
        ]
        err_txt = "\n".join(f"- {e}" for e in err_list)
        prem_txt = "\n".join(
            f"P{i}: {premises_nl[i]} | FOL: {premises_fol[i]}" for i in selected_indices
        )
        sys_p = (
            "You are an Explanation-Refiner. A formal Z3 verifier (FoVer) found logical errors in your reasoning trace. "
            "Fix ONLY the invalid steps using strictly the provided premises (do NOT add outside knowledge). "
            "Return ONLY valid JSON with `steps` and `explanation`."
        )
        usr_p = (
            f"Premises:\n{prem_txt}\n\nQuestion: {query}\nPredicted Answer: {predicted_answer}\n\n"
            f"Previous JSON:\n{json.dumps({'steps': cur.get('steps', []), 'explanation': cur.get('explanation', '')}, ensure_ascii=False)}\n\n"
            f"Z3 Verifier Errors:\n{err_txt}"
        )
        raw = llm_backend.generate(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            max_new_tokens=800,
            temperature=0.0,
        )
        llm_calls += 1
        cur = _extract_json(raw)
        cur["steps"] = [st for st in cur.get("steps", []) if isinstance(st, dict)]
        ver = verify_trace(cur["steps"], premises_fol, gold_premises_used=selected_indices)

    return {
        "method": "D_verified_refinement",
        "steps": cur.get("steps", []),
        "explanation": str(cur.get("explanation", "")).strip(),
        "verification": ver,
        "num_llm_calls": llm_calls,
        "latency_sec": round(time.perf_counter() - t0, 3),
    }
