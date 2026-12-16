"""
Stage 3 Unified Question-to-FOL Validator & Z3 Symbolic Verifier (DS310.R11).

Supports all 4 Stage 3 target forms from the System Specification:
  1. Standard FOL formula `φ` (YNU Direct & MCQ Options)
  2. Epistemic operator `Provable(ψ)` (standalone or inside compound `φ ∧ ¬Provable(ψ)`)
  3. Unified Open-Query `?x : φ(x)`
  4. `UNFORMALIZABLE`

Provides:
  - `validate_question_target(target, kind)` -> (is_valid, canonical_target, used_predicates)
  - `verify_ynu_on_kb(kb_fols, target)` -> (verdict, used_premise_indices)
  - `verify_mcq_on_kb(kb_fols, opt_fols, criterion, assume_fol)` -> (letter, details)
  - `verify_open_on_kb(kb_fols, target)` -> (entailed_constants, used_premise_indices)
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import re
from typing import Dict, List, Optional, Set, Tuple

import z3

from evaluation.eval_nl2fol import _Z3Builder, _collect_symbols
from logic.fol_parser import (
    AtomNode,
    BinOpNode,
    FOLParser,
    Node,
    NotNode,
    PredNode,
    QuantNode,
    parse_and_canonicalize,
    tokenize,
)

OPEN_QUERY_RE = re.compile(r"^\?([a-z][a-z0-9_]*)\s*:\s*(.+)$")


# ---------------------------------------------------------------------------
# 1. Extended Question-FOL Parser & Validator (Provable / ?x:φ / UNFORMALIZABLE)
# ---------------------------------------------------------------------------

def _extract_provable_calls(expr: str) -> Tuple[str, Dict[str, str]]:
    """
    Replace every `Provable(...)` (handling nested parentheses) with a placeholder
    0-ary predicate `__PROV_0__`, returning `(replaced_expr, {placeholder: inner_fol})`.
    """
    out: List[str] = []
    mapping: Dict[str, str] = {}
    i = 0
    n = len(expr)
    while i < n:
        if expr.startswith("Provable(", i) and (i == 0 or not (expr[i - 1].isalnum() or expr[i - 1] == "_")):
            start = i + len("Provable(")
            depth = 1
            j = start
            while j < n and depth > 0:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                return expr, {}  # unbalanced parens -> let parser fail
            inner = expr[start : j - 1].strip()
            key = f"__PROV_{len(mapping)}__"
            mapping[key] = inner
            out.append(f"{key}(__dummy__)")
            i = j
        else:
            out.append(expr[i])
            i += 1
    return "".join(out), mapping


def _restore_provable_calls(canonical_outer: str, canonical_inner: Dict[str, str]) -> str:
    res = canonical_outer
    for key, inner in canonical_inner.items():
        res = res.replace(f"{key}(__dummy__)", f"Provable({inner})")
    return res


def validate_question_target(
    target: str,
    kind: str = "any",
) -> Tuple[bool, Optional[str], Set[Tuple[str, int]]]:
    """
    Validate and canonicalize a Stage 3 target string.
    kind: 'ynu' | 'mcq_opt' | 'open' | 'any'
    Returns: (is_valid, canonical_str, set_of_(pred_name, arity))
    """
    t = target.strip()
    if not t:
        return False, None, set()

    if t == "UNFORMALIZABLE":
        if kind in ("open", "any"):
            return True, "UNFORMALIZABLE", set()
        return False, None, set()

    # Open query: ?x : φ(x)
    m = OPEN_QUERY_RE.match(t)
    if m:
        if kind not in ("open", "any"):
            return False, None, set()
        var, body = m.group(1), m.group(2).strip()
        # Validate by wrapping with ∃var (body)
        wrapped = parse_and_canonicalize(f"∃{var} ({body})")
        if not wrapped.valid or wrapped.unbound_vars or not wrapped.predicates:
            return False, None, set()
        # Extract canonical body from `∃var (...)`
        can = wrapped.canonical or ""
        prefix = f"∃{var} ("
        if can.startswith(prefix) and can.endswith(")"):
            can_body = can[len(prefix) : -1]
        else:
            can_body = body
        return True, f"?{var} : {can_body}", set(wrapped.predicates)

    if kind == "open":
        return False, None, set()

    # Handle Provable(...) if present
    if "Provable(" in t:
        replaced, prov_map = _extract_provable_calls(t)
        if not prov_map:
            return False, None, set()
        all_preds: Set[Tuple[str, int]] = set()
        can_inners: Dict[str, str] = {}
        for k, inner in prov_map.items():
            a_in = parse_and_canonicalize(inner)
            if not a_in.valid or a_in.unbound_vars or not a_in.predicates:
                return False, None, set()
            can_inners[k] = a_in.canonical or inner
            all_preds.update(a_in.predicates)
        a_out = parse_and_canonicalize(replaced)
        if not a_out.valid or a_out.unbound_vars:
            return False, None, set()
        for p, ar in a_out.predicates:
            if not p.startswith("__PROV_"):
                all_preds.add((p, ar))
        can_full = _restore_provable_calls(a_out.canonical or replaced, can_inners)
        return True, can_full, all_preds

    # Standard FOL formula
    a = parse_and_canonicalize(t)
    if not a.valid or a.unbound_vars or not a.predicates:
        return False, None, set()
    return True, a.canonical or t, set(a.predicates)


# ---------------------------------------------------------------------------
# 2. Z3 Knowledge Base Engine & Question Verification
# ---------------------------------------------------------------------------

def _parse_ast(fol: str) -> Optional[Node]:
    a = parse_and_canonicalize(fol)
    if not a.valid or not a.canonical:
        return None
    toks, err = tokenize(a.canonical)
    if err or not toks:
        return None
    try:
        return FOLParser(toks).parse()
    except Exception:
        return None


class Z3KBVerifier:
    def __init__(self, kb_fols: List[str], timeout_ms: int = 2000):
        self.kb_fols = kb_fols
        self.timeout_ms = timeout_ms
        self.kb_nodes: List[Tuple[int, Node]] = []
        self.preds: Dict[int, Set[str]] = {}
        self.consts: Set[str] = set()
        self.numeric_preds: Set[str] = set()
        self.numeric_vars: Set[str] = set()
        self.E = z3.DeclareSort("Entity")

        for idx, f in enumerate(kb_fols):
            node = _parse_ast(f)
            if node is not None:
                self.kb_nodes.append((idx, node))
                _collect_symbols(node, set(), self.preds, self.consts, self.numeric_preds, self.numeric_vars)

    def _new_builder(self, extra_nodes: List[Node]) -> _Z3Builder:
        preds = {k: set(v) for k, v in self.preds.items()}
        consts = set(self.consts)
        num_p = set(self.numeric_preds)
        num_v = set(self.numeric_vars)
        for n in extra_nodes:
            _collect_symbols(n, set(), preds, consts, num_p, num_v)
        return _Z3Builder(self.E, {}, {}, num_p, num_v)

    def _check_entailment(
        self,
        query_node: Node,
        assume_node: Optional[Node] = None,
    ) -> Tuple[str, List[int]]:
        """
        Check KB (+ assume_node) against query_node.
        Returns (status, used_premise_indices) where status in:
          'ENTAILED', 'CONTRADICTED', 'UNDETERMINED', 'ERROR'
        """
        extra = [query_node] + ([assume_node] if assume_node is not None else [])
        builder = self._new_builder(extra)
        try:
            kb_z3: List[Tuple[int, object]] = [(idx, builder.build_formula(n, {})) for idx, n in self.kb_nodes]
            q_z3 = builder.build_formula(query_node, {})
            ass_z3 = builder.build_formula(assume_node, {}) if assume_node is not None else None
        except Exception:
            return "ERROR", []

        # 1. Check Entailment: UNSAT(KB ∧ ¬q)
        s_ent = z3.Solver()
        s_ent.set("timeout", self.timeout_ms)
        s_ent.set("unsat_core", True)
        for idx, expr in kb_z3:
            s_ent.assert_and_track(expr, f"p_{idx}")
        if ass_z3 is not None:
            s_ent.add(ass_z3)
        s_ent.add(z3.Not(q_z3))
        r_ent = s_ent.check()
        if r_ent == z3.unsat:
            core = sorted(int(str(c)[2:]) for c in s_ent.unsat_core() if str(c).startswith("p_"))
            return "ENTAILED", core

        # 2. Check Contradiction: UNSAT(KB ∧ q)
        s_con = z3.Solver()
        s_con.set("timeout", self.timeout_ms)
        s_con.set("unsat_core", True)
        for idx, expr in kb_z3:
            s_con.assert_and_track(expr, f"p_{idx}")
        if ass_z3 is not None:
            s_con.add(ass_z3)
        s_con.add(q_z3)
        r_con = s_con.check()
        if r_con == z3.unsat:
            core = sorted(int(str(c)[2:]) for c in s_con.unsat_core() if str(c).startswith("p_"))
            return "CONTRADICTED", core

        if r_ent == z3.sat and r_con == z3.sat:
            return "UNDETERMINED", []
        return "ERROR", []

    def eval_target(
        self,
        target: str,
        assume_fol: Optional[str] = None,
    ) -> Tuple[str, List[int]]:
        """
        Evaluate a standard or Provable-containing formula against KB.
        Returns (status, used_indices) in {'ENTAILED', 'CONTRADICTED', 'UNDETERMINED', 'ERROR'}.
        """
        assume_node = _parse_ast(assume_fol) if assume_fol else None

        if "Provable(" not in target:
            q_node = _parse_ast(target)
            if q_node is None:
                return "ERROR", []
            return self._check_entailment(q_node, assume_node=assume_node)

        # Evaluate each Provable(ψ) sub-formula recursively
        replaced, prov_map = _extract_provable_calls(target)
        if not prov_map:
            return "ERROR", []

        prov_truth: Dict[str, bool] = {}
        used_all: Set[int] = set()
        for key, inner in prov_map.items():
            st, core = self.eval_target(inner, assume_fol=assume_fol)
            if st == "ERROR":
                return "ERROR", []
            prov_truth[key] = (st == "ENTAILED")
            used_all.update(core)

        outer_node = _parse_ast(replaced)
        if outer_node is None:
            return "ERROR", []

        # Evaluate outer boolean tree combining standard atoms & epistemic booleans
        def _eval_node(n: Node) -> Tuple[str, Set[int]]:
            if isinstance(n, PredNode) and n.name in prov_truth:
                return ("ENTAILED" if prov_truth[n.name] else "CONTRADICTED"), set()
            if isinstance(n, NotNode):
                st, c = _eval_node(n.expr)
                if st == "ENTAILED":
                    return "CONTRADICTED", c
                if st == "CONTRADICTED":
                    return "ENTAILED", c
                return st, c
            if isinstance(n, BinOpNode) and n.op in ("∧", "∨"):
                s1, c1 = _eval_node(n.left)
                s2, c2 = _eval_node(n.right)
                if n.op == "∧":
                    if s1 == "ENTAILED" and s2 == "ENTAILED":
                        return "ENTAILED", c1 | c2
                    if s1 == "CONTRADICTED" or s2 == "CONTRADICTED":
                        return "CONTRADICTED", c1 | c2
                    return ("ERROR" if "ERROR" in (s1, s2) else "UNDETERMINED"), c1 | c2
                else:
                    if s1 == "ENTAILED" or s2 == "ENTAILED":
                        return "ENTAILED", c1 | c2
                    if s1 == "CONTRADICTED" and s2 == "CONTRADICTED":
                        return "CONTRADICTED", c1 | c2
                    return ("ERROR" if "ERROR" in (s1, s2) else "UNDETERMINED"), c1 | c2
            # Non-epistemic subtree -> evaluate directly in Z3
            st, core = self._check_entailment(n, assume_node=assume_node)
            return st, set(core)

        st, extra_used = _eval_node(outer_node)
        return st, sorted(used_all | extra_used)

    def verify_ynu(self, target: str) -> Tuple[str, List[int]]:
        """Map Z3 status to YNU answer: 'Yes' | 'No' | 'Uncertain' | 'ERROR'."""
        st, core = self.eval_target(target)
        if st == "ENTAILED":
            return "Yes", core
        if st == "CONTRADICTED":
            return "No", core
        if st == "UNDETERMINED":
            return "Uncertain", core
        return "ERROR", []

    def verify_mcq(
        self,
        opt_fols: Dict[str, str],
        criterion: str = "ENTAILED",
        assume_fol: Optional[str] = None,
    ) -> Tuple[Optional[str], Dict[str, Tuple[str, List[int]]]]:
        """
        Evaluate MCQ options {'A': fol, 'B': fol, 'C': fol, 'D': fol} with Lazy Activation.
        Returns (chosen_letter_or_None, {letter: (status, core)}).
        """
        results: Dict[str, Tuple[str, List[int]]] = {}
        for letter in ("A", "B", "C", "D"):
            if letter in opt_fols:
                results[letter] = self.eval_target(opt_fols[letter], assume_fol=assume_fol)

        crit = criterion.upper()
        if crit == "CONTRADICTED":
            hits = [k for k, (st, _) in results.items() if st == "CONTRADICTED"]
            return (hits[0] if len(hits) == 1 else None), results
        if crit == "UNDETERMINED":
            hits = [k for k, (st, _) in results.items() if st == "UNDETERMINED"]
            return (hits[0] if len(hits) == 1 else None), results

        # ENTAILED / STRONGEST / MIN_PREMISES with Lazy Activation
        entailed = [k for k, (st, _) in results.items() if st == "ENTAILED"]
        if len(entailed) == 1:
            return entailed[0], results
        if len(entailed) >= 2:
            if crit == "MIN_PREMISES":
                ranked = sorted(entailed, key=lambda k: len(results[k][1]))
                if len(results[ranked[0]][1]) < len(results[ranked[1]][1]):
                    return ranked[0], results
            elif crit == "STRONGEST":
                # Pick option i that entails every other entailed option j
                for i in entailed:
                    ni = _parse_ast(opt_fols[i])
                    if ni is None:
                        continue
                    strongest = True
                    for j in entailed:
                        if i == j:
                            continue
                        nj = _parse_ast(opt_fols[j])
                        if nj is None:
                            strongest = False
                            break
                        sub = Z3KBVerifier([opt_fols[i]], timeout_ms=self.timeout_ms)
                        st_ij, _ = sub._check_entailment(nj)
                        if st_ij != "ENTAILED":
                            strongest = False
                            break
                    if strongest:
                        return i, results
        return None, results

    def verify_open(self, target: str) -> Tuple[List[str], List[int]]:
        """
        Evaluate `?x : φ(x)` over:
          1. All KB Entity constants (e.g., `?x : MayJoinStudyAlpha(x)` -> `["Asha"]`)
          2. Unique numeric solution in Z3 Real/Int theory (e.g., `?x : enrolled(StudyAlpha) = x`
             or `?x : ServesHospitals(RouteBlue17, x)` -> `["12"]`, `["2"]`)
        Returns: (entailed_answers, used_premise_indices)
        """
        m = OPEN_QUERY_RE.match(target.strip())
        if not m:
            return [], []
        var, body = m.group(1), m.group(2).strip()
        entailed_consts: List[str] = []
        used_all: Set[int] = set()
        var_re = re.compile(rf"\b{re.escape(var)}\b")

        # 1. Entity constant enumeration
        for c in sorted(self.consts):
            inst = var_re.sub(c, body)
            st, core = self.eval_target(inst)
            if st == "ENTAILED":
                entailed_consts.append(c)
                used_all.update(core)
        if entailed_consts:
            return entailed_consts, sorted(used_all)

        # 2. Numeric solution via Z3 model + uniqueness check (KB ⊨ x = v)
        q_node = _parse_ast(body)
        if q_node is None:
            return [], []

        # Try both Real-typed query variable and Entity-typed numeric-literal lookup
        numeric_lits = sorted(set(re.findall(r"\b\d+(?:\.\d+)?\b", " ".join(self.kb_fols))))
        for lit in numeric_lits:
            inst = var_re.sub(lit, body)
            st, core = self.eval_target(inst)
            if st == "ENTAILED":
                entailed_consts.append(lit)
                used_all.update(core)
        if entailed_consts:
            return entailed_consts, sorted(used_all)

        # Direct Z3 Real solver for arithmetic expressions (e.g., x = a + b)
        try:
            builder = self._new_builder([q_node])
            z_x = z3.Real(f"q_{var}")
            kb_z3 = [(idx, builder.build_formula(n, {})) for idx, n in self.kb_nodes]
            q_z3 = builder.build_formula(q_node, {var: z_x})

            s1 = z3.Solver()
            s1.set("timeout", self.timeout_ms)
            for _, expr in kb_z3:
                s1.add(expr)
            s1.add(q_z3)
            if s1.check() == z3.sat:
                val = s1.model().eval(z_x, model_completion=True)
                # Verify uniqueness: UNSAT(KB ∧ φ(x) ∧ x != val)
                s2 = z3.Solver()
                s2.set("timeout", self.timeout_ms)
                s2.set("unsat_core", True)
                for idx, expr in kb_z3:
                    s2.assert_and_track(expr, f"p_{idx}")
                s2.add(q_z3)
                s2.add(z_x != val)
                if s2.check() == z3.unsat:
                    core = sorted(int(str(c)[2:]) for c in s2.unsat_core() if str(c).startswith("p_"))
                    val_str = str(val)
                    if "/" in val_str:
                        num, den = val_str.split("/")
                        fval = float(num) / float(den)
                        val_str = str(int(fval)) if fval.is_integer() else f"{fval:.4g}"
                    return [val_str], core
        except Exception:
            pass

        return [], []


# ---------------------------------------------------------------------------
# 3. Self-Test
# ---------------------------------------------------------------------------

def _run_self_test() -> None:
    kb = [
        "∀x (HasFever(x) ∧ ChestPain(x) → CardiacEval(x))",
        "∀x (CardiacEval(x) → SpecialistUnit(x))",
        "HasFever(John)",
        "ChestPain(John)",
        "¬AllergyHistory(John)",
    ]
    v = Z3KBVerifier(kb)

    # 1. Direct YNU
    ans, core = v.verify_ynu("SpecialistUnit(John)")
    assert ans == "Yes" and set(core) == {0, 1, 2, 3}, (ans, core)

    ans2, _ = v.verify_ynu("AllergyHistory(John)")
    assert ans2 == "No", ans2

    ans3, _ = v.verify_ynu("NeedsSurgery(John)")
    assert ans3 == "Uncertain", ans3

    # 2. Epistemic Provable
    ans4, _ = v.verify_ynu("Provable(NeedsSurgery(John))")
    assert ans4 == "No", ans4

    ans5, _ = v.verify_ynu("Provable(SpecialistUnit(John))")
    assert ans5 == "Yes", ans5

    # 3. Compound MCQ option with ¬Provable
    ok, can, preds = validate_question_target("SpecialistUnit(John) ∧ ¬Provable(NeedsSurgery(John))", kind="mcq_opt")
    assert ok and "Provable(" in (can or ""), (ok, can)
    letter, _ = v.verify_mcq(
        {
            "A": "NeedsSurgery(John)",
            "B": "SpecialistUnit(John) ∧ ¬Provable(NeedsSurgery(John))",
            "C": "AllergyHistory(John)",
            "D": "¬HasFever(John)",
        },
        criterion="ENTAILED",
    )
    assert letter == "B", letter

    # 4. MIN_PREMISES MCQ
    letter_min, _ = v.verify_mcq(
        {
            "A": "CardiacEval(John)",      # needs 3 premises (0, 2, 3)
            "B": "SpecialistUnit(John)",   # needs 4 premises (0, 1, 2, 3)
            "C": "AllergyHistory(John)",   # contradicted
            "D": "NeedsSurgery(John)",     # undetermined
        },
        criterion="MIN_PREMISES",
    )
    assert letter_min == "A", letter_min

    # 5. Open query
    ok_o, can_o, _ = validate_question_target("?x : SpecialistUnit(x)", kind="open")
    assert ok_o and can_o == "?x : SpecialistUnit(x)", (ok_o, can_o)
    hits, _ = v.verify_open("?x : SpecialistUnit(x)")
    assert hits == ["John"], hits

    # 6. UNFORMALIZABLE
    ok_u, can_u, _ = validate_question_target("UNFORMALIZABLE", kind="open")
    assert ok_u and can_u == "UNFORMALIZABLE"

    # 7. Numeric Open-Query (equality form: enrolled(StudyAlpha) = 12)
    kb_num = [
        "enrolled(StudyAlpha) = 12",
        "ServesHospitals(RouteBlue17, 2)",
    ]
    v_num = Z3KBVerifier(kb_num)
    hits_n1, core_n1 = v_num.verify_open("?x : enrolled(StudyAlpha) = x")
    assert hits_n1 == ["12"] and core_n1 == [0], (hits_n1, core_n1)

    # 8. Numeric Open-Query (binary predicate form: ServesHospitals(RouteBlue17, x))
    hits_n2, core_n2 = v_num.verify_open("?x : ServesHospitals(RouteBlue17, x)")
    assert hits_n2 == ["2"] and core_n2 == [1], (hits_n2, core_n2)

    # 9. MCQ with temporary assumption (assume_fol)
    letter_ass, _ = v.verify_mcq(
        {
            "A": "InitiateAllergyObservationProtocol(John)",
            "B": "AllergyHistory(John)",
            "C": "¬HasFever(John)",
            "D": "NeedsSurgery(John)",
        },
        criterion="ENTAILED",
        assume_fol="∀x (¬AllergyHistory(x) ∧ PrescribedAntibiotics(x) → InitiateAllergyObservationProtocol(x)) ∧ PrescribedAntibiotics(John)",
    )
    assert letter_ass == "A", letter_ass

    print("ALL 9 STAGE-3 Z3 VERIFIER SELF-TESTS PASSED!")


if __name__ == "__main__":
    _run_self_test()
