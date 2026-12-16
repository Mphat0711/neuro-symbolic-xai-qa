"""
Experiment 1 Evaluation Suite for NL-to-FOL Translation (DS310.R11).

Implements all 4 metrics specified in the research proposal:
  1. SVR    : Syntax Validity Rate (via AST parser in fol_canonicalizer.py)
  2. BLEU-4 : Corpus BLEU-4 using SacreBLEU with a unified FOL tokenizer
  3. EM     : Exact Match after Option A canonicalization
  4. LE     : Logical Equivalence via Z3 (UNSAT of negated equivalence after
              predicate & constant alignment), explicitly reporting LE_unknown count.

Also includes resource profiling helpers (parameter count, weight size MB,
precision, peak GPU VRAM) for Experiment 1 reporting.

100% path-portable (runs identically locally and on Kaggle).
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    import sacrebleu
except ImportError:
    sacrebleu = None

try:
    import z3
    HAS_Z3 = True
except ImportError:
    HAS_Z3 = False

try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from logic.fol_parser import (
    ArithNode,
    AtomNode,
    BinOpNode,
    CmpNode,
    FOLParser,
    Node,
    NotNode,
    PredNode,
    QuantNode,
    parse_and_canonicalize,
    tokenize,
)

# ---------------------------------------------------------------------------
# Unified FOL Tokenizer for SacreBLEU
# ---------------------------------------------------------------------------

FOL_TOK_RE = re.compile(
    r"∀|∃|↔|→|⊕|∧|∨|¬|≠|≤|≥|=|<|>|\(|\)|,|\+|-|\*|/|\d+(?:\.\d+)?|[A-Za-z_][A-Za-z0-9_']*"
)


def fol_tokenize_str(fol: str) -> str:
    """Space-separated unified FOL token stream for consistent SacreBLEU scoring."""
    return " ".join(FOL_TOK_RE.findall(fol))


# ---------------------------------------------------------------------------
# Name Normalization & Predicate/Constant Alignment for LE
# ---------------------------------------------------------------------------

def _norm_ident(name: str) -> str:
    """Normalize CamelCase and snake_case identifiers into lowercase tokens for matching."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    s = re.sub(r"[^a-zA-Z0-9]+", " ", s).strip().lower()
    # Strip very common boilerplate prefixes like is_, has_, can_
    s = re.sub(r"^(is|has|can|be|does|the)\s+", "", s)
    return s


def _ident_similarity(a: str, b: str) -> float:
    na, nb = _norm_ident(a), _norm_ident(b)
    if na == nb:
        return 1.0
    seq_sim = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    return 0.5 * seq_sim + 0.5 * jac


def _align_names(pred_names: List[str], gold_names: List[str]) -> Dict[str, str]:
    """Align predicted names to gold names maximizing total similarity (Hungarian or greedy)."""
    if not pred_names or not gold_names:
        return {}
    p_uniq = sorted(set(pred_names))
    g_uniq = sorted(set(gold_names))

    if HAS_SCIPY and len(p_uniq) > 1 and len(g_uniq) > 1:
        import numpy as np
        cost = np.zeros((len(p_uniq), len(g_uniq)), dtype=float)
        for i, p in enumerate(p_uniq):
            for j, g in enumerate(g_uniq):
                cost[i, j] = -_ident_similarity(p, g)
        row_ind, col_ind = linear_sum_assignment(cost)
        return {p_uniq[i]: g_uniq[j] for i, j in zip(row_ind, col_ind)}

    # Greedy fallback
    pairs = [(_ident_similarity(p, g), p, g) for p in p_uniq for g in g_uniq]
    pairs.sort(reverse=True)
    mapping: Dict[str, str] = {}
    used_g: Set[str] = set()
    for sim, p, g in pairs:
        if p not in mapping and g not in used_g:
            mapping[p] = g
            used_g.add(g)
    return mapping


# ---------------------------------------------------------------------------
# AST -> Z3 Converter for Logical Equivalence (LE)
# ---------------------------------------------------------------------------

def _collect_symbols(node: Node, bound: Set[str], preds: Dict[int, Set[str]], consts: Set[str], numeric_preds: Set[str], numeric_vars: Set[str]) -> None:
    if isinstance(node, QuantNode):
        _collect_symbols(node.body, bound | {node.var}, preds, consts, numeric_preds, numeric_vars)
    elif isinstance(node, BinOpNode):
        _collect_symbols(node.left, bound, preds, consts, numeric_preds, numeric_vars)
        _collect_symbols(node.right, bound, preds, consts, numeric_preds, numeric_vars)
    elif isinstance(node, NotNode):
        _collect_symbols(node.expr, bound, preds, consts, numeric_preds, numeric_vars)
    elif isinstance(node, (CmpNode, ArithNode)):
        # Terms inside arithmetic/comparison are numeric (Real)
        for side in (node.left, node.right):
            if isinstance(side, PredNode):
                numeric_preds.add(side.name)
            elif isinstance(side, AtomNode) and side.name in bound:
                numeric_vars.add(side.name)
        _collect_symbols(node.left, bound, preds, consts, numeric_preds, numeric_vars)
        _collect_symbols(node.right, bound, preds, consts, numeric_preds, numeric_vars)
    elif isinstance(node, PredNode):
        preds.setdefault(len(node.args), set()).add(node.name)
        for a in node.args:
            _collect_symbols(a, bound, preds, consts, numeric_preds, numeric_vars)
    elif isinstance(node, AtomNode):
        if not re.fullmatch(r"\d+(?:\.\d+)?", node.name) and node.name not in bound:
            consts.add(node.name)


class _Z3Builder:
    def __init__(
        self,
        entity_sort,
        pred_map: Dict[str, str],
        const_map: Dict[str, str],
        numeric_preds: Set[str],
        numeric_vars: Set[str],
    ):
        self.E = entity_sort
        self.pred_map = pred_map
        self.const_map = const_map
        self.numeric_preds = numeric_preds
        self.numeric_vars = numeric_vars
        self.z3_funcs: Dict[Tuple[str, Tuple[str, ...], str], object] = {}
        self.z3_consts: Dict[Tuple[str, str], object] = {}
        self._var_counter = 0

    def _get_const(self, raw_name: str, as_real: bool = False):
        if re.fullmatch(r"\d+(?:\.\d+)?", raw_name):
            return z3.RealVal(raw_name)
        name = self.const_map.get(raw_name, raw_name)
        sort_tag = "R" if as_real else "E"
        key = (name, sort_tag)
        if key not in self.z3_consts:
            self.z3_consts[key] = z3.Real(f"c_{name}") if as_real else z3.Const(f"c_{name}", self.E)
        return self.z3_consts[key]

    def _get_func(self, raw_name: str, arg_sorts: List, ret_sort):
        name = self.pred_map.get(raw_name, raw_name)
        key = (name, tuple(str(s) for s in arg_sorts), str(ret_sort))
        if key not in self.z3_funcs:
            self.z3_funcs[key] = z3.Function(f"p_{name}", *arg_sorts, ret_sort)
        return self.z3_funcs[key]

    def build_term(self, node: Node, env: Dict[str, object], prefer_real: bool = False):
        if isinstance(node, AtomNode):
            if node.name in env:
                return env[node.name]
            return self._get_const(node.name, as_real=prefer_real)
        if isinstance(node, ArithNode):
            l = self.build_term(node.left, env, prefer_real=True)
            r = self.build_term(node.right, env, prefer_real=True)
            if node.op == "+": return l + r
            if node.op == "-": return l - r
            if node.op == "*": return l * r
            if node.op == "/": return l / r
            raise ValueError(f"Unsupported arith op: {node.op}")
        if isinstance(node, PredNode):
            z_args = [self.build_term(a, env, prefer_real=False) for a in node.args]
            arg_sorts = [a.sort() for a in z_args]
            mapped_name = self.pred_map.get(node.name, node.name)
            ret = z3.RealSort() if (prefer_real or mapped_name in self.numeric_preds or node.name in self.numeric_preds) else self.E
            fn = self._get_func(node.name, arg_sorts, ret)
            return fn(*z_args)
        raise ValueError(f"Unexpected term node: {node}")

    def build_formula(self, node: Node, env: Dict[str, object]):
        if isinstance(node, QuantNode):
            self._var_counter += 1
            is_num = node.var in self.numeric_vars
            zv = z3.Real(f"v_{self._var_counter}") if is_num else z3.Const(f"v_{self._var_counter}", self.E)
            new_env = dict(env)
            new_env[node.var] = zv
            body = self.build_formula(node.body, new_env)
            return z3.ForAll([zv], body) if node.quant == "∀" else z3.Exists([zv], body)

        if isinstance(node, NotNode):
            return z3.Not(self.build_formula(node.expr, env))

        if isinstance(node, BinOpNode):
            l = self.build_formula(node.left, env)
            r = self.build_formula(node.right, env)
            if node.op == "∧": return z3.And(l, r)
            if node.op == "∨": return z3.Or(l, r)
            if node.op == "→": return z3.Implies(l, r)
            if node.op == "↔": return l == r
            if node.op == "⊕": return z3.Xor(l, r)
            raise ValueError(f"Unsupported binop: {node.op}")

        if isinstance(node, CmpNode):
            # Equality between entities vs numeric comparisons
            is_num_cmp = node.op in ("<", ">", "≤", "≥") or isinstance(node.left, ArithNode) or isinstance(node.right, ArithNode)
            if isinstance(node.right, AtomNode) and re.fullmatch(r"\d+(?:\.\d+)?", node.right.name):
                is_num_cmp = True
            if isinstance(node.left, AtomNode) and re.fullmatch(r"\d+(?:\.\d+)?", node.left.name):
                is_num_cmp = True
            l = self.build_term(node.left, env, prefer_real=is_num_cmp)
            r = self.build_term(node.right, env, prefer_real=is_num_cmp)
            if node.op == "=": return l == r
            if node.op == "≠": return l != r
            if node.op == "<": return l < r
            if node.op == ">": return l > r
            if node.op == "≤": return l <= r
            if node.op == "≥": return l >= r
            raise ValueError(f"Unsupported cmp op: {node.op}")

        if isinstance(node, PredNode):
            z_args = [self.build_term(a, env, prefer_real=False) for a in node.args]
            arg_sorts = [a.sort() for a in z_args]
            fn = self._get_func(node.name, arg_sorts, z3.BoolSort())
            return fn(*z_args)

        if isinstance(node, AtomNode):
            # 0-arity proposition
            name = self.pred_map.get(node.name, node.name)
            return z3.Bool(f"prop_{name}")

        raise ValueError(f"Unexpected formula node: {node}")


def check_logical_equivalence(pred_fol: str, gold_fol: str, timeout_ms: int = 1000) -> str:
    """
    Check logical equivalence between pred_fol and gold_fol after predicate/constant alignment.
    Returns one of: "equiv", "not_equiv", "unknown", "invalid_pred".
    """
    pa = parse_and_canonicalize(pred_fol)
    if not pa.valid:
        return "invalid_pred"
    ga = parse_and_canonicalize(gold_fol)
    if not ga.valid:
        return "unknown"

    # Fast exact canonical match shortcut
    if pa.canonical == ga.canonical:
        return "equiv"

    if not HAS_Z3:
        return "unknown"

    try:
        p_toks, _ = tokenize(pa.canonical or pred_fol)
        g_toks, _ = tokenize(ga.canonical or gold_fol)
        p_ast = FOLParser(p_toks).parse()
        g_ast = FOLParser(g_toks).parse()

        p_preds: Dict[int, Set[str]] = {}
        g_preds: Dict[int, Set[str]] = {}
        p_consts: Set[str] = set()
        g_consts: Set[str] = set()
        p_num_preds, g_num_preds = set(), set()
        p_num_vars, g_num_vars = set(), set()

        _collect_symbols(p_ast, set(), p_preds, p_consts, p_num_preds, p_num_vars)
        _collect_symbols(g_ast, set(), g_preds, g_consts, g_num_preds, g_num_vars)

        # Align predicates grouped by arity
        pred_map: Dict[str, str] = {}
        for arity, p_set in p_preds.items():
            g_set = g_preds.get(arity, set())
            if g_set:
                pred_map.update(_align_names(list(p_set), list(g_set)))

        const_map = _align_names(list(p_consts), list(g_consts))
        shared_num_preds = g_num_preds | {pred_map.get(p, p) for p in p_num_preds}

        E = z3.DeclareSort("Entity")
        # Share the exact same Z3 function/constant registry across both formulas!
        builder = _Z3Builder(E, pred_map={}, const_map={}, numeric_preds=shared_num_preds, numeric_vars=g_num_vars)
        z_gold = builder.build_formula(g_ast, {})

        builder.pred_map = pred_map
        builder.const_map = const_map
        builder.numeric_vars = p_num_vars
        z_pred = builder.build_formula(p_ast, {})

        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        # Check UNSAT of negated equivalence: ¬(pred ↔ gold)
        solver.add(z3.Not(z_pred == z_gold))
        res = solver.check()
        if res == z3.unsat:
            return "equiv"
        if res == z3.sat:
            return "not_equiv"
        return "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Full Corpus Evaluation (SVR, BLEU-4, EM, LE)
# ---------------------------------------------------------------------------

def evaluate_predictions(
    preds: List[str],
    golds: List[str],
    z3_timeout_ms: int = 1000,
) -> Dict[str, object]:
    assert len(preds) == len(golds), f"Length mismatch: {len(preds)} vs {len(golds)}"
    n = len(golds)
    if n == 0:
        return {}

    svr_ok = 0
    em_ok = 0
    le_counts = Counter()
    pred_tok_strs: List[str] = []
    gold_tok_strs: List[str] = []

    for p, g in zip(preds, golds):
        pa = parse_and_canonicalize(p)
        ga = parse_and_canonicalize(g)

        p_can = pa.canonical if pa.valid and pa.canonical else p.strip()
        g_can = ga.canonical if ga.valid and ga.canonical else g.strip()

        if pa.valid:
            svr_ok += 1
        if pa.valid and p_can == g_can:
            em_ok += 1

        pred_tok_strs.append(fol_tokenize_str(p_can))
        gold_tok_strs.append(fol_tokenize_str(g_can))

        le_res = check_logical_equivalence(p, g, timeout_ms=z3_timeout_ms)
        le_counts[le_res] += 1

    bleu = sacrebleu.corpus_bleu(pred_tok_strs, [gold_tok_strs], tokenize="none")

    return {
        "num_samples": n,
        "BLEU-4": round(bleu.score, 2),
        "EM": round(em_ok / n * 100.0, 2),
        "LE": round(le_counts["equiv"] / n * 100.0, 2),
        "SVR": round(svr_ok / n * 100.0, 2),
        "LE_breakdown": {
            "equiv": le_counts["equiv"],
            "not_equiv": le_counts["not_equiv"],
            "invalid_pred": le_counts["invalid_pred"],
            "unknown": le_counts["unknown"],
        },
    }


def profile_model_resources(model, precision_str: str = "fp32") -> Dict[str, object]:
    """Measure model parameter count, weight size (MB), precision, and peak GPU VRAM."""
    import torch

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if torch.cuda.is_available()
        else None
    )
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "weight_size_mb": round(weight_bytes / (1024 ** 2), 2),
        "precision": precision_str,
        "peak_gpu_memory_mb": peak_vram_mb,
    }


def _self_test() -> None:
    print("=== UNIT TESTS FOR Z3 LE ALIGNMENT ===")
    cases = [
        ("Contraposition equiv", "∀x (¬B(x) → ¬A(x))", "∀y (A(y) → B(y))", "equiv"),
        ("Predicate rename + comm", "∀s (clean(s) ∧ well_tested(s) → good(s))", "∀x (WellTested(x) ∧ Clean(x) → Good(x))", "equiv"),
        ("Non-equiv reversed imp", "∀x (B(x) → A(x))", "∀x (A(x) → B(x))", "not_equiv"),
        ("Numeric threshold equiv", "∀s ∀m (attendance(s, m) ≥ 80 → allowed(s, m))", "∀x ∀c (¬(attendance(x, c) < 80) → allowed(x, c))", "equiv"),
        ("Invalid syntax", "∀x (A(x) →", "∀x (A(x))", "invalid_pred"),
    ]
    for name, p, g, exp in cases:
        got = check_logical_equivalence(p, g)
        status = "PASS" if got == exp else f"FAIL (got {got}, exp {exp})"
        print(f"  [{status}] {name}")

    # Gold vs Gold check on dev_100_pairs.jsonl if present
    dev_path = Path(__file__).resolve().parent.parent.parent / "data" / "processed" / "dev_100_pairs.jsonl"
    if dev_path.exists():
        golds = [json.loads(l)["fol"] for l in dev_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        res = evaluate_predictions(golds, golds)
        print("\n=== GOLD VS GOLD SANITY CHECK ON dev_100 ===")
        print(json.dumps(res, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NL-to-FOL predictions (BLEU-4, EM, LE, SVR).")
    parser.add_argument("--pred_file", type=str, default=None, help="JSONL file with 'pred' and 'gold' (or 'fol') keys")
    parser.add_argument("--self_test", action="store_true", help="Run built-in unit tests and dev_100 Gold sanity check")
    args = parser.parse_args()

    if args.self_test or not args.pred_file:
        _self_test()
        return

    rows = [json.loads(l) for l in Path(args.pred_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = [r.get("pred") or r.get("prediction") or "" for r in rows]
    golds = [r.get("gold") or r.get("target") or r.get("fol") or "" for r in rows]
    res = evaluate_predictions(preds, golds)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
