"""
FOL Parser, Validator, and Canonicalizer (Option A: Unicode FOLIO/MALLS standard).

Canonical conventions:
- Quantifiers: ∀x (...), ∃x (...)
- Logical operators: ¬, ∧, ∨, →, ↔, ⊕
- Comparison/arithmetic operators (preserved): =, ≠, <, >, ≤, ≥, +, -, *, /
- Consistent spacing around binary operators, no space after ¬, clean comma spacing.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import re
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

TOKEN_SPEC = [
    ("SKIP", r"\s+"),
    ("FORALL_FUNC", r"\b(?:ForAll|forall)\b(?=\s*\()"),
    ("EXISTS_FUNC", r"\b(?:Exists|exists)\b(?=\s*\()"),
    ("FORALL_SYM", r"∀|\b(?:forall)\b"),
    ("EXISTS_SYM", r"∃|\b(?:exists)\b"),
    ("IFF", r"↔|<->|<=>"),
    ("IMPLIES", r"→|->|=>"),
    ("XOR", r"⊕|\bXOR\b"),
    ("AND", r"∧|&&|&|\bAND\b"),
    ("OR", r"∨|\|\||\||\bOR\b"),
    ("NOT", r"¬|~|!(?!=)|\bNOT\b"),
    ("CMP", r"≠|!=|≤|<=|≥|>=|=|<|>"),
    ("ARITH", r"[+\-*/]"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("COMMA", r","),
    ("NUMBER", r"\d+(?:\.\d+)?"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_']*"),
    ("MISMATCH", r"."),
]

TOKEN_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in TOKEN_SPEC))


@dataclass
class Token:
    kind: str
    value: str
    pos: int


def tokenize(text: str) -> Tuple[List[Token], Optional[str]]:
    tokens: List[Token] = []
    for m in TOKEN_RE.finditer(text):
        kind = m.lastgroup
        val = m.group()
        if kind == "SKIP":
            continue
        if kind == "MISMATCH":
            return [], f"Unexpected character {val!r} at pos {m.start()}"
        tokens.append(Token(kind, val, m.start()))
    return tokens, None


# ---------------------------------------------------------------------------
# AST Nodes
# ---------------------------------------------------------------------------

class Node:
    pass


@dataclass
class QuantNode(Node):
    quant: str  # "∀" or "∃"
    var: str
    body: Node


@dataclass
class BinOpNode(Node):
    op: str  # "↔", "→", "⊕", "∨", "∧"
    left: Node
    right: Node


@dataclass
class NotNode(Node):
    expr: Node


@dataclass
class CmpNode(Node):
    op: str  # "=", "≠", "<", ">", "≤", "≥"
    left: Node
    right: Node


@dataclass
class ArithNode(Node):
    op: str
    left: Node
    right: Node


@dataclass
class PredNode(Node):
    name: str
    args: List[Node]


@dataclass
class AtomNode(Node):
    name: str  # constant, variable, number, or 0-arity proposition


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

OP_NORM = {
    "↔": "↔", "<->": "↔", "<=>": "↔",
    "→": "→", "->": "→", "=>": "→",
    "⊕": "⊕", "XOR": "⊕",
    "∨": "∨", "||": "∨", "|": "∨", "OR": "∨",
    "∧": "∧", "&&": "∧", "&": "∧", "AND": "∧",
    "≠": "≠", "!=": "≠",
    "≤": "≤", "<=": "≤",
    "≥": "≥", ">=": "≥",
    "=": "=", "<": "<", ">": ">",
}


class ParseError(Exception):
    pass


class FOLParser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.i = 0

    def peek(self, offset: int = 0) -> Optional[Token]:
        idx = self.i + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def consume(self, expected_kind: Optional[str] = None) -> Token:
        tok = self.peek()
        if tok is None:
            raise ParseError(f"Unexpected end of input (expected {expected_kind})")
        if expected_kind and tok.kind != expected_kind:
            raise ParseError(f"Expected {expected_kind}, got {tok.kind} ({tok.value!r}) at pos {tok.pos}")
        self.i += 1
        return tok

    def parse(self) -> Node:
        if not self.tokens:
            raise ParseError("Empty formula")
        node = self.parse_iff()
        if self.peek() is not None:
            tok = self.peek()
            raise ParseError(f"Trailing token {tok.kind} ({tok.value!r}) at pos {tok.pos}")
        return node

    def parse_iff(self) -> Node:
        left = self.parse_implies()
        while self.peek() and self.peek().kind == "IFF":
            op = OP_NORM[self.consume().value]
            right = self.parse_implies()
            left = BinOpNode(op, left, right)
        return left

    def parse_implies(self) -> Node:
        left = self.parse_xor()
        if self.peek() and self.peek().kind == "IMPLIES":
            op = OP_NORM[self.consume().value]
            right = self.parse_implies()  # right-associative
            return BinOpNode(op, left, right)
        return left

    def parse_xor(self) -> Node:
        left = self.parse_or()
        while self.peek() and self.peek().kind == "XOR":
            op = OP_NORM[self.consume().value]
            right = self.parse_or()
            left = BinOpNode(op, left, right)
        return left

    def parse_or(self) -> Node:
        left = self.parse_and()
        while self.peek() and self.peek().kind == "OR":
            op = OP_NORM[self.consume().value]
            right = self.parse_and()
            left = BinOpNode(op, left, right)
        return left

    def parse_and(self) -> Node:
        left = self.parse_unary()
        while self.peek() and self.peek().kind == "AND":
            op = OP_NORM[self.consume().value]
            right = self.parse_unary()
            left = BinOpNode(op, left, right)
        return left

    def parse_unary(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise ParseError("Unexpected end of input in unary")

        if tok.kind == "NOT":
            self.consume()
            return NotNode(self.parse_unary())

        # Function-style quantifier: ForAll(x, body) or ForAll(x, y, body)
        if tok.kind in ("FORALL_FUNC", "EXISTS_FUNC"):
            q = "∀" if tok.kind == "FORALL_FUNC" else "∃"
            self.consume()
            self.consume("LPAREN")
            vars_list = [self.consume("IDENT").value]
            self.consume("COMMA")
            # Support multi-variable ForAll(x, y, body)
            while (
                self.peek()
                and self.peek().kind == "IDENT"
                and self.peek(1)
                and self.peek(1).kind == "COMMA"
            ):
                vars_list.append(self.consume("IDENT").value)
                self.consume("COMMA")
            body = self.parse_iff()
            self.consume("RPAREN")
            node = body
            for v in reversed(vars_list):
                node = QuantNode(q, v, node)
            return node

        # Symbol-style quantifier: ∀x body, ∀x, body, ∀x (body)
        if tok.kind in ("FORALL_SYM", "EXISTS_SYM"):
            q = "∀" if tok.kind == "FORALL_SYM" else "∃"
            self.consume()
            var = self.consume("IDENT").value
            if self.peek() and self.peek().kind == "COMMA":
                self.consume("COMMA")
            # Quantifier binds as tightly as unary if followed by '(' or another quantifier/unary,
            # or binds the full remainder if unparenthesized at top-level.
            if self.peek() and self.peek().kind == "LPAREN":
                self.consume("LPAREN")
                body = self.parse_iff()
                self.consume("RPAREN")
                return QuantNode(q, var, body)
            else:
                body = self.parse_iff()
                return QuantNode(q, var, body)

        return self.parse_comparison()

    def parse_comparison(self) -> Node:
        left = self.parse_arith()
        if self.peek() and self.peek().kind == "CMP":
            op = OP_NORM[self.consume().value]
            right = self.parse_arith()
            return CmpNode(op, left, right)
        return left

    def parse_arith(self) -> Node:
        left = self.parse_primary()
        while self.peek() and self.peek().kind == "ARITH":
            op = self.consume().value
            right = self.parse_primary()
            left = ArithNode(op, left, right)
        return left

    def parse_primary(self) -> Node:
        tok = self.peek()
        if tok is None:
            raise ParseError("Unexpected end of input in primary")

        if tok.kind == "LPAREN":
            self.consume("LPAREN")
            expr = self.parse_iff()
            self.consume("RPAREN")
            return expr

        if tok.kind == "NUMBER":
            self.consume()
            return AtomNode(tok.value)

        if tok.kind == "IDENT":
            name = self.consume().value
            if self.peek() and self.peek().kind == "LPAREN":
                self.consume("LPAREN")
                args: List[Node] = []
                if self.peek() and self.peek().kind != "RPAREN":
                    args.append(self.parse_arith())
                    while self.peek() and self.peek().kind == "COMMA":
                        self.consume("COMMA")
                        args.append(self.parse_arith())
                self.consume("RPAREN")
                return PredNode(name, args)
            return AtomNode(name)

        raise ParseError(f"Unexpected token {tok.kind} ({tok.value!r}) at pos {tok.pos}")


# ---------------------------------------------------------------------------
# Pretty Printer (Option A: Unicode Canonical FOL)
# ---------------------------------------------------------------------------

PREC = {
    "↔": 1,
    "→": 2,
    "⊕": 3,
    "∨": 4,
    "∧": 5,
    "CMP": 6,
    "ARITH": 7,
    "NOT": 8,
    "QUANT": 8,
    "ATOM": 9,
}


def format_fol(node: Node, parent_prec: int = 0, is_right: bool = False) -> str:
    if isinstance(node, AtomNode):
        return node.name

    if isinstance(node, PredNode):
        args_str = ", ".join(format_fol(a, 0) for a in node.args)
        return f"{node.name}({args_str})"

    if isinstance(node, ArithNode):
        s = f"{format_fol(node.left, PREC['ARITH'])} {node.op} {format_fol(node.right, PREC['ARITH'])}"
        return f"({s})" if parent_prec > PREC["ARITH"] else s

    if isinstance(node, CmpNode):
        s = f"{format_fol(node.left, PREC['CMP'])} {node.op} {format_fol(node.right, PREC['CMP'])}"
        return f"({s})" if parent_prec > PREC["CMP"] else s

    if isinstance(node, NotNode):
        inner = node.expr
        if isinstance(inner, (PredNode, AtomNode, NotNode, QuantNode)):
            return f"¬{format_fol(inner, PREC['NOT'])}"
        return f"¬({format_fol(inner, 0)})"

    if isinstance(node, QuantNode):
        # Collapse nested quantifiers cleanly: ∀x ∀y (...) or ∀x (∀y (...))
        # Using standard FOLIO/MALLS style: ∀x (...) and ∀x ∀y (...)
        qs = [f"{node.quant}{node.var}"]
        cur = node.body
        while isinstance(cur, QuantNode):
            qs.append(f"{cur.quant}{cur.var}")
            cur = cur.body
        body_str = format_fol(cur, 0)
        return f"{' '.join(qs)} ({body_str})"

    if isinstance(node, BinOpNode):
        my_prec = PREC[node.op]
        left_s = format_fol(node.left, my_prec, is_right=False)
        # For implication, parenthesize nested left implication; right is naturally right-assoc
        if node.op == "→" and isinstance(node.left, BinOpNode) and node.left.op == "→":
            left_s = f"({left_s})"
        right_s = format_fol(node.right, my_prec + (1 if node.op != "→" else 0), is_right=True)
        # Keep parens around ∧/∨ inside → for readability if needed? No, standard precedence is clean,
        # OR adding parens around (A ∧ B) → C is standard in FOLIO/MALLS when clarity helps.
        s = f"{left_s} {node.op} {right_s}"
        if parent_prec > my_prec or (parent_prec == my_prec and is_right and node.op in ("→", "↔")):
            return f"({s})"
        return s

    raise ValueError(f"Unknown AST node: {node}")


# ---------------------------------------------------------------------------
# AST Analysis & Validation
# ---------------------------------------------------------------------------

@dataclass
class FOLAnalysis:
    valid: bool
    canonical: Optional[str] = None
    error: Optional[str] = None
    predicates: List[Tuple[str, int]] = field(default_factory=list)
    bound_vars: Set[str] = field(default_factory=set)
    unbound_vars: Set[str] = field(default_factory=set)
    constants: Set[str] = field(default_factory=set)
    quantifier_count: int = 0
    has_forall: bool = False
    has_exists: bool = False
    has_not: bool = False
    has_and: bool = False
    has_or: bool = False
    has_implies: bool = False
    has_iff: bool = False
    has_xor: bool = False
    has_cmp: bool = False
    has_arith: bool = False
    max_arity: int = 0
    max_quant_depth: int = 0


def _is_var_name(name: str) -> bool:
    """Heuristic for lowercase FOL variable names (e.g. x, y, s, m1, c2)."""
    return bool(re.fullmatch(r"[a-z][0-9]?", name))


def _walk(node: Node, bound: Set[str], q_depth: int, res: FOLAnalysis) -> None:
    if isinstance(node, QuantNode):
        res.quantifier_count += 1
        if node.quant == "∀":
            res.has_forall = True
        else:
            res.has_exists = True
        new_depth = q_depth + 1
        if new_depth > res.max_quant_depth:
            res.max_quant_depth = new_depth
        res.bound_vars.add(node.var)
        _walk(node.body, bound | {node.var}, new_depth, res)

    elif isinstance(node, BinOpNode):
        if node.op == "∧":
            res.has_and = True
        elif node.op == "∨":
            res.has_or = True
        elif node.op == "→":
            res.has_implies = True
        elif node.op == "↔":
            res.has_iff = True
        elif node.op == "⊕":
            res.has_xor = True
        _walk(node.left, bound, q_depth, res)
        _walk(node.right, bound, q_depth, res)

    elif isinstance(node, NotNode):
        res.has_not = True
        _walk(node.expr, bound, q_depth, res)

    elif isinstance(node, CmpNode):
        res.has_cmp = True
        _walk(node.left, bound, q_depth, res)
        _walk(node.right, bound, q_depth, res)

    elif isinstance(node, ArithNode):
        res.has_arith = True
        _walk(node.left, bound, q_depth, res)
        _walk(node.right, bound, q_depth, res)

    elif isinstance(node, PredNode):
        arity = len(node.args)
        res.predicates.append((node.name, arity))
        if arity > res.max_arity:
            res.max_arity = arity
        for a in node.args:
            _walk(a, bound, q_depth, res)

    elif isinstance(node, AtomNode):
        if not re.fullmatch(r"\d+(?:\.\d+)?", node.name):
            if node.name not in bound:
                if _is_var_name(node.name):
                    res.unbound_vars.add(node.name)
                else:
                    res.constants.add(node.name)


def parse_and_canonicalize(fol: str) -> FOLAnalysis:
    """Parse, validate, and canonicalize a single FOL formula."""
    if not fol or not fol.strip():
        return FOLAnalysis(valid=False, error="Empty string")
    if "\ufffd" in fol:
        return FOLAnalysis(valid=False, error="Contains Unicode replacement character ()")

    tokens, tok_err = tokenize(fol.strip())
    if tok_err:
        return FOLAnalysis(valid=False, error=tok_err)

    try:
        ast = FOLParser(tokens).parse()
    except ParseError as e:
        return FOLAnalysis(valid=False, error=str(e))

    res = FOLAnalysis(valid=True, canonical=format_fol(ast))
    _walk(ast, set(), 0, res)
    return res


if __name__ == "__main__":
    # Quick smoke test
    samples = [
        "ForAll(x, (completed_core_curriculum(x) ∧ passed_science_assessment(x)) → qualified_for_advanced_courses(x))",
        "ForAll(x, ForAll(d, (faculty_member(x) ∧ has_degree(x, d) ∧ higher(d, BA)) → teach_undergrad(x)))",
        "ForAll(s, ForAll(m, (attendance(s,m) ≥ 80) → allowed_exam(s,m)))",
        "∀x (¬PEP8(x) → ¬WT(x))",
        "Exists(x, PowerEfficient(x)) → Exists(x, HighPerformance(x))",
        "completed_core_curriculum(Sophia)",
        "(AttendsLectures(x) → HigherChancePass(x))",
    ]
    for s in samples:
        a = parse_and_canonicalize(s)
        print("IN :", s)
        print("OUT:", a.canonical, "| valid:", a.valid, "| unbound:", a.unbound_vars, "| cmp:", a.has_cmp)
