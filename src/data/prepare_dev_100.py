"""
Audit Logic_Based_Educational_Queries.json, canonicalize FOL to Option A (Unicode FOLIO/MALLS),
deduplicate by record cluster (zero leakage), and select 100 cleanest, most diverse records for dev.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from logic.fol_parser import (
    BinOpNode,
    FOLAnalysis,
    FOLParser,
    NotNode,
    QuantNode,
    parse_and_canonicalize,
    tokenize,
)

PROJECT_ROOT = Path(r"d:\DS310\Project")
RAW_DATA_PATH = PROJECT_ROOT / "data" / "Logic_Based_Educational_Queries.json"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

VIET_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
NL_FOL_LEAK_RE = re.compile(r"[∀∃→↔∧∨¬]|ForAll\(|Exists\(")
ANAPHORA_RE = re.compile(
    r"\b(previous|preceding|above|prior|earlier)\s+(statement|premise|rule|logical rule|conclusion)"
    r"|\bconclusion from \(\d+\)|\babove logical rule",
    re.IGNORECASE,
)
HEAVY_MATH_RE = re.compile(r"[\^*:]|0\.\d+\*|≠|m1\s*≠|e\^")
NOT_NEC_RE = re.compile(r"does not necessarily follow|not necessarily imply", re.IGNORECASE)
WORD_RE = re.compile(r"[a-z]{3,}")


def _has_quant(node) -> bool:
    if isinstance(node, QuantNode):
        return True
    if isinstance(node, NotNode):
        return _has_quant(node.expr)
    if isinstance(node, BinOpNode):
        return _has_quant(node.left) or _has_quant(node.right)
    return False


def is_meta_implication(fol: str) -> bool:
    """Detect top-level implication connecting two quantified sub-formulas: Q(...) -> Q(...)."""
    toks, err = tokenize(fol.strip())
    if err or not toks:
        return False
    try:
        ast = FOLParser(toks).parse()
    except Exception:
        return False
    return isinstance(ast, BinOpNode) and ast.op == "→" and _has_quant(ast.left) and _has_quant(ast.right)
STOPWORDS = {
    "the", "and", "that", "for", "with", "are", "who", "have", "has", "not",
    "all", "they", "their", "them", "this", "from", "will", "can", "then",
    "student", "students", "course", "courses", "does", "there", "exists",
    "least", "one", "more", "than", "any", "must", "may", "also", "been",
}


def load_raw_data_with_json_fix(path: Path) -> Tuple[List[dict], List[str]]:
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    fix_log: List[str] = []
    try:
        return json.loads(raw_text), fix_log
    except json.JSONDecodeError:
        lines = raw_text.splitlines()
        fixed_lines = list(lines)
        for idx, line in enumerate(fixed_lines):
            m = re.match(r"^(\s*\d+,)[a-zA-Z]+(\s*)$", line)
            if m:
                fix_log.append(f"Line {idx + 1}: replaced {line.strip()!r} -> {(m.group(1) + m.group(2)).strip()!r}")
                fixed_lines[idx] = m.group(1) + m.group(2)
        return json.loads("\n".join(fixed_lines)), fix_log


def normalize_nl_for_dedup(nl: str) -> str:
    return re.sub(r"\s+", " ", nl.strip().lower())


def build_near_duplicate_clusters(records: List[dict], jaccard_thresh: float = 0.30) -> Dict[int, int]:
    """Union-find clustering of records sharing Jaccard >= jaccard_thresh on premises-NL."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    nl_sets = [set(normalize_nl_for_dedup(s) for s in r.get("premises-NL", [])) for r in records]
    for i in range(n):
        if not nl_sets[i]:
            continue
        for j in range(i + 1, n):
            if not nl_sets[j]:
                continue
            inter = len(nl_sets[i] & nl_sets[j])
            if inter == 0:
                continue
            union_sz = len(nl_sets[i] | nl_sets[j])
            if inter / union_sz >= jaccard_thresh:
                union(i, j)

    return {i: find(i) for i in range(n)}


def audit_record(rec_id: int, rec: dict) -> dict:
    nls = rec.get("premises-NL", [])
    fols = rec.get("premises-FOL", [])
    issues: List[str] = []

    if "premises-FOL" not in rec or len(fols) == 0:
        issues.append("missing_fol")
    elif len(nls) != len(fols):
        issues.append("misaligned_nl_fol")

    if len(nls) < 4:
        issues.append("too_few_premises")
    if len(nls) > 15:
        issues.append("too_many_premises")

    if any(NL_FOL_LEAK_RE.search(nl) for nl in nls):
        issues.append("nl_has_fol_symbols")
    if any(VIET_CHAR_RE.search(nl) for nl in nls):
        issues.append("nl_has_vietnamese")
    if any(ANAPHORA_RE.search(nl) for nl in nls):
        issues.append("cross_premise_anaphora")
    if any(NOT_NEC_RE.search(nl) for nl in nls):
        issues.append("semantic_negation_error")
    if any(HEAVY_MATH_RE.search(f) for f in fols):
        issues.append("non_fol_algebra")
    if any(is_meta_implication(f) for f in fols):
        issues.append("meta_implication")

    analyses: List[FOLAnalysis] = []
    canonical_fols: List[str] = []
    parse_errors = 0
    unbound_count = 0
    pred_arities: Dict[str, Set[int]] = defaultdict(set)
    pred_names: List[str] = []

    # Feature flags
    has_cmp = False
    has_arith = False
    has_multi_arity = False
    has_nested_quant = False
    has_ground = False
    has_quant = False
    has_forall = False
    has_exists = False
    has_not = False
    has_and = False
    has_or = False
    has_implies = False
    has_iff = False
    has_xor = False
    has_exists_implies_top = False

    for j, f in enumerate(fols):
        a = parse_and_canonicalize(f)
        analyses.append(a)
        if not a.valid:
            parse_errors += 1
            canonical_fols.append(f)
            continue
        canonical_fols.append(a.canonical or f)
        if a.unbound_vars:
            unbound_count += 1
        for pname, arity in a.predicates:
            pred_arities[pname].add(arity)
            pred_names.append(pname)
        if a.has_cmp:
            has_cmp = True
        if a.has_arith:
            has_arith = True
        if a.max_arity >= 2:
            has_multi_arity = True
        if a.max_quant_depth >= 2:
            has_nested_quant = True
        if a.quantifier_count == 0 and a.predicates:
            has_ground = True
        if a.quantifier_count > 0:
            has_quant = True
        has_forall = has_forall or a.has_forall
        has_exists = has_exists or a.has_exists
        has_not = has_not or a.has_not
        has_and = has_and or a.has_and
        has_or = has_or or a.has_or
        has_implies = has_implies or a.has_implies
        has_iff = has_iff or a.has_iff
        has_xor = has_xor or a.has_xor

        # Detect suspicious pattern: ∃x (P(x) → Q(x)) inside single existential
        if a.canonical and re.match(r"^∃[a-zA-Z0-9_]+\s*\([^)]*→", a.canonical):
            has_exists_implies_top = True

    if parse_errors > 0:
        issues.append(f"parse_errors({parse_errors})")
    if unbound_count > 0:
        issues.append(f"unbound_vars({unbound_count})")
    arity_mismatches = {p: sorted(list(ars)) for p, ars in pred_arities.items() if len(ars) > 1}
    if arity_mismatches:
        issues.append("arity_mismatch")

    avg_pred_len = sum(len(p) for p in pred_names) / len(pred_names) if pred_names else 0.0
    if avg_pred_len < 5.0:
        issues.append("abbreviated_predicates")

    if not has_quant:
        issues.append("no_quantifiers")

    # Classify primary structural complexity stratum
    if has_cmp or has_arith:
        stratum = "math_comparison"
    elif has_multi_arity or has_nested_quant:
        stratum = "multi_arity_nested"
    elif has_ground and has_quant:
        stratum = "ground_and_rules"
    elif has_or or has_iff or has_xor or (has_forall and has_exists and has_and and has_not):
        stratum = "rich_connectives"
    else:
        stratum = "standard_fol"

    # Richness score (for ranking within each stratum)
    connective_diversity = sum([has_forall, has_exists, has_not, has_and, has_or, has_implies, has_iff, has_xor])
    richness_score = (
        connective_diversity * 2.0
        + (3.0 if has_multi_arity else 0.0)
        + (3.0 if has_nested_quant else 0.0)
        + (2.5 if has_ground and has_quant else 0.0)
        + (2.5 if has_cmp else 0.0)
        + (1.5 if has_or or has_iff else 0.0)
        + min(len(nls), 15) * 0.25
        + min(avg_pred_len, 20.0) * 0.1
        - (2.0 if has_exists_implies_top else 0.0)
    )

    # Extract domain keywords for lexical diversity
    vocab = set()
    for nl in nls:
        for w in WORD_RE.findall(nl.lower()):
            if w not in STOPWORDS:
                vocab.add(w)

    # 4-axis diversity attributes
    num_p = len(nls)
    premise_bin = "short(4-7)" if num_p <= 7 else ("med(8-12)" if num_p <= 12 else "long(13+)")

    ans_list = [str(x).strip() for x in rec.get("answers", [])]
    has_mcq = any(x in {"A", "B", "C", "D", "E"} for x in ans_list)
    has_yn = any(x in {"Yes", "No", "Uncertain", "Unknown"} for x in ans_list)
    task_type = "MCQ+YN" if (has_mcq and has_yn) else ("MCQ_only" if has_mcq else ("YN_only" if has_yn else "Other"))

    avg_nl_words = sum(len(s.split()) for s in nls) / max(1, num_p)
    avg_fol_chars = sum(len(s) for s in canonical_fols) / max(1, len(canonical_fols))
    length_bin = "short(<11w)" if avg_nl_words < 11.0 else ("med(11-15w)" if avg_nl_words <= 15.0 else "long(>15w)")

    return {
        "record_id": rec_id,
        "num_nl": num_p,
        "num_fol": len(fols),
        "issues": issues,
        "is_clean_dev_candidate": len(issues) == 0,
        "stratum": stratum,
        "premise_bin": premise_bin,
        "task_type": task_type,
        "length_bin": length_bin,
        "avg_nl_words": round(avg_nl_words, 2),
        "avg_fol_chars": round(avg_fol_chars, 1),
        "richness_score": round(richness_score, 3),
        "avg_pred_len": round(avg_pred_len, 2),
        "features": {
            "has_cmp": has_cmp,
            "has_arith": has_arith,
            "has_multi_arity": has_multi_arity,
            "has_nested_quant": has_nested_quant,
            "has_ground": has_ground,
            "has_forall": has_forall,
            "has_exists": has_exists,
            "has_not": has_not,
            "has_and": has_and,
            "has_or": has_or,
            "has_implies": has_implies,
            "has_iff": has_iff,
            "has_xor": has_xor,
        },
        "canonical_fols": canonical_fols,
        "vocab": vocab,
    }


def select_4axis_balanced(
    candidates: List[dict],
    target_total: int,
    axis_targets: Dict[str, Dict[str, int]],
    axis_weights: Dict[str, float],
) -> List[dict]:
    """
    Greedy multi-axis balanced selection with MMR lexical diversity.
    Jointly optimizes marginal targets across:
      1. premise_bin (Số tiền đề)
      2. task_type   (Tác vụ)
      3. stratum     (Pattern / cấu trúc FOL)
      4. length_bin  (Độ dài câu NL)
    """
    remaining = list(candidates)
    picked: List[dict] = []
    seen_vocabs: List[Set[str]] = []
    counts: Dict[str, Counter] = {axis: Counter() for axis in axis_targets}

    while remaining and len(picked) < target_total:
        best_idx = 0
        best_score = -1e9

        for idx, cand in enumerate(remaining):
            axis_score = 0.0
            for axis, targets in axis_targets.items():
                val = cand[axis]
                tgt = targets.get(val, 0)
                cur = counts[axis][val]
                w = axis_weights[axis]
                if cur < tgt:
                    # Reward proportional to remaining relative deficit
                    deficit_ratio = (tgt - cur) / max(1, tgt)
                    axis_score += w * (1.0 + deficit_ratio)
                else:
                    # Penalize overshooting target quota
                    overshoot = cur - tgt + 1
                    axis_score -= w * 1.5 * overshoot

            # Lexical novelty penalty (MMR-style topic diversity)
            v = cand["vocab"]
            if seen_vocabs and v:
                max_sim = max(len(v & sv) / max(1, len(v | sv)) for sv in seen_vocabs)
            else:
                max_sim = 0.0

            total_score = axis_score + 0.15 * cand["richness_score"] - 4.0 * max_sim
            if total_score > best_score:
                best_score = total_score
                best_idx = idx

        chosen = remaining.pop(best_idx)
        picked.append(chosen)
        seen_vocabs.append(chosen["vocab"])
        for axis in axis_targets:
            counts[axis][chosen[axis]] += 1

    return picked


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records, json_fixes = load_raw_data_with_json_fix(RAW_DATA_PATH)
    clusters = build_near_duplicate_clusters(records, jaccard_thresh=0.30)

    audits = [audit_record(i, r) for i, r in enumerate(records)]

    # Deduplicate clean candidates by cluster (keep best richness_score per cluster)
    cluster_best_clean: Dict[int, dict] = {}
    for a in audits:
        if not a["is_clean_dev_candidate"]:
            continue
        cid = clusters[a["record_id"]]
        if cid not in cluster_best_clean or a["richness_score"] > cluster_best_clean[cid]["richness_score"]:
            cluster_best_clean[cid] = a

    dedup_clean = list(cluster_best_clean.values())
    by_stratum: Dict[str, List[dict]] = defaultdict(list)
    for a in dedup_clean:
        by_stratum[a["stratum"]].append(a)

    print(f"Total raw records: {len(records)}")
    print(f"Total clean candidates (before cluster dedup): {sum(1 for a in audits if a['is_clean_dev_candidate'])}")
    print(f"Total clean candidates (after cluster dedup): {len(dedup_clean)}")
    print("Clean candidates by stratum:")
    for st in ["math_comparison", "multi_arity_nested", "ground_and_rules", "rich_connectives", "standard_fol"]:
        print(f"  {st:22s}: {len(by_stratum[st])}")

    # Joint 4-axis balanced target quotas totaling 100 records:
    # 1. Số tiền đề (premise_bin)
    # 2. Tác vụ (task_type)
    # 3. Pattern / cấu trúc FOL (stratum)
    # 4. Độ dài câu NL (length_bin)
    TARGET_TOTAL = 100
    axis_targets = {
        "premise_bin": {
            "short(4-7)": 34,
            "med(8-12)": 34,
            "long(13+)": 32,
        },
        "task_type": {
            "MCQ+YN": 35,
            "YN_only": 65,
        },
        "stratum": {
            "math_comparison": 12,
            "multi_arity_nested": 22,
            "ground_and_rules": 18,
            "rich_connectives": 13,
            "standard_fol": 35,
        },
        "length_bin": {
            "short(<11w)": 32,
            "med(11-15w)": 38,
            "long(>15w)": 30,
        },
    }
    axis_weights = {
        "stratum": 3.5,
        "premise_bin": 2.5,
        "length_bin": 2.5,
        "task_type": 2.5,
    }

    selected = select_4axis_balanced(
        dedup_clean,
        target_total=TARGET_TOTAL,
        axis_targets=axis_targets,
        axis_weights=axis_weights,
    )

    selected.sort(key=lambda x: x["record_id"])
    dev_ids = {s["record_id"] for s in selected}
    dev_clusters = {clusters[i] for i in dev_ids}

    # Build dev_100 outputs & leak-free train_pool (clean original schema, no extra metadata)
    dev_records_out = []
    dev_pairs_out = []
    for s in selected:
        rid = s["record_id"]
        orig = records[rid]
        rec_copy = {
            "idx": orig.get("idx", []),
            "premises-FOL": s["canonical_fols"],
            "premises-NL": orig["premises-NL"],
            "questions": orig.get("questions", []),
            "answers": orig.get("answers", []),
            "explanation": orig.get("explanation", []),
        }
        dev_records_out.append(rec_copy)
        for nl, fol_c in zip(orig["premises-NL"], s["canonical_fols"]):
            dev_pairs_out.append({
                "nl": nl,
                "fol": fol_c,
            })

    # Train pool: exclude dev_ids AND any record in the same near-duplicate cluster as dev_100
    excluded_leakage_ids = []
    train_pool_out = []
    train_pool_clean_cnt = 0
    for i, orig in enumerate(records):
        if i in dev_ids:
            continue
        if clusters[i] in dev_clusters:
            excluded_leakage_ids.append(i)
            continue
        a = audits[i]
        if a["is_clean_dev_candidate"]:
            train_pool_clean_cnt += 1
        train_pool_out.append({
            "idx": orig.get("idx", []),
            "premises-FOL": a["canonical_fols"] if orig.get("premises-FOL") else [],
            "premises-NL": orig.get("premises-NL", []),
            "questions": orig.get("questions", []),
            "answers": orig.get("answers", []),
            "explanation": orig.get("explanation", []),
        })

    # Save outputs
    dev_nl_fol_only = [
        {"premises-FOL": r["premises-FOL"], "premises-NL": r["premises-NL"]}
        for r in dev_records_out
    ]
    train_nl_fol_only = [
        {"premises-FOL": r["premises-FOL"], "premises-NL": r["premises-NL"]}
        for r in train_pool_out
    ]

    (OUT_DIR / "dev_100_nl_fol.json").write_text(
        json.dumps(dev_nl_fol_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "train_pool_nl_fol.json").write_text(
        json.dumps(train_nl_fol_only, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "dev_100_records.json").write_text(
        json.dumps(dev_records_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (OUT_DIR / "dev_100_pairs.jsonl").open("w", encoding="utf-8") as f:
        for row in dev_pairs_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (OUT_DIR / "train_pool_records.json").write_text(
        json.dumps(train_pool_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Summarize stats for audit report
    dev_stratum_counts = Counter(s["stratum"] for s in selected)
    dev_premise_counts = Counter(s["premise_bin"] for s in selected)
    dev_task_counts = Counter(s["task_type"] for s in selected)
    dev_length_counts = Counter(s["length_bin"] for s in selected)
    dev_feature_counts = Counter()
    for s in selected:
        for fk, fv in s["features"].items():
            if fv:
                dev_feature_counts[fk] += 1

    issue_counts = Counter()
    for a in audits:
        for iss in a["issues"]:
            base = iss.split("(")[0]
            issue_counts[base] += 1

    # Verify SVR = 100% on dev_100_pairs
    dev_svr_ok = sum(1 for row in dev_pairs_out if parse_and_canonicalize(row["fol"]).valid)

    report = {
        "raw_file": str(RAW_DATA_PATH),
        "json_syntax_fixes": json_fixes,
        "total_raw_records": len(records),
        "total_clean_candidates_before_dedup": sum(1 for a in audits if a["is_clean_dev_candidate"]),
        "total_clean_candidates_after_dedup": len(dedup_clean),
        "issue_counts_across_all_records": dict(issue_counts.most_common()),
        "dev_100": {
            "num_records": len(dev_records_out),
            "num_nl_fol_pairs": len(dev_pairs_out),
            "canonical_svr_valid": dev_svr_ok,
            "canonical_svr_rate": round(dev_svr_ok / max(1, len(dev_pairs_out)), 4),
            "premise_bin_distribution": dict(dev_premise_counts),
            "task_type_distribution": dict(dev_task_counts),
            "stratum_distribution": dict(dev_stratum_counts),
            "length_bin_distribution": dict(dev_length_counts),
            "feature_coverage_records": dict(dev_feature_counts),
            "record_ids": [s["record_id"] for s in selected],
        },
        "train_pool": {
            "num_records": len(train_pool_out),
            "clean_records": train_pool_clean_cnt,
            "noisy_records": len(train_pool_out) - train_pool_clean_cnt,
            "excluded_near_duplicates_of_dev": excluded_leakage_ids,
        },
    }
    (OUT_DIR / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Also write human-readable markdown audit log
    md_lines = [
        "# Nhật ký Audit & Chuẩn hóa Dữ liệu (NL-to-FOL)",
        "",
        f"- **Nguồn dữ liệu gốc:** `data/Logic_Based_Educational_Queries.json` ({len(records)} records)",
        f"- **Quy ước FOL chuẩn (Option A - Unicode FOLIO/MALLS):** `∀x (...)`, `∃x (...)`, `¬`, `∧`, `∨`, `→`, `↔`, `⊕` + giữ toán tử so sánh/số học (`≥`, `≤`, `<`, `>`, `=`, `≠`, `+`, `-`, `*`, `/`).",
        f"- **Lỗi JSON gốc đã xử lý (in-memory, giữ nguyên file gốc):** {'; '.join(json_fixes) if json_fixes else 'Không có'}",
        "",
        "## 1. Thống kê lỗi trên toàn bộ 411 records",
        "",
        "| Loại vấn đề | Số records bị ảnh hưởng |",
        "| :--- | ---: |",
    ]
    for k, v in issue_counts.most_common():
        md_lines.append(f"| `{k}` | {v} |")

    md_lines += [
        "",
        "## 2. Kết quả chọn tập `dev_100` (100 records sạch & đa dạng 4 chiều)",
        "",
        f"- **Số records:** {len(dev_records_out)}",
        f"- **Tổng số cặp `(NL, FOL)`:** {len(dev_pairs_out)}",
        f"- **Tỷ lệ hợp lệ cú pháp (SVR) sau chuẩn hóa:** {dev_svr_ok}/{len(dev_pairs_out)} (**{dev_svr_ok/max(1,len(dev_pairs_out))*100:.2f}%**)",
        f"- **Đảm bảo chống rò rỉ dữ liệu (Zero Leakage):** Đã loại {len(excluded_leakage_ids)} record trùng/gần trùng (Jaccard ≥ 0.30) với `dev_100` khỏi `train_pool` (record IDs: {excluded_leakage_ids}).",
        "",
        "### Chiều 1 — Số tiền đề / record (`premise_bin`)",
        "",
        "| Nhóm số tiền đề | Số records |",
        "| :--- | ---: |",
        f"| `short(4-7)` | {dev_premise_counts.get('short(4-7)', 0)} |",
        f"| `med(8-12)` | {dev_premise_counts.get('med(8-12)', 0)} |",
        f"| `long(13+)` | {dev_premise_counts.get('long(13+)', 0)} |",
        "",
        "### Chiều 2 — Tác vụ (`task_type`)",
        "",
        "| Loại tác vụ | Số records |",
        "| :--- | ---: |",
        f"| `MCQ+YN` (Trắc nghiệm + Yes/No/Uncertain) | {dev_task_counts.get('MCQ+YN', 0)} |",
        f"| `YN_only` (Yes/No/Uncertain) | {dev_task_counts.get('YN_only', 0)} |",
        "",
        "### Chiều 3 — Pattern / Cấu trúc FOL (`stratum`)",
        "",
        "| Tầng cấu trúc (Pattern) | Số records | Mô tả |",
        "| :--- | ---: | :--- |",
        f"| `math_comparison` | {dev_stratum_counts.get('math_comparison', 0)} | Chứa toán tử so sánh/số học (`≥`, `≤`, `<`, `>`, `=`, `≠`) |",
        f"| `multi_arity_nested` | {dev_stratum_counts.get('multi_arity_nested', 0)} | Predicate đa ngôi `P(x, y)` và/hoặc lượng từ lồng nhau `∀x ∀y`, `∀x ∃y` |",
        f"| `ground_and_rules` | {dev_stratum_counts.get('ground_and_rules', 0)} | Kết hợp luật lượng từ (`∀`/`∃`) với sự kiện cụ thể (`P(Sophia)`) |",
        f"| `rich_connectives` | {dev_stratum_counts.get('rich_connectives', 0)} | Phủ rộng các toán tử `∨`, `↔`, `¬`, `∧`, kết hợp cả `∀` và `∃` |",
        f"| `standard_fol` | {dev_stratum_counts.get('standard_fol', 0)} | Luật suy diễn lượng từ chuẩn với predicate mô tả rõ nghĩa |",
        "",
        "### Chiều 4 — Độ dài câu NL trung bình (`length_bin`)",
        "",
        "| Nhóm độ dài | Số records |",
        "| :--- | ---: |",
        f"| `short(<11w)` | {dev_length_counts.get('short(<11w)', 0)} |",
        f"| `med(11-15w)` | {dev_length_counts.get('med(11-15w)', 0)} |",
        f"| `long(>15w)` | {dev_length_counts.get('long(>15w)', 0)} |",
        "",
        "### Độ phủ đặc trưng logic trong `dev_100`",
        "",
        "| Đặc trưng | Số records có mặt |",
        "| :--- | ---: |",
    ]
    for fk, fv in sorted(dev_feature_counts.items()):
        md_lines.append(f"| `{fk}` | {fv} |")

    md_lines += [
        "",
        "## 3. Tập `train_pool` còn lại (phục vụ bước làm sạch & tăng cường dữ liệu)",
        "",
        f"- **Tổng số records:** {len(train_pool_out)}",
        f"- **Records sạch sẵn:** {report['train_pool']['clean_records']}",
        f"- **Records cần làm sạch/sửa chữa trước khi train:** {report['train_pool']['noisy_records']}",
    ]
    (OUT_DIR / "audit_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== DEV_100 4-AXIS BALANCED SUMMARY ===")
    print(f"Selected records: {len(dev_records_out)}, Total NL-FOL pairs: {len(dev_pairs_out)}, SVR: {dev_svr_ok}/{len(dev_pairs_out)}")
    print("  1. Premise count:", dict(dev_premise_counts))
    print("  2. Task type    :", dict(dev_task_counts))
    print("  3. Pattern      :", dict(dev_stratum_counts))
    print("  4. NL length    :", dict(dev_length_counts))
    print("  Feature coverage:", dict(dev_feature_counts))
    print(f"Train pool: {len(train_pool_out)} records (clean={report['train_pool']['clean_records']}, noisy={report['train_pool']['noisy_records']}, excluded_dups={len(excluded_leakage_ids)})")


if __name__ == "__main__":
    main()
