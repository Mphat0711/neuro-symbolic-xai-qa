"""
Generate publication-ready EDA & Data Filtering Visualizations for DS310.R11 NL-to-FOL.

Outputs saved to: reports/figures/
  1. fig1_raw_data_quality_issues.png
  2. fig2_train_pool_filtering_tiers.png
  3. fig3_dev100_4axis_diversity.png
  4. fig4_distributions_and_fol_operators.png
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data.prepare_dev_100 import (
    RAW_DATA_PATH,
    audit_record,
    build_near_duplicate_clusters,
    load_raw_data_with_json_fix,
)

PROJECT_ROOT = Path(r"d:\DS310\Project")
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

# Clean modern academic styling
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.edgecolor": "#CCCCCC",
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})


def classify_train_tier(issues: list[str]) -> str:
    """Classify each train_pool record into actionable filtering/repair tiers."""
    base = {iss.split("(")[0] for iss in issues}
    if not base:
        return "Tier 1: Clean (Ready for Train)"
    severe = {"missing_fol", "misaligned_nl_fol", "nl_has_fol_symbols", "arity_mismatch", "nl_has_vietnamese"}
    if base & severe:
        return "Tier 4: Drop / Manual Fix (Severe)"
    if base <= {"unbound_vars", "parse_errors", "too_few_premises", "no_quantifiers"}:
        return "Tier 2: Rule-Repairable (Syntax/Quantifier)"
    if "abbreviated_predicates" in base:
        return "Tier 3: LLM-Rewriteable (Abbrev Predicates)"
    return "Tier 4: Drop / Manual Fix (Severe)"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    records, _ = load_raw_data_with_json_fix(RAW_DATA_PATH)
    clusters = build_near_duplicate_clusters(records, jaccard_thresh=0.30)
    audits = [audit_record(i, r) for i, r in enumerate(records)]
    report = json.loads((PROCESSED_DIR / "audit_report.json").read_text(encoding="utf-8"))

    dev_ids = set(report["dev_100"]["record_ids"])
    excluded_ids = set(report["train_pool"]["excluded_near_duplicates_of_dev"])

    # Clean deduplicated pool (203)
    cbest = {}
    for a in audits:
        if a["is_clean_dev_candidate"]:
            cid = clusters[a["record_id"]]
            if cid not in cbest or a["richness_score"] > cbest[cid]["richness_score"]:
                cbest[cid] = a
    clean_pool = list(cbest.values())
    dev_audits = [a for a in audits if a["record_id"] in dev_ids]
    train_audits = [a for a in audits if a["record_id"] not in dev_ids and a["record_id"] not in excluded_ids]

    # ------------------------------------------------------------------
    # FIG 1: Raw Data Quality Issues (411 records) -> Train Filter Criteria
    # ------------------------------------------------------------------
    issue_counts = Counter()
    for a in audits:
        for iss in a["issues"]:
            issue_counts[iss.split("(")[0]] += 1

    label_map = {
        "abbreviated_predicates": "Abbreviated Predicates\n(e.g. WT(x), O(x))",
        "unbound_vars": "Unbound Variables\n(Missing ∀x/∃x)",
        "parse_errors": "FOL Syntax / Parse Errors\n(Parens, encoding, quotes)",
        "misaligned_nl_fol": "Misaligned NL-FOL Count",
        "no_quantifiers": "No Quantifiers\n(Propositional only)",
        "too_few_premises": "Too Few Premises (<4)",
        "nl_has_fol_symbols": "FOL Symbols Leaked in NL",
        "arity_mismatch": "Predicate Arity Mismatch",
        "nl_has_vietnamese": "Vietnamese Chars / Typos in NL",
        "missing_fol": "Missing premises-FOL Key",
    }
    severity_color = {
        "abbreviated_predicates": "#F59E0B",  # Amber: LLM rewrite
        "unbound_vars": "#3B82F6",            # Blue: Rule repairable
        "parse_errors": "#3B82F6",
        "no_quantifiers": "#3B82F6",
        "too_few_premises": "#6B7280",        # Gray: Minor filter
        "misaligned_nl_fol": "#EF4444",       # Red: Hard drop
        "nl_has_fol_symbols": "#EF4444",
        "arity_mismatch": "#EF4444",
        "nl_has_vietnamese": "#EF4444",
        "missing_fol": "#EF4444",
    }

    items = issue_counts.most_common()
    labels = [label_map.get(k, k) for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = [severity_color.get(k, "#6B7280") for k, _ in items][::-1]

    fig, ax = plt.subplots(figsize=(10, 5.8))
    bars = ax.barh(labels, vals, color=colors, edgecolor="white", height=0.68)
    for bar, v in zip(bars, vals):
        ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v} ({v/len(records)*100:.1f}%)",
                va="center", fontsize=9, fontweight="bold", color="#222222")
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("Number of Affected Records (out of 411 raw records)")
    ax.set_title("EDA: Data Quality Issues & Filtering Criteria on Logic_Based_Educational_Queries.json")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#EF4444", label="Hard Drop (Severe Noise / Misalignment)"),
        Patch(facecolor="#F59E0B", label="LLM-Rewriteable (Abbreviated Predicates)"),
        Patch(facecolor="#3B82F6", label="Rule-Repairable (Syntax / Missing Quantifier)"),
        Patch(facecolor="#6B7280", label="Length / Density Filter"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_raw_data_quality_issues.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 2: Dataset Split & Train Pool Filtering Tiers
    # ------------------------------------------------------------------
    tier_counts = Counter(classify_train_tier(a["issues"]) for a in train_audits)
    tier_order = [
        "Tier 1: Clean (Ready for Train)",
        "Tier 2: Rule-Repairable (Syntax/Quantifier)",
        "Tier 3: LLM-Rewriteable (Abbrev Predicates)",
        "Tier 4: Drop / Manual Fix (Severe)",
    ]
    tier_colors = ["#10B981", "#3B82F6", "#F59E0B", "#EF4444"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.35]})

    # Left: Overall 411 split
    split_labels = ["dev_100\n(Clean & Diverse)", "train_pool\n(Leak-Free)", "Excluded\n(Near-Dup of dev)"]
    split_vals = [len(dev_audits), len(train_audits), len(excluded_ids)]
    split_cols = ["#6366F1", "#10B981", "#9CA3AF"]
    b1 = ax1.bar(split_labels, split_vals, color=split_cols, width=0.55, edgecolor="white")
    for bar, v in zip(b1, split_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 6, f"{v}\n({v/411*100:.1f}%)",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0, 355)
    ax1.set_ylabel("Number of Records")
    ax1.set_title("A. Overall Split (411 Raw Records)")

    # Right: Train Pool Actionable Filtering Tiers (301 records)
    t_vals = [tier_counts[t] for t in tier_order]
    t_short = [t.replace(" (", "\n(") for t in tier_order]
    b2 = ax2.barh(t_short[::-1], t_vals[::-1], color=tier_colors[::-1], height=0.58, edgecolor="white")
    for bar, v in zip(b2, t_vals[::-1]):
        ax2.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v} ({v/len(train_audits)*100:.1f}%)",
                 va="center", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, max(t_vals) * 1.28)
    ax2.set_xlabel("Number of Records (out of 301 train_pool records)")
    ax2.set_title("B. Actionable Filtering & Repair Tiers for train_pool")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_train_pool_filtering_tiers.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 3: 4-Axis Diversity Comparison (Clean Pool 203 vs dev_100)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    axes_specs = [
        ("premise_bin", ["short(4-7)", "med(8-12)", "long(13+)"], "1. Number of Premises / Record"),
        ("task_type", ["MCQ+YN", "YN_only"], "2. Task / Question Type"),
        ("stratum", ["math_comparison", "multi_arity_nested", "ground_and_rules", "rich_connectives", "standard_fol"], "3. FOL Structural Pattern"),
        ("length_bin", ["short(<11w)", "med(11-15w)", "long(>15w)"], "4. Average NL Sentence Length"),
    ]

    for ax, (key, cats, title) in zip(axes.flat, axes_specs):
        pool_c = Counter(a[key] for a in clean_pool)
        dev_c = Counter(a[key] for a in dev_audits)
        pool_pct = [pool_c[c] / len(clean_pool) * 100 for c in cats]
        dev_pct = [dev_c[c] / len(dev_audits) * 100 for c in cats]

        x = np.arange(len(cats))
        w = 0.36
        r1 = ax.bar(x - w / 2, pool_pct, w, label="Clean Pool (n=203)", color="#94A3B8", edgecolor="white")
        r2 = ax.bar(x + w / 2, dev_pct, w, label="Selected dev_100 (n=100)", color="#4F46E5", edgecolor="white")

        for bar, pct in zip(r1, pool_pct):
            ax.text(bar.get_x() + bar.get_width() / 2, pct + 1.2, f"{pct:.0f}%", ha="center", fontsize=8, color="#475569")
        for bar, pct in zip(r2, dev_pct):
            ax.text(bar.get_x() + bar.get_width() / 2, pct + 1.2, f"{pct:.0f}%", ha="center", fontsize=8.5, fontweight="bold", color="#312E81")

        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8.5)
        ax.set_ylim(0, max(max(pool_pct), max(dev_pct)) * 1.25)
        ax.set_ylabel("Share of Records (%)")
        ax.set_title(title)

    handles, labels_leg = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.945), frameon=True, facecolor="white", fontsize=9.5)
    fig.suptitle("4-Axis Diversity Balance: Clean Pool (203) vs. Selected dev_100 (100)", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    plt.savefig(FIG_DIR / "fig3_dev100_4axis_diversity.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------
    # FIG 4: Premise Count, NL Length Distributions & FOL Operator Coverage
    # ------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.5))

    raw_pcounts = [len(r.get("premises-NL", [])) for r in records]
    dev_pcounts = [len(records[a["record_id"]]["premises-NL"]) for a in dev_audits]
    bins_p = np.arange(0, 32, 2)
    ax1.hist(raw_pcounts, bins=bins_p, alpha=0.45, color="#94A3B8", label="Raw (n=411)", density=True)
    ax1.hist(dev_pcounts, bins=bins_p, alpha=0.75, color="#4F46E5", label="dev_100 (n=100)", density=True)
    ax1.set_xlabel("Premises per Record")
    ax1.set_ylabel("Density")
    ax1.set_title("A. Premise Count Distribution")
    ax1.legend(fontsize=8)

    raw_wlen = [len(nl.split()) for r in records for nl in r.get("premises-NL", [])]
    dev_wlen = [len(nl.split()) for a in dev_audits for nl in records[a["record_id"]]["premises-NL"]]
    bins_w = np.arange(2, 36, 2)
    ax2.hist(raw_wlen, bins=bins_w, alpha=0.45, color="#94A3B8", label="Raw (4,438 sent)", density=True)
    ax2.hist(dev_wlen, bins=bins_w, alpha=0.75, color="#10B981", label="dev_100 (1,063 sent)", density=True)
    ax2.set_xlabel("Words per NL Premise")
    ax2.set_ylabel("Density")
    ax2.set_title("B. NL Sentence Length Distribution")
    ax2.legend(fontsize=8)

    feat_map = {
        "has_forall": "∀ (ForAll)",
        "has_implies": "→ (Implies)",
        "has_not": "¬ (Not)",
        "has_exists": "∃ (Exists)",
        "has_and": "∧ (And)",
        "has_ground": "Ground Fact",
        "has_nested_quant": "Nested Quant.",
        "has_multi_arity": "Arity ≥ 2",
        "has_or": "∨ (Or)",
        "has_cmp": "Comparison",
        "has_arith": "Arithmetic",
        "has_iff": "↔ (Iff)",
    }
    fc = Counter()
    for a in dev_audits:
        for k, v in a["features"].items():
            if v and k in feat_map:
                fc[k] += 1
    f_items = sorted(fc.items(), key=lambda x: x[1])
    ax3.barh([feat_map[k] for k, _ in f_items], [v for _, v in f_items], color="#6366F1", height=0.68)
    for i, (_, v) in enumerate(f_items):
        ax3.text(v + 1.5, i, str(v), va="center", fontsize=8.5, fontweight="bold")
    ax3.set_xlim(0, 115)
    ax3.set_xlabel("Records Containing Feature (out of 100)")
    ax3.set_title("C. FOL Feature Coverage in dev_100")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_distributions_and_fol_operators.png", dpi=200)
    plt.close(fig)

    # Print exact train tier numbers for the report
    print("Generated 4 figures in:", FIG_DIR)
    print("Train pool tier breakdown (301 records):")
    for t in tier_order:
        print(f"  {t:45s}: {tier_counts[t]:3d} ({tier_counts[t]/len(train_audits)*100:.1f}%)")


if __name__ == "__main__":
    main()
