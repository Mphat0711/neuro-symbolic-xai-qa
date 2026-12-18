"""
Generate publication-ready tables (.csv, .md, .tex) and figures (.png)
from JSON experiment logs in `logs/{baseline,premise_selection,explanation}/`.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd


def _save_table(df: pd.DataFrame, out_dir: Path, name: str, caption: str, label: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    (out_dir / f"{name}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    tex = df.to_latex(index=False, escape=True, caption=caption, label=label, float_format="%.2f")
    (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")


def report_baseline_errors(logs_dir: Path, tables_dir: Path, figures_dir: Path) -> None:
    files = sorted(logs_dir.glob("exact_eval_round*.json"))
    if not files:
        return

    rows: List[Dict[str, Any]] = []
    err_rows: List[Dict[str, Any]] = []

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        s = data["summary"]
        rname = fp.stem.replace("exact_eval_", "").replace("_UIT-DSDeTem", "")
        rows.append({
            "Round": rname,
            "Completed": s.get("completed", 0),
            "Sample_Score_Avg": s.get("sample_score_avg", 0.0),
            "P1_Acc": s.get("p1_score", 0.0),
            "P2_Premise_F1": s.get("p2_score", 0.0),
            "Total_Points": s.get("total_points", 0.0),
        })
        t1_statuses = Counter(
            item["status"] for item in data["logs"] if item.get("type") == "type1"
        )
        for st, cnt in sorted(t1_statuses.items()):
            err_rows.append({"Round": rname, "Status": st, "Count": cnt})

    df_sum = pd.DataFrame(rows)
    _save_table(df_sum, tables_dir, "baseline_summary", "Ket qua baseline cuoc thi EXACT 2026", "tab:baseline")

    df_err = pd.DataFrame(err_rows)
    _save_table(df_err, tables_dir, "baseline_type1_errors", "Phan bo trang thai loi Type 1", "tab:baseline_err")

    if not df_err.empty:
        piv = df_err.pivot(index="Status", columns="Round", values="Count").fillna(0)
        ax = piv.plot(kind="bar", figsize=(8, 4.5), rot=20)
        ax.set_title("Type 1 Status Breakdown (Baseline EXACT Logs)")
        ax.set_ylabel("Number of Queries")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        figures_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(figures_dir / "baseline_type1_status.png", dpi=200)
        plt.close()


def report_premise_selection(logs_dir: Path, tables_dir: Path, figures_dir: Path) -> None:
    files = sorted(list(logs_dir.glob("*_summary.json")) + list(logs_dir.glob("*/summary.json")))
    if not files:
        return

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            continue
        df = pd.DataFrame(data)
        stem = fp.parent.name if fp.name == "summary.json" else fp.stem.replace("_summary", "")
        _save_table(
            df,
            tables_dir,
            f"premise_{stem}",
            f"So sanh phuong phap Premise Selection ({stem})",
            f"tab:prem_{stem}",
        )

        metric_cols = [c for c in ["answer_acc", "premise_precision", "premise_recall", "premise_f1", "exact_star"] if c in df.columns]
        if metric_cols and "method" in df.columns:
            ax = df.set_index("method")[metric_cols].plot(kind="bar", figsize=(9, 4.8), rot=15)
            ax.set_title(f"Premise Selection Comparison ({stem})")
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 105)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            figures_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(figures_dir / f"premise_{stem}.png", dpi=200)
            plt.close()


def report_explanation(logs_dir: Path, tables_dir: Path, figures_dir: Path) -> None:
    files = sorted(list(logs_dir.glob("*_summary.json")) + list(logs_dir.glob("*/summary.json")))
    if not files:
        return

    for fp in files:
        data = json.loads(fp.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not data:
            continue
        df = pd.DataFrame(data)
        stem = fp.parent.name if fp.name == "summary.json" else fp.stem.replace("_summary", "")
        _save_table(
            df,
            tables_dir,
            f"explain_{stem}",
            f"So sanh phuong phap Reasoning & Explanation ({stem})",
            f"tab:exp_{stem}",
        )

        metric_cols = [c for c in ["step_validity", "proof_validity", "premise_coverage", "bertscore_f1"] if c in df.columns]
        if metric_cols and "method" in df.columns:
            ax = df.set_index("method")[metric_cols].plot(kind="bar", figsize=(9, 4.8), rot=15)
            ax.set_title(f"Reasoning & Explanation Comparison ({stem})")
            ax.set_ylabel("Score (%)")
            ax.set_ylim(0, 105)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            figures_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(figures_dir / f"explain_{stem}.png", dpi=200)
            plt.close()


def generate_all_reports(repo_root: str | Path) -> None:
    root = Path(repo_root)
    logs_root = root / "logs"
    tables_dir = root / "outputs" / "tables"
    figures_dir = root / "outputs" / "figures"

    report_baseline_errors(logs_root / "baseline", tables_dir, figures_dir)
    report_premise_selection(logs_root / "premise_selection", tables_dir, figures_dir)
    report_explanation(logs_root / "explanation", tables_dir, figures_dir)
    print(f"Reports generated in: {root / 'outputs'}")


if __name__ == "__main__":
    default_root = Path(__file__).resolve().parent.parent.parent
    generate_all_reports(default_root)
