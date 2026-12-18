"""
Download, canonicalize (Option A Unicode), validate (SVR=100%, 0 unbound vars),
deduplicate, and anti-leakage filter Stage 1 external datasets:
  1. MALLS-v0.1-train (yuan-yang/MALLS-v0)
  2. WillowNLtoFOL train (iedeveci/WillowNLtoFOL)
  3. FOLIO train (Yale-LILY/FOLIO)

Outputs:
  - data/processed/stage1_train.jsonl   : Clean {"nl", "fol"} pairs (0% leakage with dev_100)
  - data/processed/stage1_summary.json  : Per-source audit statistics
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_SRC_ROOT = str(_Path(__file__).resolve().parent.parent)
if _SRC_ROOT not in _sys.path:
    _sys.path.insert(0, _SRC_ROOT)

import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import requests

from data.anti_leakage import DevLeakageGuard, normalize_text
from logic.fol_parser import parse_and_canonicalize

PROJECT_ROOT = Path(r"d:\DS310\Project")
EXT_DIR = PROJECT_ROOT / "data" / "external"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

URLS = {
    "malls_train.json": "https://huggingface.co/datasets/yuan-yang/MALLS-v0/resolve/main/MALLS-v0.1-train.json",
    "willow_train.parquet": "https://huggingface.co/datasets/iedeveci/WillowNLtoFOL/resolve/main/data/train-00000-of-00001.parquet",
    "folio_train.jsonl": "https://raw.githubusercontent.com/Yale-LILY/FOLIO/main/data/v0.0/folio-train.jsonl",
}

NL_FOL_LEAK_RE = re.compile(r"[∀∃→↔∧∨¬⊕]|ForAll\(|Exists\(")


def ensure_downloads() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in URLS.items():
        out = EXT_DIR / fname
        if not out.exists():
            print(f"Downloading {fname}...")
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            out.write_bytes(r.content)


def load_malls() -> List[Tuple[str, str]]:
    rows = json.loads((EXT_DIR / "malls_train.json").read_text(encoding="utf-8"))
    pairs = []
    for r in rows:
        nl = r.get("NL") or r.get("nl") or ""
        fol = r.get("FOL") or r.get("fol") or ""
        if isinstance(nl, str) and isinstance(fol, str):
            pairs.append((nl.strip(), fol.strip()))
    return pairs


def load_willow() -> List[Tuple[str, str]]:
    p = EXT_DIR / "willow_train.parquet"
    try:
        df = pd.read_parquet(p, engine="fastparquet")
    except Exception:
        df = pd.read_parquet(p)
    pairs = []
    for nl, fol in zip(df["NL_sentence"], df["FOL_expression"]):
        if isinstance(nl, str) and isinstance(fol, str):
            pairs.append((nl.strip(), fol.strip()))
    return pairs


def load_folio() -> List[Tuple[str, str]]:
    lines = (EXT_DIR / "folio_train.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = []
    seen_stories = set()
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        sid = r.get("story_id")
        if sid is not None and sid in seen_stories:
            continue
        if sid is not None:
            seen_stories.add(sid)
        nls = r.get("premises", [])
        fols = r.get("premises-FOL", [])
        if len(nls) == len(fols):
            for nl, fol in zip(nls, fols):
                if isinstance(nl, str) and isinstance(fol, str):
                    pairs.append((nl.strip(), fol.strip()))
    return pairs


def process_source(name: str, raw_pairs: List[Tuple[str, str]]) -> Tuple[List[Dict[str, str]], dict]:
    st = Counter()
    st["raw_pairs"] = len(raw_pairs)
    kept: List[Dict[str, str]] = []

    for nl, raw_fol in raw_pairs:
        if len(nl) < 8 or NL_FOL_LEAK_RE.search(nl):
            st["dropped_bad_nl"] += 1
            continue
        a = parse_and_canonicalize(raw_fol)
        if not a.valid:
            st["dropped_parse_error"] += 1
            continue
        if a.unbound_vars:
            st["dropped_unbound_vars"] += 1
            continue
        if not a.predicates:
            st["dropped_no_predicates"] += 1
            continue
        kept.append({"nl": nl, "fol": a.canonical or raw_fol})
        st["valid_canonical_pairs"] += 1

    st["valid_rate"] = round(st["valid_canonical_pairs"] / max(1, st["raw_pairs"]), 4)
    print(f"[{name:6s}] raw={st['raw_pairs']:5d} -> valid={st['valid_canonical_pairs']:5d} ({st['valid_rate']*100:.1f}%) | parse_err={st['dropped_parse_error']}, unbound={st['dropped_unbound_vars']}")
    return kept, dict(st)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_downloads()

    malls_kept, malls_st = process_source("MALLS", load_malls())
    willow_kept, willow_st = process_source("WILLOW", load_willow())
    folio_kept, folio_st = process_source("FOLIO", load_folio())

    combined = malls_kept + willow_kept + folio_kept

    # Deduplicate exact (normalized NL, canonical FOL) across all 3 sources
    seen = set()
    deduped: List[Dict[str, str]] = []
    dup_cnt = 0
    for row in combined:
        key = (normalize_text(row["nl"]), row["fol"].strip())
        if key not in seen:
            seen.add(key)
            deduped.append(row)
        else:
            dup_cnt += 1

    # Enforce DevLeakageGuard against dev_100
    guard = DevLeakageGuard(jaccard_thresh=0.75)
    final_pairs, blocked = guard.filter_pairs(deduped)

    # Final SVR verification
    svr_ok = sum(1 for r in final_pairs if parse_and_canonicalize(r["fol"]).valid)

    out_path = OUT_DIR / "stage1_train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for row in final_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "sources": {
            "MALLS": malls_st,
            "WILLOW": willow_st,
            "FOLIO": folio_st,
        },
        "combined_valid_before_dedup": len(combined),
        "internal_duplicates_removed": dup_cnt,
        "after_dedup": len(deduped),
        "blocked_leakage_vs_dev_100": blocked,
        "final_stage1_train_pairs": len(final_pairs),
        "final_svr_valid": svr_ok,
        "final_svr_rate": round(svr_ok / max(1, len(final_pairs)), 4),
    }
    (OUT_DIR / "stage1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== STAGE 1 EXTERNAL SUMMARY ===")
    print(f"Combined valid: {len(combined)} | Internal dups removed: {dup_cnt}")
    print(f"Blocked leakage vs dev_100: {blocked}")
    print(f"FINAL stage1_train.jsonl: {len(final_pairs)} pairs | SVR: {svr_ok}/{len(final_pairs)} ({summary['final_svr_rate']*100:.2f}%)")


if __name__ == "__main__":
    main()
