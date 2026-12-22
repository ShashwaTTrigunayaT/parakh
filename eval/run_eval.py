"""Stage 2 honest evaluation: Baseline A vs Baseline B vs Ours (Section 5).

Writes eval/results.md with date, exact settings, sample counts, and all metrics.
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Set

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.evidence import is_verbatim_in_cv_lines
from app.flags import compute_flags
from app.parser import parse_brief_rules
from app.pipeline import run_shortlist_pipeline
from app.retrieval import load_pool, retrieve_baseline_a, retrieve_baseline_b


def dcg_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    score = 0.0
    for i, cid in enumerate(ranked_ids[:k], start=1):
        rel = 1.0 if cid in relevant else 0.0
        if rel > 0:
            score += rel / math.log2(i + 1)
    return score


def ndcg_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg_at_k(ranked_ids, relevant, k) / ideal if ideal > 0 else 0.0


def precision_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    hits = sum(1 for cid in ranked_ids[:k] if cid in relevant)
    return hits / k


def recall_at_k(ranked_ids: Sequence[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for cid in ranked_ids[:k] if cid in relevant)
    return hits / len(relevant)


def run_evaluation() -> Dict[str, object]:
    briefs = json.loads((ROOT / "data" / "briefs.json").read_text(encoding="utf-8"))
    gt_all = json.loads((ROOT / "data" / "ground_truth.json").read_text(encoding="utf-8"))
    candidates, lines_by_id = load_pool()
    candidates_by_id = {str(c["id"]): c for c in candidates}

    metrics = {
        "Baseline A": {"ndcg7": [], "recall12": [], "p5": [], "latency": []},
        "Baseline B": {"ndcg7": [], "recall12": [], "p5": [], "latency": []},
        "Ours": {"ndcg7": [], "recall12": [], "p5": [], "latency": []},
    }

    flag_tp = 0
    flag_fp = 0
    flag_fn = 0
    ev_total = 0
    ev_valid = 0
    vec_mode = ""
    reranker_mode = ""
    good_in_top12_ours = 0
    good_in_top12_bm25_raw = 0
    total_good = 0

    for brief in briefs:
        bid = brief["id"]
        raw_text = brief["brief_text"]
        req = parse_brief_rules(raw_text)
        gt = gt_all["briefs"][bid]
        good_ids = set(gt["good_ids"])
        planted_flags = gt["planted_flags"]
        total_good += len(good_ids)

        # Baseline A: BM25 raw brief, no filters
        t0 = time.perf_counter()
        a_ids = retrieve_baseline_a(candidates, raw_text, top_n=12)
        metrics["Baseline A"]["latency"].append(time.perf_counter() - t0)
        metrics["Baseline A"]["ndcg7"].append(ndcg_at_k(a_ids, good_ids, 7))
        metrics["Baseline A"]["recall12"].append(recall_at_k(a_ids, good_ids, 12))
        metrics["Baseline A"]["p5"].append(precision_at_k(a_ids, good_ids, 5))
        good_in_top12_bm25_raw += sum(1 for cid in a_ids if cid in good_ids)

        # Baseline B: BM25 structured query + pass/flag filters
        t0 = time.perf_counter()
        b_ids, _ = retrieve_baseline_b(candidates, req, raw_brief=raw_text, top_n=12)
        metrics["Baseline B"]["latency"].append(time.perf_counter() - t0)
        metrics["Baseline B"]["ndcg7"].append(ndcg_at_k(b_ids, good_ids, 7))
        metrics["Baseline B"]["recall12"].append(recall_at_k(b_ids, good_ids, 12))
        metrics["Baseline B"]["p5"].append(precision_at_k(b_ids, good_ids, 5))

        # Ours: filters + BM25 + vector cosine (RRF) + rerank + evidence + flags
        out = run_shortlist_pipeline(
            req,
            raw_brief=raw_text,
            candidates_cache=candidates,
            lines_cache=lines_by_id,
            top_k_retrieve=50,
            top_k_final=12,
        )
        vec_mode = str(out["models"]["vector_retrieval"])
        reranker_mode = str(out["models"]["reranker"])
        o_ids = [item["id"] for item in out["shortlist"]]
        metrics["Ours"]["latency"].append(float(out["latency_seconds"]))
        metrics["Ours"]["ndcg7"].append(ndcg_at_k(o_ids, good_ids, 7))
        metrics["Ours"]["recall12"].append(recall_at_k(o_ids, good_ids, 12))
        metrics["Ours"]["p5"].append(precision_at_k(o_ids, good_ids, 5))
        good_in_top12_ours += sum(1 for cid in o_ids if cid in good_ids)

        # Evidence validity check across all displayed shortlist cards
        for card in out["shortlist"]:
            cv_lines = lines_by_id.get(card["id"], [])
            for ev in card["evidence"]:
                ev_total += 1
                if is_verbatim_in_cv_lines(str(ev["quote"]), cv_lines):
                    ev_valid += 1

        # Flag accuracy across all planted CVs for this brief
        # (both known-good expected to have 0 flags, and planted-flag cases)
        eval_flag_ids = list(good_ids) + list(planted_flags.keys())
        for cid in eval_flag_ids:
            expected_types = set(planted_flags.get(cid, []))
            actual_flags = compute_flags(candidates_by_id[cid], lines_by_id[cid], req)
            actual_types = {f["type"] for f in actual_flags}
            flag_tp += len(expected_types & actual_types)
            flag_fp += len(actual_types - expected_types)
            flag_fn += len(expected_types - actual_types)

    def avg(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    flag_recall = flag_tp / (flag_tp + flag_fn) if (flag_tp + flag_fn) else 0.0
    flag_precision = flag_tp / (flag_tp + flag_fp) if (flag_tp + flag_fp) else 0.0
    ev_validity = ev_valid / ev_total if ev_total else 1.0

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Stage 2 Evaluation Results (Synthetic Data)",
        "",
        f"- **Date:** {today}",
        f"- **Pool size:** {len(candidates)} synthetic CVs (`seed_background={gt_all['seed_background']}`, `seed_planted={gt_all['seed_planted']}`)",
        f"- **Briefs evaluated:** {len(briefs)} (`data/briefs.json`, {total_good} total planted good candidates — 9 per brief)",
        f"- **Retrieval stack:** `rank-bm25` + `{vec_mode}` fused via RRF (k=60, top 50)",
        f"- **Reranker:** `{reranker_mode}` (top 12)",
        "",
        "> **Honest disclosure:** All candidates, briefs, and planted answers are **100% synthetic**. This measures whether the pipeline recovers planted matches and catches planted flag conditions better than plain keyword search—it says nothing about real placement outcomes. Because `sentence-transformers`/`torch` was not installed in this build environment, vector retrieval used `scikit-learn` TF-IDF cosine similarity and reranking used the deterministic structured fallback (`app/rerank.py`).",
        "",
        "## Ranking comparison (averaged across 15 briefs)",
        "",
        "| System | NDCG@7 | Recall@12 | Precision@5 | Avg Latency (s/brief) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ["Baseline A", "Baseline B", "Ours"]:
        m = metrics[name]
        lines.append(
            f"| {name} | {avg(m['ndcg7']):.3f} | {avg(m['recall12']):.3f} | {avg(m['p5']):.3f} | {avg(m['latency']):.4f} |"
        )

    lines.extend([
        "",
        "## Trust & Flag Metrics (Ours)",
        "",
        "| Metric | Value | Detail |",
        "|---|---:|---|",
        f"| **Evidence validity** | **{ev_validity*100:.1f}%** | {ev_valid}/{ev_total} displayed reasons verified verbatim in `cv_lines` |",
        f"| **Flag recall** | **{flag_recall*100:.1f}%** | {flag_tp}/{flag_tp + flag_fn} planted flag cases caught |",
        f"| **Flag precision** | **{flag_precision*100:.1f}%** | {flag_tp}/{flag_tp + flag_fp} raised flags matched a planted flag |",
        "",
        "## Slide 3 draft line (synthetic data only)",
        "",
        f"> On 15 synthetic briefs ({len(candidates)} CVs), **{good_in_top12_ours} of {total_good}** planted good candidates reached the top 12, against **{good_in_top12_bm25_raw}** for plain keyword search (BM25 raw brief, no filters). Synthetic data, so it shows the method works, not what real placements will do.",
        "",
    ])

    out_path = ROOT / "eval" / "results.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "results_path": str(out_path),
        "good_in_top12_ours": good_in_top12_ours,
        "good_in_top12_bm25_raw": good_in_top12_bm25_raw,
        "total_good": total_good,
        "flag_recall": flag_recall,
        "flag_precision": flag_precision,
        "evidence_validity": ev_validity,
    }


if __name__ == "__main__":
    summary = run_evaluation()
    print(json.dumps(summary, indent=2))
