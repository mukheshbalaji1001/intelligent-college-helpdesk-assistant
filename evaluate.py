"""Evaluation Script — TF-IDF + Cosine Similarity on data/test_queries.json.

Run directly:
  python evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from engine import HelpdeskEngine

def load_test_dataset(path: Path | str) -> List[Dict[str, Any]]:
    """Load the separate test dataset (never mixed into the knowledge base)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

def evaluate_engine(
    engine: HelpdeskEngine,
    test_cases: List[Dict[str, Any]],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Run every test query offline via TF-IDF and compute Top-1, Top-3, Category, OOS F1, MRR, FAR & FRR."""
    import engine as _engine_mod

    tau = threshold if threshold is not None else engine.config.similarity_threshold
    prev_llm = _engine_mod._ALLOW_LLM
    _engine_mod._ALLOW_LLM = False
    try:
        return _evaluate_engine_offline(engine, test_cases, tau)
    finally:
        _engine_mod._ALLOW_LLM = prev_llm

def _evaluate_engine_offline(
    engine: HelpdeskEngine,
    test_cases: List[Dict[str, Any]],
    tau: float,
) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    by_type: Dict[str, Dict[str, Any]] = {}

    in_scope_total = top1_hits = top3_hits = cat_hits = overall_hits = 0
    tp_oos = fp_oos = tn_oos = fn_oos = 0
    mrr_sum = 0.0

    for case in test_cases:
        resp = engine.ask(case["query"], top_k=3, threshold=tau, auto_reload=False)
        in_scope = bool(case["in_scope"])
        qtype = case["type"]
        exp_id = case.get("expected_id")
        acceptable = list(case.get("acceptable_ids") or ([exp_id] if exp_id else []))
        exp_cat = case.get("expected_category")
        top3_ids = [m.id for m in resp.top_matches]

        if in_scope:
            in_scope_total += 1
            t1 = (not resp.is_fallback) and (resp.matched_id in acceptable)
            t3 = any(i in acceptable for i in top3_ids)
            cat_ok = (not resp.is_fallback) and (resp.category == exp_cat)
            ok = t1
            rank = next((i + 1 for i, tid in enumerate(top3_ids) if tid in acceptable), 0)
            rr = (1.0 / rank) if rank else 0.0
            mrr_sum += rr
            top1_hits += int(t1)
            top3_hits += int(t3)
            cat_hits += int(cat_ok)
            if resp.is_fallback:
                fp_oos += 1   # False Rejection (valid query wrongly rejected)
            else:
                tn_oos += 1
        else:
            t1 = t3 = cat_ok = ok = resp.is_fallback
            rr = 0.0
            if resp.is_fallback:
                tp_oos += 1   # True Rejection (OOS properly rejected)
            else:
                fn_oos += 1   # False Acceptance (OOS wrongly answered)

        overall_hits += int(ok)
        b = by_type.setdefault(qtype, {"count": 0, "correct": 0, "top3": 0, "sim_sum": 0.0})
        b["count"] += 1
        b["correct"] += int(ok)
        b["top3"] += int(t3)
        b["sim_sum"] += resp.similarity

        exp_entry = engine.kb.get_by_id(exp_id) if exp_id else None
        pred_entry = engine.kb.get_by_id(resp.matched_id) if resp.matched_id else None

        records.append({
            "id": case["id"],
            "query": case["query"],
            "type": qtype,
            "in_scope": in_scope,
            "expected_id": exp_id,
            "expected_question": exp_entry.question if exp_entry else None,
            "expected_answer": exp_entry.answer if exp_entry else "Fallback (out-of-scope)",
            "predicted_id": resp.matched_id,
            "predicted_question": pred_entry.question if pred_entry else None,
            "predicted_answer": resp.answer if resp.is_fallback else (pred_entry.answer if pred_entry else resp.answer),
            "predicted_category": resp.category,
            "status": resp.status,
            "similarity": round(resp.similarity, 4),
            "top3_ids": top3_ids,
            "correct": ok,
            "reason": resp.reason,
        })

    oos_total = tp_oos + fn_oos
    oos_prec = tp_oos / (tp_oos + fp_oos) if (tp_oos + fp_oos) else 0.0
    oos_rec = tp_oos / oos_total if oos_total else 0.0
    oos_f1 = (2 * oos_prec * oos_rec / (oos_prec + oos_rec)) if (oos_prec + oos_rec) else 0.0

    type_summary = {
        k: {
            "count": v["count"],
            "correct": v["correct"],
            "accuracy": round(v["correct"] / v["count"], 4),
            "top3_accuracy": round(v["top3"] / v["count"], 4),
            "avg_similarity": round(v["sim_sum"] / v["count"], 4),
        }
        for k, v in sorted(by_type.items())
    }

    return {
        "threshold": round(tau, 4),
        "total_queries": len(test_cases),
        "correct_count": overall_hits,
        "incorrect_count": len(test_cases) - overall_hits,
        "confusion": {
            "in_scope_total": in_scope_total,
            "oos_total": oos_total,
            "correctly_accepted": tn_oos,
            "correctly_rejected": tp_oos,
            "false_accepted": fn_oos,
            "false_rejected": fp_oos,
        },
        "metrics": {
            "overall_accuracy": round(overall_hits / len(test_cases), 4),
            "in_scope_top1_accuracy": round(top1_hits / max(1, in_scope_total), 4),
            "in_scope_top3_accuracy": round(top3_hits / max(1, in_scope_total), 4),
            "category_accuracy": round(cat_hits / max(1, in_scope_total), 4),
            "mrr": round(mrr_sum / max(1, in_scope_total), 4),
            "oos_precision": round(oos_prec, 4),
            "oos_recall": round(oos_rec, 4),
            "oos_f1": round(oos_f1, 4),
            "false_acceptance_rate": round(fn_oos / max(1, oos_total), 4),
            "false_rejection_rate": round(fp_oos / max(1, in_scope_total), 4),
        },
        "by_type": type_summary,
        "errors": [r for r in records if not r["correct"]],
        "records": records,
    }

def sweep_thresholds(engine: HelpdeskEngine, test_cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Evaluate accuracy, FAR, and FRR across thresholds (0.20 to 0.60, plus configured τ)."""
    thresholds = sorted({0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, round(engine.config.similarity_threshold, 2)})
    rows: List[Dict[str, Any]] = []
    for tau in thresholds:
        m = evaluate_engine(engine, test_cases, threshold=tau)["metrics"]
        rows.append({
            "threshold": tau,
            "overall_accuracy": m["overall_accuracy"],
            "oos_f1": m["oos_f1"],
            "far": m["false_acceptance_rate"],
            "frr": m["false_rejection_rate"],
        })
    return rows

def run_ablation(engine: HelpdeskEngine, test_cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compare Word-only TF-IDF, Character-only TF-IDF, and Combined TF-IDF on the same test set."""
    orig_w, orig_c = engine.config.word_weight, engine.config.char_weight
    modes = [
        ("Word TF-IDF only", 1.0, 0.0),
        ("Character TF-IDF only", 0.0, 1.0),
        ("Combined TF-IDF (0.65 / 0.35)", orig_w, orig_c),
    ]
    results: List[Dict[str, Any]] = []
    try:
        for label, w, c in modes:
            engine.config.word_weight = w
            engine.config.char_weight = c
            ev = evaluate_engine(engine, test_cases, threshold=engine.config.similarity_threshold)
            m = ev["metrics"]
            results.append({
                "model": label,
                "word_weight": w,
                "char_weight": c,
                "overall_accuracy": m["overall_accuracy"],
                "in_scope_top1_accuracy": m["in_scope_top1_accuracy"],
                "in_scope_top3_accuracy": m["in_scope_top3_accuracy"],
                "oos_recall": m["oos_recall"],
                "oos_f1": m["oos_f1"],
                "mrr": m["mrr"],
                "spelling_accuracy": ev["by_type"]["spelling_error"]["accuracy"],
                "paraphrase_accuracy": ev["by_type"]["paraphrase"]["accuracy"],
            })
    finally:
        engine.config.word_weight, engine.config.char_weight = orig_w, orig_c
    return results

if __name__ == "__main__":
    eng = HelpdeskEngine()
    cases = load_test_dataset(eng.config.test_dataset_path)
    res = evaluate_engine(eng, cases)
    sweep = sweep_thresholds(eng, cases)
    ablation = run_ablation(eng, cases)
    m = res["metrics"]

    # Persist evaluation artifact for reproducible submission evidence
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "evaluation_results.json"
    out_path.write_text(
        json.dumps({"evaluation": res, "threshold_sweep": sweep, "ablation": ablation}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"KB Entries: {len(eng.kb.entries)} | Test Queries: {len(cases)} | Threshold: τ = {res['threshold']}")
    print(f"Saved detailed results to: {out_path}")
    print("\n=== TF-IDF + COSINE SIMILARITY EVALUATION ===")
    print(f"Overall Accuracy : {m['overall_accuracy']*100:.1f}% ({len(cases)-len(res['errors'])}/{len(cases)})")
    print(f"In-Scope Top-1   : {m['in_scope_top1_accuracy']*100:.1f}%")
    print(f"In-Scope Top-3   : {m['in_scope_top3_accuracy']*100:.1f}%")
    print(f"Category Acc     : {m['category_accuracy']*100:.1f}%")
    print(f"MRR              : {m['mrr']:.3f}")
    print(f"OOS P / R / F1   : {m['oos_precision']*100:.1f}% / {m['oos_recall']*100:.1f}% / {m['oos_f1']*100:.1f}%")
    print(f"FAR / FRR        : {m['false_acceptance_rate']*100:.1f}% / {m['false_rejection_rate']*100:.1f}%")

    print("\n=== RETRIEVAL ABLATION (WORD vs CHAR vs COMBINED) ===")
    for row in ablation:
        print(f"  {row['model']:30s} overall={row['overall_accuracy']*100:5.1f}%  top1={row['in_scope_top1_accuracy']*100:5.1f}%  top3={row['in_scope_top3_accuracy']*100:5.1f}%  spell={row['spelling_accuracy']*100:5.1f}%  oos_rec={row['oos_recall']*100:5.1f}%  mrr={row['mrr']:.3f}")

    print("\n=== BY QUERY TYPE ===")
    for qtype, stats in res["by_type"].items():
        print(f"  {qtype:15s} n={stats['count']:2d}  acc={stats['accuracy']*100:5.1f}%  top3={stats['top3_accuracy']*100:5.1f}%  avg_sim={stats['avg_similarity']:.3f}")

    print(f"\n=== ERRORS ({len(res['errors'])}) ===")
    for err in res["errors"]:
        print(f"  {err['id']} [{err['type']}] {err['query']!r} -> got={err['predicted_id']} ({err['status']}, sim={err['similarity']:.3f}) | exp={err['expected_id']}")
