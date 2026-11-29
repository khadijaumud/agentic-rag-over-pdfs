"""Measure retrieval settings against the golden set (no LLM, no cost).

For every question the search runs ONCE with a wide shortlist and no threshold;
top_k and threshold are then applied offline, so a full sweep takes one pass.

    python scripts/measure_retrieval.py                 # prints tables
    python scripts/measure_retrieval.py --out runs/retrieval_sweep.json

Metrics
  evidence recall  answerable questions whose every evidence group has a returned
                   page within +-1 page (same tolerance as eval.py)
  refusal rate     unanswerable questions for which NOTHING passes the threshold
  avg returned     mean number of passages the agent/pipeline would see
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "starter" / "data" / "golden_set.json"
PAGE_TOLERANCE = 1
TOP_KS = [3, 5, 8, 10, 12]
THRESHOLDS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]


def norm(name: str) -> str:
    name = re.sub(r"\.pdf$", "", name.strip(), flags=re.IGNORECASE).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name).split())


def groups_hit(evidence: list, results: list) -> bool:
    """True if every evidence group has at least one returned page (+-1)."""
    got = {(norm(r["document_id"]), int(r["page_number"])) for r in results}
    def hit(e):
        return any((norm(e["document"]), e["page"] + d) in got
                   for d in range(-PAGE_TOLERANCE, PAGE_TOLERANCE + 1))
    return all(any(hit(e) for e in group) for group in evidence)


def evaluate(per_question: dict, golden: list, top_k: int, threshold: float) -> dict:
    answerable = [q for q in golden if q["answerable"] and q["evidence"]]
    unanswerable = [q for q in golden if not q["answerable"]]

    def view(q):
        return [r for r in per_question[q["id"]][:top_k] if r["rerank_score"] >= threshold]

    recall = sum(groups_hit(q["evidence"], view(q)) for q in answerable) / max(1, len(answerable))
    refuse = sum(len(view(q)) == 0 for q in unanswerable) / max(1, len(unanswerable))
    avg_n = sum(len(view(q)) for q in golden) / max(1, len(golden))
    return {"top_k": top_k, "threshold": threshold, "evidence_recall": round(recall, 3),
            "empty_on_unanswerable": round(refuse, 3), "avg_returned": round(avg_n, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from src.retrieval import hybrid_search  # heavy import: models load here

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    max_k = max(TOP_KS)
    per_question = {}
    for q in golden:
        # threshold=-1 keeps everything; the sweep applies the real thresholds later
        per_question[q["id"]] = hybrid_search(q["question"], top_k=max_k, threshold=-1.0)
        print(f"{q['id']}: {len(per_question[q['id']])} candidates")

    rows = [evaluate(per_question, golden, k, t) for k in TOP_KS for t in THRESHOLDS]
    print(f"\n{'top_k':>5} {'thr':>5} {'recall':>7} {'refuse':>7} {'avg_n':>6}")
    for r in rows:
        print(f"{r['top_k']:>5} {r['threshold']:>5} {r['evidence_recall']:>7} "
              f"{r['empty_on_unanswerable']:>7} {r['avg_returned']:>6}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
