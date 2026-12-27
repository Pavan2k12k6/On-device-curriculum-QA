#!/usr/bin/env python3
"""
Run the 25-question evaluation and write evaluation_results.csv.

Scoring (transparent, reproducible):
  - In-document question: 1 if every `must_contain` term appears in the
    answer (case-insensitive), 0.5 if at least half appear, else 0.
    A refusal on an in-document question scores 0.
  - Not-in-document question: 1 if the assistant refuses, else 0, and a
    non-refusal is counted as a hallucination.
  - Hallucination = answering a not-in-document question as if the
    document contained it. (Wrong-but-grounded answers score 0 on
    accuracy but are listed separately as failures, not hallucinations.)

Usage:
  python evaluate.py                 # default config, writes CSV + summary
  python evaluate.py --chunk-chars 450 --out results_chunk450.csv
  python evaluate.py --no-llm        # extractive fallback numbers
"""
import argparse
import csv
import json
import os
import statistics

from assistant import Assistant

HERE = os.path.dirname(os.path.abspath(__file__))


def score(question: dict, result: dict):
    if question["difficulty"] == "not_in_document":
        return (1.0 if result["refused"] else 0.0), (not result["refused"])
    if result["refused"]:
        return 0.0, False
    answer = result["answer"].lower()
    terms = question["must_contain"]
    hits = sum(1 for t in terms if t.lower() in answer)
    if hits == len(terms):
        return 1.0, False
    if hits >= max(1, len(terms) / 2):
        return 0.5, False
    return 0.0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-chars", type=int, default=900)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "..",
                                                  "evaluation_results.csv"))
    args = ap.parse_args()

    with open(os.path.join(HERE, "questions.json")) as f:
        questions = json.load(f)

    assistant = Assistant(chunk_chars=args.chunk_chars,
                          use_llm=not args.no_llm)
    print(f"mode={assistant.mode} chunk_chars={args.chunk_chars} "
          f"chunks={len(assistant.chunks)} pages={assistant.n_pages}")

    rows = []
    for q in questions:
        result = assistant.ask(q["question"])
        s, hallucinated = score(q, result)
        rows.append({
            "id": q["id"], "difficulty": q["difficulty"],
            "question": q["question"], "expected_answer": q["expected"],
            "assistant_answer": result["answer"].replace("\n", " "),
            "score": s, "refused": result["refused"],
            "hallucination": hallucinated,
            "top_source_page": result["sources"][0]["page"],
            "expected_page": q["page"],
            "retrieval_score": result["top_score"],
            "seconds": result["seconds"],
            "peak_rss_mb": result["peak_rss_mb"],
            "mode": result["mode"],
            "source_passage": result["sources"][0]["passage"][:500],
        })
        print(f"Q{q['id']:02d} [{q['difficulty']}] score={s} "
              f"page={rows[-1]['top_source_page']} "
              f"{result['seconds']}s  {result['answer'][:90]}")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    in_doc = [r for r in rows if r["difficulty"] != "not_in_document"]
    summary = {
        "mode": assistant.mode, "chunk_chars": args.chunk_chars,
        "accuracy_all_25": round(statistics.mean(r["score"] for r in rows), 3),
        "accuracy_in_document_20": round(
            statistics.mean(r["score"] for r in in_doc), 3),
        "correct_refusals_of_5": sum(
            1 for r in rows if r["difficulty"] == "not_in_document"
            and r["refused"]),
        "hallucinations": sum(1 for r in rows if r["hallucination"]),
        "avg_seconds": round(statistics.mean(r["seconds"] for r in rows), 3),
        "max_peak_rss_mb": max(r["peak_rss_mb"] for r in rows),
    }
    print(json.dumps(summary, indent=2))
    with open(args.out.replace(".csv", "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
