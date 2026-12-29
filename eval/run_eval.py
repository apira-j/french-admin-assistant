"""Compare the search modes. Copy the table it prints into the README.

Run:  python -m eval.run_eval                                            (sample, no API key)
      python -m eval.run_eval --file eval/questions.jsonl --translate --all
      python -m eval.run_eval --file eval/questions.jsonl --translate --modes bm25,embeddings,hybrid
"""

import argparse
import json
import time
from pathlib import Path

from app.ingest import load_chunks
from app.search import MODES, create_searcher


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path} is empty.")
    return rows


def unique_pages(chunks):
    return list(dict.fromkeys(c["page_id"] for c in chunks))


def score(ranked_lists, expected_pages, k=5):
    """hit@k: was a right page in the top k?  MRR@k: how high was it?"""
    hits, reciprocal = 0, 0.0
    for ranked, expected in zip(ranked_lists, expected_pages, strict=True):
        rank = next((i for i, p in enumerate(ranked[:k], 1) if p in expected), None)
        if rank:
            hits += 1
            reciprocal += 1 / rank
    total = len(expected_pages)
    return {"questions": total, f"hit@{k}": round(hits / total, 3), f"mrr@{k}": round(reciprocal / total, 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="eval/sample_questions.jsonl")
    parser.add_argument("--translate", action="store_true", help="translate the English question")
    parser.add_argument("--mode", choices=MODES, default="bm25")
    parser.add_argument("--all", action="store_true", help="compare every mode")
    parser.add_argument("--modes", help="modes to compare, separated by commas, e.g. bm25,embeddings,hybrid")
    args = parser.parse_args()

    rows, chunks = read_rows(args.file), load_chunks()
    if args.translate:
        from app.assistant import TRANSLATE_PROMPT
        from app.llm import ask_llm

        # Translate once, so that every mode gets exactly the same queries.
        queries = [ask_llm(TRANSLATE_PROMPT, r["question"]).strip() for r in rows]
    elif all("french_query" in r for r in rows):
        queries = [r["french_query"] for r in rows]
    else:
        raise SystemExit("These questions have no french_query. Add --translate.")

    lines = ["| Search | Questions | hit@5 | MRR@5 | Seconds per search |", "|---|---|---|---|---|"]
    modes = MODES if args.all else args.modes.split(",") if args.modes else [args.mode]
    for mode in modes:
        searcher = create_searcher(mode, chunks)
        start = time.perf_counter()
        ranked = [unique_pages(searcher.search(q, 30)) for q in queries]
        seconds = (time.perf_counter() - start) / len(rows)
        for row, pages in zip(rows, ranked, strict=True):
            if not set(row["expected"]) & set(pages[:5]):
                print(f"MISS [{mode}] {row['question']}  found={pages[:5]}  expected={row['expected']}")
        result = score(ranked, [r["expected"] for r in rows])
        lines.append(f"| {mode} | {result['questions']} | {result['hit@5']} | {result['mrr@5']} | {seconds:.2f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
