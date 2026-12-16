"""Measure full answers: refusals, speed and tokens. Also saves answers for you to check.

Run:  python -m eval.run_answers --mode hybrid
"""

import argparse
import csv
import statistics
import time

from app.assistant import create_assistant
from app.llm import start_usage
from app.search import MODES
from eval.run_eval import read_rows


def run(assistant, rows, answerable):
    results = []
    for row in rows:
        used, start = start_usage(), time.perf_counter()
        reply = assistant.answer(row["question"])
        results.append(
            {
                "question": row["question"],
                "answerable": answerable,
                "answered": bool(reply["sources"]),
                "refused because": reply["refused"] or "",
                "answer": reply["answer"],
                "links": " ".join(s["url"] for s in reply["sources"]),
                "seconds": round(time.perf_counter() - start, 2),
                **used,
                "correct? (you fill this in: yes/no)": "",
            }
        )
    return results


def summarize(results):
    real = [r for r in results if r["answerable"]]
    trick = [r for r in results if not r["answerable"]]
    seconds = sorted(r["seconds"] for r in results)
    return {
        "answered when it should": f"{sum(r['answered'] for r in real)}/{len(real)}",
        "refused when it should": f"{sum(not r['answered'] for r in trick)}/{len(trick)}",
        "median seconds": round(statistics.median(seconds), 2),
        "95% of answers under (seconds)": seconds[max(0, -(-95 * len(seconds) // 100) - 1)],
        "average input tokens": round(statistics.mean(r["input_tokens"] for r in results)),
        "average output tokens": round(statistics.mean(r["output_tokens"] for r in results)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default="eval/questions.jsonl")
    parser.add_argument("--unanswerable", default="eval/unanswerable.jsonl")
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--out", default="eval/answers_to_check.csv")
    args = parser.parse_args()

    assistant = create_assistant(args.mode)
    results = run(assistant, read_rows(args.file), True)
    results += run(assistant, read_rows(args.unanswerable), False)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)

    for name, value in summarize(results).items():
        print(f"{name}: {value}")
    print(f"Now open {args.out}, check at least 30 answers against their links, and fill in the last column.")


if __name__ == "__main__":
    main()
