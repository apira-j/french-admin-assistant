"""Write draft test questions from the real pages, to save you time.

Run:  python -m eval.make_questions --count 110

IMPORTANT: check every draft before using it. Delete bad ones and rewrite those that copy
the page's words too closely, then save the file as eval/questions.jsonl.
"""

import argparse
import json
import random

from app.ingest import is_for_students, load_chunks

PROMPT = (
    "Write one realistic question in simple English that an international student in France could "
    "ask, and that this passage answers. Do not translate the title word for word and do not "
    "mention the passage. If no student would need this passage, reply SKIP. Return only the question."
)


def pick_pages(chunks, seed=42):
    """One random chunk (long enough to ask about) per student-related page, in random order."""
    chooser, pages = random.Random(seed), {}
    for chunk in chunks:
        if is_for_students(chunk["title"]):
            pages.setdefault(chunk["page_id"], []).append(chunk)
    picked = []
    for page_chunks in pages.values():
        long_enough = [c for c in page_chunks if len(c["text"].split()) >= 40]
        picked.append(chooser.choice(long_enough or page_chunks))
    chooser.shuffle(picked)
    return picked


def main():
    from app.llm import ask_llm

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=110)
    parser.add_argument("--out", default="eval/questions_draft.jsonl")
    args = parser.parse_args()

    written = 0
    with open(args.out, "w", encoding="utf-8") as file:
        for chunk in pick_pages(load_chunks()):
            if written == args.count:
                break
            question = ask_llm(PROMPT, f"{chunk['title']}\n{chunk['text']}").strip()
            if "SKIP" in question:
                continue
            row = {"question": question, "expected": [chunk["page_id"]], "title": chunk["title"], "url": chunk["url"]}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} drafts to {args.out}. Now check each one by hand.")


if __name__ == "__main__":
    main()
