"""Write draft test questions from the real pages, to save you time.

Run:  python -m eval.make_questions --count 110

IMPORTANT: check every draft before using it. Delete bad ones and rewrite those that copy
the page's words too closely, then save the file as eval/questions.jsonl.
"""

import argparse
import json
import random

from app.ingest import load_chunks
from app.search import tokenize

TOPICS = set(
    "etudiant etudiante etranger sejour visa logement loyer locataire bail apl stage apprentissage "
    "alternance permis vitale sante mutuelle bourse impot emploi salarie passeport naissance mariage "
    "pacs banque transport vehicule".split()
)

PROMPT = (
    "Write one realistic question in simple English that an international student in France could "
    "ask, and that this passage answers. Do not translate the title word for word and do not "
    "mention the passage. If no student would need this passage, reply SKIP. Return only the question."
)


def pick_pages(chunks, seed=42):
    """One chunk per student-related page, in random order."""
    pages = {}
    for chunk in chunks:
        if TOPICS & set(tokenize(chunk["title"])):
            pages.setdefault(chunk["page_id"], chunk)
    picked = list(pages.values())
    random.Random(seed).shuffle(picked)
    return picked


def main():
    from app.llm import ask_mistral

    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=110)
    parser.add_argument("--out", default="eval/questions_draft.jsonl")
    args = parser.parse_args()

    written = 0
    with open(args.out, "w", encoding="utf-8") as file:
        for chunk in pick_pages(load_chunks()):
            if written == args.count:
                break
            question = ask_mistral(PROMPT, f"{chunk['title']}\n{chunk['text']}").strip()
            if "SKIP" in question:
                continue
            row = {"question": question, "expected": [chunk["page_id"]], "title": chunk["title"], "url": chunk["url"]}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    print(f"Wrote {written} drafts to {args.out}. Now check each one by hand.")


if __name__ == "__main__":
    main()
