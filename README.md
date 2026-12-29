# French Admin Assistant

Ask about French administration in English. Get a short answer with links to the official French pages, or a clear "I could not find this".

This is a student project, not an official service or legal advice.

**Demo:** _add your link_

## How it works

```
English question
  -> French search query (LLM)
  -> BM25 + embeddings, merged with reciprocal rank fusion
  -> optional reranking (LLM)
  -> answer written only from the retrieved pages
  -> citation check: refused if it cites nothing, or a page that was not retrieved
```

The check proves that a cited page was retrieved, not that the page supports every sentence. That part is checked by hand.

Runs free on your own computer with [Ollama](https://ollama.com) (Ministral 3 and BGE-M3), or online with Groq or the Mistral API.

## Try it without a model

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m app.ingest data/sample
pytest
python -m eval.run_eval
```

The pages in `data/sample` are **made up** for testing. See [STEPS.md](STEPS.md) for the real data, evaluation and deployment.

## Search results

| Search | Questions | hit@5 | MRR@5 |
|---|---|---|---|
| BM25 + translation | 30 | 0.80 | 0.625 |

30 questions: 13 AI-generated and checked by hand, 17 written by hand.
## Answer results

_Paste the output of `python -m eval.run_answers`, and your hand-checked score._

## What fails and why

_Write 3 real examples from your evaluation._

## Project structure

| File | Job |
|---|---|
| `app/ingest.py` | XML pages to text chunks |
| `app/embeddings.py` | Chunks to vectors |
| `app/search.py` | BM25, embeddings, hybrid and reranking |
| `app/assistant.py` | Translation, answer, citation check |
| `app/llm.py` | Ollama or Mistral calls, retries, token counting |
| `app/api.py` | Web page, API, usage limits |
| `eval/` | Test questions and measurements |

## Data source

Guides in `data/extra` are short summaries written for this project from the official pages they link to. They are not official texts. Each one shows the date it was last checked.

Service-Public.gouv.fr / DILA, Licence Ouverte 2.0. The licence terms ask reusers to state these:

- Download URL: _fill in_
- File name: `vosdroits-latest.zip`
- File date: _fill in (the date you downloaded it)_
