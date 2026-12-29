# French Admin Assistant

Ask about French administration in English. Get a short answer with links to the official French pages, or a clear "I could not find this".

Built for international students in France, who often have to deal with residence permits, housing aid, health insurance and other paperwork in a language they are still learning.

This is a student project, not an official service or legal advice.

Demo: [Try the live app](https://french-admin-assistant.onrender.com\) (free hosting, so the first visit can take about a minute)


## How it works

```
English question
  -> French search query, written by an LLM
  -> keyword search (BM25) over 14,581 passages from 706 official pages
  -> the rest of the matching page section is added, such as "after 1 year of stay"
  -> answer written only from the retrieved passages, with a citation for each fact
  -> citation check: refused if it cites nothing, or a page that was not retrieved
```

Search by meaning (embeddings), hybrid search and reranking are built and tested in code, and are being evaluated against the keyword baseline.

The citation check proves that a cited page was retrieved, not that the page supports every sentence. That part is checked by hand.

## Design choices

- **Pages are split by section, not by length.** One official page often covers several situations, such as a first permit and a renewal, with different fees and rules. Each passage keeps its headings, so the model can tell them apart.
- **Related French words match.** A light stemmer makes *renouveler* and *renouvellement* match, and *aides* match *aide*.
- **Filler words are ignored.** Words such as *procédure*, *démarche* and *France* appear on almost every page, so they are left out of the search.
- **It would rather refuse than guess.** A wrong answer about a visa or a deadline can cost a student money, so an answer without a valid citation is replaced with "I could not find this".
- **Hand-written guides fill gaps.** Some common problems, such as a rejected birth certificate for a social security number, are not covered by Service-Public. Short guides in `data/extra` summarise the official page they link to.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m app.ingest data/sample
pytest
```

The pages in `data/sample` are **made up** for testing. To use the real pages and a model, see [STEPS.md](STEPS.md).

The app works with three model providers:

| Provider | Cost | Notes |
|---|---|---|
| Groq | Free, with daily limits | Fast, about 2 s per answer. Recommended |
| Ollama | Free, runs on your computer | Slow without a good GPU |
| Mistral API | Paid | |

## Search results

| Search | Questions | hit@5 | MRR@5 |
|---|---|---|---|
| BM25 + translation | 30 | 0.80 | 0.625 |

hit@5 is the share of questions where a correct page is in the top 5 results. MRR@5 also rewards putting it near the top.

The 30 test questions are in `eval/questions.jsonl`: 13 were written by an AI and checked by hand, and 17 were written by hand for common student situations. The hand-written ones were written knowing which page answers them, so the score may be a little higher than in real use.

## What fails and why

1. **Related words did not match.** "How do I renew my student visa" was translated with *renouveler*, but the page says *renouvellement*. The search found the first-year section instead of the renewal one, and the answer told students to apply at the prefecture, although renewals are online. A light French stemmer fixed it.
2. **The translation added filler words.** The model wrote *"renouvellement visa étudiant procédure française"*. *Procédure* and *française* matched the wrong sections, so the model found no renewal steps and refused. These words are now ignored, and the prompt asks for short queries.
3. **Keyword search misses different wording.** "My landlord wants a guarantor" searches for *garant*, but the right page is about the *Garantie Visale*. Health insurance and *prime d'activité* questions failed in the same way. 6 of the 30 test questions failed like this, which is the reason for testing search by meaning next.
4. **A correct citation can still hide a wrong fact.** One answer cited the right page but gave the multi-year permit fee (€150) to everyone, although the one-year permit costs €100. The citation check cannot catch this, so the prompt now asks the model to list different cases separately, and answers are checked by hand.

## Project structure

| File | Job |
|---|---|
| `app/ingest.py` | XML pages to text passages, split by section |
| `app/search.py` | BM25 with French stemming, embeddings, hybrid and reranking |
| `app/assistant.py` | Translation, adding the page section, answer, citation check |
| `app/embeddings.py` | Passages to vectors, with resume after a stop |
| `app/llm.py` | Groq, Ollama or Mistral calls, retries, token counting |
| `app/api.py` | Web page, API, usage limits |
| `data/extra/` | Hand-written guides for topics missing from the data |
| `eval/` | Test questions and measurements |
| `tests/` | 33 automated tests |

## Next steps

- Compare BM25, embeddings and hybrid search on the same questions
- Grow the test set to 100 questions, including ones from students who have not seen the pages
- Check 30 full answers by hand against their pages
- Put a demo online

## Data source

Service-Public.gouv.fr / DILA, Licence Ouverte 2.0. The licence terms ask reusers to state these:

- Download page: https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers
- File name: `vosdroits-latest.zip`
- File date: downloaded 16 December 2026

The app loads the 706 pages related to student life, out of 2,991.

Guides in `data/extra` are short summaries written for this project from the official pages they link to. They are not official texts. Each one shows the date it was last checked.