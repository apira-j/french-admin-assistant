# From zip to live project

The code is finished. These steps produce the real results, which only you can do.

## Choose a model

**Free, on your computer (default):** install [Ollama](https://ollama.com/download), then run:

```bash
ollama pull ministral-3:3b
ollama pull bge-m3
```

With 16 GB of RAM or more, you can try a larger model: `ollama pull ministral-3:8b`, then set `CHAT_MODEL` to `ministral-3:8b`. Say in the README which model your results used.

On a laptop without a good GPU, answers can take minutes. Groq is much faster.

**Free, online:** create a key at [console.groq.com/keys](https://console.groq.com/keys), then set `LLM_PROVIDER` to `groq` and `GROQ_API_KEY` to your key. The free plan has daily limits, so the evaluation may need several days. Questions are sent to Groq. Never push the key to GitHub.

**Mistral API (paid):** set `LLM_PROVIDER` to `mistral` and `MISTRAL_API_KEY` to your key. Never push the key to GitHub.

How to set a value, for example `SEARCH_MODE`:

- Windows Command Prompt: `set SEARCH_MODE=hybrid`
- Windows PowerShell: `$env:SEARCH_MODE="hybrid"`
- Mac or Linux: `export SEARCH_MODE=hybrid`

## 1. Check that it runs

Follow "Try it without a model" in the README, then push to GitHub.

## 2. Load the real pages

Open the [dataset page](https://www.data.gouv.fr/datasets/fiches-pratiques-et-ressources-de-service-public-gouv-fr-particuliers), download "Fiches pratiques et ressources", and put the file in `data/raw/`.

```bash
python -m app.ingest data/raw/vosdroits-latest.zip --students
```

`--students` keeps pages about student life, which makes search and step 3 much faster. Remove it to load every page.

Open 3 pages on the official site and compare them with `data/chunks.jsonl`. Fill in "Data source" in the README.

## 3. Build the vectors

With Ollama this is free but can take hours on a laptop. You can stop it and run it again later: it continues from its last save. With the Mistral API, check the price of `mistral-embed` first and count about 300 tokens per chunk.

```bash
python -m app.embeddings
```

## 4. Make the test questions

```bash
python -m eval.make_questions --count 110
```

Check every line of `eval/questions_draft.jsonl`. Delete or rewrite the bad ones, keep 100, and save as `eval/questions.jsonl`. Model-written questions are easier than real ones, so add some from you and your friends, and say in the README how the set was made.

## 5. Measure

```bash
python -m eval.run_eval --file eval/questions.jsonl --translate --all
python -m eval.run_answers --mode hybrid
```

Paste both results into the README. Check at least 30 answers by hand in `eval/answers_to_check.csv`.

## 6. Run the web page with the best mode

Set `SEARCH_MODE` to `hybrid`, run `uvicorn app.api:app`, and open http://localhost:8000.

## 7. Put it online

Ollama runs on your computer, so an online demo needs Groq or the Mistral API. A free alternative is a short screen recording in the README.

If you switch to the Mistral API, build the vectors again first.

Use any host that runs Docker. Build the image on the computer that has `data/chunks.jsonl` and `data/vectors.npz`, because GitHub does not store those files:

```bash
docker build -t admin-assistant .
docker run -e LLM_PROVIDER=groq -e GROQ_API_KEY -e SEARCH_MODE=bm25 -p 8000:8000 admin-assistant
```

Store the key in the host's secret settings, and set a spending limit in your Mistral account. The app also stops at 10 questions a minute and 200 a day. Change this with `MAX_PER_MINUTE` and `MAX_PER_DAY`.
