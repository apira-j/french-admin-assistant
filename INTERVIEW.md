# Understand it before you put it on your CV

Read the files in this order: `ingest`, `search`, `assistant`, `embeddings`, `llm`, `api`.

**Why translate the question?** BM25 matches exact words. An English question shares almost no words with a French page.

**Why use both BM25 and embeddings?** BM25 is good at exact terms such as "Visale" or a form number. Embeddings find the same meaning in different words. They make different mistakes, so merging them can help. Your results table shows whether it did.

**Why reciprocal rank fusion?** BM25 scores and cosine scores have different scales, so you can't add them. RRF uses ranks only: 1 / (60 + rank).

**What does reranking cost?** One more model call per question, so more time and tokens. Use it only if your table shows it is worth it.

**What does hit@5 miss?** It checks that a right page is in the top 5. It doesn't check its position (MRR does) or whether the final answer is correct.

**How do you limit invented answers?** The model sees only the retrieved pages, must cite them, and is refused if it cites nothing or an unknown page. It can still misread a real page, which is why answers are checked by hand.

**Why no vector database?** A few thousand pages fit in memory, and a NumPy dot product is fast enough. With millions of chunks, I would use an approximate index.

**What would you improve?** Split pages by section instead of every 180 words, check each sentence against its source, and refresh the data automatically.

## Prove it to yourself

Do these without help:

1. Delete `HybridSearch` and write it again from memory.
2. Add a test for a page with no paragraphs.
3. Change the chunk size to 100 and 300, rebuild the vectors and compare the results.
4. Explain one wrong answer from start to finish.
