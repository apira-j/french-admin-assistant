import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import llm
from app.api import Limiter, app, get_assistant
from app.assistant import NO_ANSWER, Assistant
from app.embeddings import build_vectors, load_vectors, normalize
from app.ingest import build_chunks, is_for_students, load_extra, parse_page, split_words
from app.search import BM25Search, EmbeddingSearch, HybridSearch, RerankSearch, tokenize
from eval.make_questions import pick_pages
from eval.run_answers import run, summarize
from eval.run_eval import score


@pytest.fixture
def searcher():
    return BM25Search(build_chunks("data/sample"))


def fake_llm(final_answer):
    """Pretend to be the model: first call translates, second call answers."""
    replies = iter(["aide au logement étudiant", final_answer])
    return lambda system, user: next(replies)


def test_ingest_reads_every_sample_page():
    chunks = build_chunks("data/sample")
    assert len({c["page_id"] for c in chunks}) == 5
    assert chunks[0]["url"].endswith("/F90001")


def test_ingest_reads_zip_and_skips_broken_files(tmp_path):
    path = tmp_path / "feed.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.write("data/sample/F90001.xml", "F90001.xml")
        archive.writestr("broken.xml", "<Publication")
    assert len(build_chunks(path)) == 1


def test_split_words_keeps_all_words():
    assert split_words("a b c d e", 2) == ["a b", "c d", "e"]


def test_tokenize_removes_accents():
    assert tokenize("Étudiant étranger") == ["etudiant", "etrang"]


def test_related_words_match():
    assert tokenize("renouveler") == tokenize("renouvellement")
    assert tokenize("aides financières") == tokenize("aide financière")


def test_search_finds_the_right_page(searcher):
    assert searcher.search("titre de séjour")[0]["page_id"] == "F90002"


def test_search_with_unknown_words_returns_nothing(searcher):
    assert searcher.search("xylophone") == []


def test_answer_with_valid_citation(searcher):
    reply = Assistant(searcher, fake_llm("You can apply online [F90001].")).answer("Housing aid?")
    assert [s["id"] for s in reply["sources"]] == ["F90001"]


@pytest.mark.parametrize("bad", ["NO_ANSWER", "Yes, you can.", "You can [F11111].", "[F90001] [F11111]"])
def test_untrusted_answers_are_refused(searcher, bad):
    reply = Assistant(searcher, fake_llm(bad)).answer("Housing aid?")
    assert reply["answer"] == NO_ANSWER and reply["sources"] == []


def test_score():
    result = score([["A", "B"], ["C"]], [["B"], ["D"]])
    assert result == {"questions": 2, "hit@5": 0.5, "mrr@5": 0.25}


def test_api(searcher):
    app.dependency_overrides[get_assistant] = lambda: Assistant(searcher, fake_llm("Yes [F90001]."))
    try:
        client = TestClient(app)
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/ask", json={"question": "Housing aid?"}).json()["sources"]
        assert client.post("/ask", json={"question": ""}).status_code == 422
    finally:
        app.dependency_overrides.clear()


def fake_embed(texts):
    """Pretend vectors: count a few words."""
    words = ["logement", "sejour", "vitale", "permis", "stage"]
    return [[tokenize(t).count(w) + 0.01 for w in words] for t in texts]


def test_vectors_have_length_one():
    assert np.allclose(np.linalg.norm(normalize([[3, 4], [0, 2]]), axis=1), 1)


def test_vectors_are_saved_and_continue_after_a_stop(tmp_path, searcher, monkeypatch):
    monkeypatch.setattr("app.embeddings.BATCH_SIZE", 2)
    path, calls = tmp_path / "v.npz", []

    def stops_halfway(texts):
        calls.append(len(texts))
        if len(calls) == 2:
            raise ConnectionError
        return fake_embed(texts)

    with pytest.raises(ConnectionError):
        build_vectors(searcher.chunks, stops_halfway, path, save_every=1)
    build_vectors(searcher.chunks, stops_halfway, path, save_every=1)
    assert calls == [2, 2, 2, 1]  # the first batch was not paid for twice
    assert load_vectors(searcher.chunks, path).shape == (5, 5)
    with pytest.raises(RuntimeError):
        load_vectors(searcher.chunks[:3], path)


def make_hybrid(searcher):
    vectors = normalize(fake_embed([c["title"] + " " + c["text"] for c in searcher.chunks]))
    meaning = EmbeddingSearch(searcher.chunks, vectors, fake_embed)
    return HybridSearch([searcher, meaning])


def test_hybrid_search(searcher):
    results = make_hybrid(searcher).search("permis de conduire", 3)
    assert results[0]["page_id"] == "F90004" and len(results) == 3


def test_rerank_uses_the_order_and_keeps_forgotten_results(searcher):
    hybrid = make_hybrid(searcher)
    before = [c["page_id"] for c in hybrid.search("stage", 5)]
    after = [c["page_id"] for c in RerankSearch(hybrid, lambda s, u: "3, 99, 1").search("stage", 5)]
    assert after == [before[2], before[0], before[1], before[3], before[4]]


def test_limiter():
    limiter = Limiter(per_minute=2, per_day=10)
    assert [limiter.allow() for _ in range(3)] == [True, True, False]


def test_home_page():
    assert "French Admin Assistant" in TestClient(app).get("/").text


def test_api_hides_errors(searcher):
    def broken(system, user):
        raise RuntimeError("secret detail")

    app.dependency_overrides[get_assistant] = lambda: Assistant(searcher, broken)
    try:
        response = TestClient(app).post("/ask", json={"question": "Housing aid?"})
        assert response.status_code == 502 and "secret" not in response.text
    finally:
        app.dependency_overrides.clear()


def test_answer_evaluation(searcher):
    rows = [{"question": "Housing aid?"}]
    good = run(Assistant(searcher, fake_llm("Yes [F90001].")), rows, True)
    trick = run(Assistant(searcher, fake_llm("NO_ANSWER")), rows, False)
    summary = summarize(good + trick)
    assert summary["answered when it should"] == summary["refused when it should"] == "1/1"


def test_pick_pages_returns_each_page_once(searcher):
    pages = [c["page_id"] for c in pick_pages(searcher.chunks * 2)]
    assert len(pages) == len(set(pages)) == 5


@pytest.fixture
def fake_ollama(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["model"] == "missing":
                self.send_error(404)
                return
            reply = {"message": {"content": "hello"}, "prompt_eval_count": 7, "eval_count": 2}
            if self.path == "/api/embed":
                reply = {"embeddings": [[1.0, 2.0] for _ in body["input"]], "prompt_eval_count": 3}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    yield
    server.shutdown()
    server.server_close()


def test_ollama_chat_and_embeddings(fake_ollama):
    used = llm.start_usage()
    assert llm.ask_llm("system", "user") == "hello"
    assert len(llm.embed(["a", "b"])) == 2
    assert used == {"input_tokens": 7, "output_tokens": 2, "embed_tokens": 3}


def test_groq(fake_ollama, monkeypatch):
    """First the server is busy, then it answers."""
    usage = {"prompt_tokens": 5, "completion_tokens": 1}
    replies = [429, {"choices": [{"message": {"content": "hi"}}], "usage": usage}]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            assert self.headers["Authorization"] == "Bearer test"
            reply = replies.pop(0)
            self.send_response(reply if reply == 429 else 200)
            self.send_header("retry-after", "0.01")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm, "PROVIDER", "groq")
    monkeypatch.setattr(llm, "GROQ_URL", f"http://127.0.0.1:{server.server_port}")
    assert llm.ask_llm("system", "user") == "hi"
    server.shutdown()
    server.server_close()
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(llm.SetupError, match="GROQ_API_KEY"):
        llm.ask_llm("system", "user")


def test_other_citation_brackets_work(searcher):
    reply = Assistant(searcher, fake_llm("Apply online【F90001】.")).answer("Housing aid?")
    assert reply["sources"][0]["id"] == "F90001" and reply["refused"] is None


def test_missing_ollama_model_gives_the_fix(fake_ollama, monkeypatch):
    monkeypatch.setattr(llm, "CHAT_MODEL", "missing")
    with pytest.raises(llm.SetupError, match="ollama pull missing"):
        llm.ask_llm("system", "user")


def test_web_page_says_when_ollama_is_off(searcher, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(llm, "PROVIDER", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")
    app.dependency_overrides[get_assistant] = lambda: Assistant(searcher, llm.ask_llm)
    try:
        response = TestClient(app).post("/ask", json={"question": "Housing aid?"})
        assert response.status_code == 503 and "Ollama is not running" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_sections_are_not_mixed():
    page = """<Publication ID="F1" spUrl="https://example.org/F1"><title>Carte</title>
      <ListeSituations>
        <Situation><Titre>1re demande</Titre><Texte><Paragraphe>Payez 100.</Paragraphe></Texte></Situation>
        <Situation><Titre>Renouvellement</Titre><Texte><Paragraphe>Renouvellement</Paragraphe>
          <Paragraphe>Payez 200.</Paragraphe></Texte></Situation>
      </ListeSituations>
      <Reference><Titre>Code</Titre><Texte><Paragraphe>Article</Paragraphe></Texte></Reference>
    </Publication>"""
    chunks = parse_page(page.encode())
    assert [c["text"] for c in chunks] == ["1re demande : Payez 100.", "Renouvellement : Payez 200."]
    assert chunks[0]["url"] == "https://example.org/F1"


def test_student_filter():
    assert is_for_students("Étudiant étranger en France")
    assert not is_for_students("Chasse au gibier")


def test_context_adds_the_same_situation_only():
    def chunk(number, situation):
        return {"chunk_id": f"F1-{number}", "page_id": "F1", "situation": situation}

    chunks = [chunk(0, "first"), chunk(1, "renewal"), chunk(2, "renewal"), chunk(3, "renewal")]
    assistant = Assistant(None, None, chunks)
    assert [c["chunk_id"] for c in assistant.add_context([chunks[3]])] == ["F1-1", "F1-2", "F1-3"]
    assert [c["chunk_id"] for c in assistant.add_context([chunks[3]], limit=2)] == ["F1-2", "F1-3"]


def test_birth_certificate_guide_is_found_and_cited():
    chunks = build_chunks("data/sample") + load_extra()
    search = BM25Search(chunks)
    replies = iter(["acte de naissance refusé numéro de sécurité sociale", "Check the translation [A1]."])
    reply = Assistant(search, lambda system, user: next(replies), chunks).answer("My birth certificate was rejected")
    assert reply["sources"][0]["id"] == "A1" and "ameli.fr" in reply["sources"][0]["url"]



def test_filler_words_are_ignored():
    assert tokenize("renouvellement visa étudiant procédure française") == tokenize("renouvellement visa étudiant")


def test_line_numbers_in_citations_are_removed(searcher):
    reply = Assistant(searcher, fake_llm("Apply online [F90001†L2-L4].")).answer("Housing aid?")
    assert reply["answer"] == "Apply online [F90001]." and reply["sources"][0]["id"] == "F90001"


def test_dates_are_ignored_in_search():
    assert tokenize("renouvellement visa étudiant 9 mars 2027") == tokenize("renouvellement visa étudiant")
    assert "125" in tokenize("moto 125")


def test_spaces_inside_citations_are_removed(searcher):
    reply = Assistant(searcher, fake_llm("Apply online [\u202fF90001 ].")).answer("Housing aid?")
    assert reply["answer"] == "Apply online [F90001]."


def test_compressed_copy_is_saved_and_loaded(tmp_path):
    from app.ingest import load_chunks, save_chunks

    path = tmp_path / "chunks.jsonl"
    save_chunks([{"chunk_id": "F1-0", "text": "é"}], path)
    path.unlink()
    assert load_chunks(path) == [{"chunk_id": "F1-0", "text": "é"}]
