"""The only file that talks to a language model. Everything else can be tested without one.

LLM_PROVIDER=ollama   (default) free, runs on your own computer
LLM_PROVIDER=mistral  the paid Mistral API, needs MISTRAL_API_KEY
"""

import json
import os
import time
import urllib.error
import urllib.request
from contextvars import ContextVar

from mistralai.client import Mistral
from mistralai.client.errors import SDKError

PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULTS = {
    "ollama": ("ministral-3:3b", "bge-m3"),
    "mistral": ("mistral-small-latest", "mistral-embed"),
}
if PROVIDER not in DEFAULTS:
    raise ValueError(f"LLM_PROVIDER must be one of {list(DEFAULTS)}, not {PROVIDER!r}")
CHAT_MODEL = os.getenv("CHAT_MODEL", DEFAULTS[PROVIDER][0])
EMBED_MODEL = os.getenv("EMBED_MODEL", DEFAULTS[PROVIDER][1])


class SetupError(RuntimeError):
    """A problem the owner can fix. Its message is safe to show on the web page."""


# Counts the tokens used by the current question.
usage = ContextVar("usage", default=None)


def start_usage():
    counter = {"input_tokens": 0, "output_tokens": 0, "embed_tokens": 0}
    usage.set(counter)
    return counter


def add_usage(kind, tokens):
    counter = usage.get()
    if counter is not None:
        counter[kind] += tokens or 0


def call_ollama(path, body):
    request = urllib.request.Request(
        OLLAMA_URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise SetupError(f"The model is missing. Run: ollama pull {body['model']}") from error
        raise RuntimeError(f"Ollama error {error.code}: {error.read().decode(errors='replace')}") from error
    except urllib.error.URLError as error:
        raise SetupError("Ollama is not running. Open the Ollama app and try again.") from error


def call_mistral(function, attempts=5):
    """Try again when Mistral is busy (429) or has a server error (5xx)."""
    key = os.getenv("MISTRAL_API_KEY")
    if not key:
        raise SetupError("MISTRAL_API_KEY is not set. See STEPS.md.")
    for attempt in range(attempts):
        try:
            with Mistral(api_key=key, timeout_ms=60_000) as client:
                return function(client)
        except SDKError as error:
            temporary = error.status_code == 429 or error.status_code >= 500
            if not temporary or attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def ask_llm(system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    if PROVIDER == "ollama":
        # num_ctx is how much text the model can read. Reranking sends 20 passages.
        options = {"temperature": 0, "num_ctx": 12288}
        body = {"model": CHAT_MODEL, "messages": messages, "stream": False, "options": options}
        reply = call_ollama("/api/chat", body)
        add_usage("input_tokens", reply.get("prompt_eval_count"))
        add_usage("output_tokens", reply.get("eval_count"))
        return reply["message"]["content"]

    response = call_mistral(
        lambda client: client.chat.complete(model=CHAT_MODEL, temperature=0, messages=messages)
    )
    add_usage("input_tokens", response.usage.prompt_tokens)
    add_usage("output_tokens", response.usage.completion_tokens)
    return response.choices[0].message.content


def embed(texts):
    """Turn a list of texts into a list of vectors."""
    if PROVIDER == "ollama":
        reply = call_ollama("/api/embed", {"model": EMBED_MODEL, "input": texts})
        add_usage("embed_tokens", reply.get("prompt_eval_count"))
        return reply["embeddings"]

    response = call_mistral(lambda client: client.embeddings.create(model=EMBED_MODEL, inputs=texts))
    add_usage("embed_tokens", response.usage.prompt_tokens)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
