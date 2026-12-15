"""The only file that talks to Mistral. Everything else can be tested without a key."""

import os
import time
from contextvars import ContextVar

from mistralai.client import Mistral
from mistralai.client.errors import SDKError

CHAT_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
EMBED_MODEL = os.getenv("MISTRAL_EMBED_MODEL", "mistral-embed")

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


def call_with_retry(function, attempts=5):
    """Try again when Mistral is busy (429) or has a server error (5xx)."""
    key = os.getenv("MISTRAL_API_KEY")
    if not key:
        raise RuntimeError("MISTRAL_API_KEY is not set. See STEPS.md.")
    for attempt in range(attempts):
        try:
            with Mistral(api_key=key, timeout_ms=60_000) as client:
                return function(client)
        except SDKError as error:
            temporary = error.status_code == 429 or error.status_code >= 500
            if not temporary or attempt == attempts - 1:
                raise
            time.sleep(2**attempt)


def ask_mistral(system, user):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    response = call_with_retry(
        lambda client: client.chat.complete(model=CHAT_MODEL, temperature=0, messages=messages)
    )
    add_usage("input_tokens", response.usage.prompt_tokens)
    add_usage("output_tokens", response.usage.completion_tokens)
    return response.choices[0].message.content


def embed(texts):
    """Turn a list of texts into a list of vectors."""
    response = call_with_retry(lambda client: client.embeddings.create(model=EMBED_MODEL, inputs=texts))
    add_usage("embed_tokens", response.usage.prompt_tokens)
    return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
