"""Thin, cached wrappers around the four API providers.

Every response is stored under cache/ keyed by a hash of the full request
(model, messages, decoding parameters, sample index), so a re-run reproduces
the same inputs without new calls and the stored inputs can be audited
(Appendix B.3 counts were taken "from the stored inputs").
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from .config import CACHE_DIR

_PROVIDERS = {
    # name: (base_url, api-key env var)
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "openai": (None, "OPENAI_API_KEY"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
}


def provider_for(model: str) -> str:
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("grok"):
        return "xai"
    if model.startswith("gpt"):
        return "openai"
    return "openrouter"


def _key(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class LLM:
    def __init__(self, model: str, cache_dir: Path = CACHE_DIR, max_retries: int = 6):
        self.model = model
        self.provider = provider_for(model)
        self.cache = cache_dir / self.provider
        self.cache.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        self._client = None

    # -- client construction is lazy so tests and offline stages need no keys
    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
        else:
            from openai import OpenAI
            base, env = _PROVIDERS[self.provider]
            self._client = OpenAI(base_url=base, api_key=os.environ[env])
        return self._client

    def chat(self, messages: list[dict], *, temperature: float = 0.0,
             top_p: float | None = None, max_tokens: int = 1024,
             seed: int | None = None, sample: int = 0) -> str:
        """Return the text of one completion. `sample` distinguishes repeated
        draws of the same request (the 5-sample detection vote)."""
        payload = dict(model=self.model, messages=messages, temperature=temperature,
                       top_p=top_p, max_tokens=max_tokens, seed=seed, sample=sample)
        path = self.cache / f"{_key(payload)}.json"
        if path.exists():
            return json.loads(path.read_text())["text"]

        text = self._call_with_retry(messages, temperature, top_p, max_tokens, seed)
        path.write_text(json.dumps({"request": payload, "text": text}, ensure_ascii=False))
        return text

    def _call_with_retry(self, messages, temperature, top_p, max_tokens, seed):
        delay = 2.0
        for attempt in range(self.max_retries):
            try:
                return self._call(messages, temperature, top_p, max_tokens, seed)
            except Exception as exc:  # network / rate limit / 5xx
                if attempt == self.max_retries - 1:
                    raise
                print(f"[{self.model}] {type(exc).__name__}: retry in {delay:.0f}s")
                time.sleep(delay)
                delay *= 2

    def _call(self, messages, temperature, top_p, max_tokens, seed):
        client = self._get_client()
        if self.provider == "anthropic":
            kw = dict(model=self.model, max_tokens=max_tokens, messages=messages,
                      temperature=temperature)
            if top_p is not None:
                kw["top_p"] = top_p
            resp = client.messages.create(**kw)
            return "".join(b.text for b in resp.content if b.type == "text").strip()
        kw = dict(model=self.model, messages=messages, temperature=temperature,
                  max_tokens=max_tokens)
        if top_p is not None:
            kw["top_p"] = top_p
        if seed is not None:
            kw["seed"] = seed
        resp = client.chat.completions.create(**kw)
        return (resp.choices[0].message.content or "").strip()

    def ask(self, prompt: str, **kw) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kw)


def parse_json(text: str):
    """Parse a JSON value from a model reply, tolerating ``` fences and
    leading/trailing prose. Raises ValueError if nothing parses."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t[3:]
        t = t.rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_, close in (("[", "]"), ("{", "}")):
        i, j = t.find(open_), t.rfind(close)
        if i != -1 and j > i:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in reply: {text[:200]!r}")
