"""Shared text transport. Cache only validated replies, never headers."""
import hashlib
import json
import logging
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Client:
    def __init__(self, directory, key, model, base_url, protocol, budget=None, replay=False):
        root = urlsplit(base_url)
        if (
            root.scheme != "https"
            or not root.hostname
            or root.username
            or root.query
            or root.fragment
        ):
            raise ValueError("Invalid HTTPS API root")
        if protocol not in ("chat", "messages"):
            raise ValueError("Expected messages or chat")
        self.model = model
        self.messages = protocol == "messages"
        self.url = base_url.rstrip("/") + ("/messages" if self.messages else "/chat/completions")
        self.cache = Path(directory)
        self.guard = threading.Lock()
        self.locks = {}
        self.budget, self.replay = budget, replay
        self.attempts = self.hits = 0
        self.stop = threading.Event()
        headers = {"Authorization": "Bearer " + key}
        if self.messages:
            headers.update({"x-api-key": key, "anthropic-version": "2023-06-01"})
        self.http = httpx.Client(timeout=180, headers=headers)

    def ask(self, stage, system, prompt, tokens=4096, temperature=0, check=str.strip):
        body = dict(
            model=self.model,
            temperature=temperature,
            max_tokens=tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if self.messages:
            body["system"] = system
        else:
            body["messages"].insert(0, {"role": "system", "content": system})
        key = digest([self.url, stage, body])
        path = self.cache / (key + ".json")
        with self.guard:
            lock = self.locks.setdefault(key, threading.Lock())
        with lock:
            if path.exists():
                output = check(read(path)["output"])
                with self.guard:
                    self.hits += 1
                logging.info("cache %s %s", stage, key[:10])
                return output
            if self.replay:
                raise RuntimeError(f"Missing cached {stage}")
            for retry in range(3):
                with self.guard:
                    if self.stop.is_set() or (
                        self.budget is not None and self.attempts >= self.budget
                    ):
                        raise RuntimeError("Stopped or request budget exhausted")
                    self.attempts += 1
                    logging.info("request %d %s %s", self.attempts, stage, key[:10])
                start = time.monotonic()
                reason = ""
                try:
                    response = self.http.post(self.url, json=body)
                    status = response.status_code
                    if status != 200:
                        if status in (408, 429) or status >= 500:
                            reason = f"HTTP {status}"
                            raise ValueError
                        self.stop.set()
                        raise RuntimeError(f"{stage} HTTP {status}")
                    packet = response.json()
                    if packet.get("model") and packet["model"] != self.model:
                        self.stop.set()
                        raise RuntimeError(f"{stage} returned a different model")
                    if self.messages:
                        reason = packet.get("stop_reason")
                        raw = "".join(b["text"] for b in packet["content"] if b["type"] == "text")
                    else:
                        choice = packet["choices"][0]
                        reason = choice.get("finish_reason")
                        raw = choice["message"]["content"]
                    if not raw.strip() or reason in ("length", "max_tokens", "content_filter"):
                        raise ValueError
                    output = check(raw.strip())
                except (
                    httpx.TransportError,
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    AttributeError,
                ) as exc:
                    logging.warning("%s %s %s", stage, type(exc).__name__, reason)
                    if retry == 2:
                        raise RuntimeError(f"{stage} failed after 3 attempts ({reason})") from None
                    time.sleep(2 ** (retry + 1))
                    continue
                save(
                    path,
                    dict(
                        stage=stage,
                        output=raw.strip(),
                        model=packet.get("model"),
                        usage=packet.get("usage"),
                        seconds=round(time.monotonic() - start, 2),
                    ),
                )
                return output
