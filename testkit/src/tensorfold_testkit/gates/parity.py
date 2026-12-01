"""Resumed == fresh prompt-cache parity gate on one server running with its shipped prompt cache on."""

from __future__ import annotations

import secrets

from ..client import Client
from . import GateResult

COMPLETIONS = "/v1/completions"
BODY = " ".join(f"segment {i}: harbor basin lumen orbit grove pine quay" for i in range(18))


def cache_parity(client: Client, tokens: int = 32, seed: int = 1234) -> GateResult:
    """A fresh salted prompt, then the same prompt twice: the third must resume and every reply's tokens must match.

    A server may keep a raw completion's state only once it has seen the prompt before (TensorFold keeps it on the
    first repeat), so the second request is the one that keeps and the third the one that must resume."""
    salt = secrets.token_hex(8)
    prompt = f"{salt} {BODY}\nSummarize the sequence in a few short words:"
    req = {
        "prompt": prompt,
        "max_tokens": tokens,
        "temperature": 0,
        "seed": seed,
        "ignore_eos": True,
    }
    fresh = client.post(COMPLETIONS, req, stream=True)
    if fresh.error or not fresh.token_hash():
        return GateResult("cache_parity", False, f"fresh request failed: {fresh.error or 'no token hash'}")
    if fresh.cached_tokens:
        return GateResult(
            "cache_parity", False, f"fresh salted prompt was not cold (cached_tokens={fresh.cached_tokens})"
        )
    replies = [fresh]
    for label in ("repeat", "resumed"):
        reply = client.post(COMPLETIONS, req, stream=True)
        if reply.error or not reply.token_hash():
            return GateResult("cache_parity", False, f"{label} request failed: {reply.error or 'no token hash'}")
        replies.append(reply)
    resumed = replies[-1]
    if resumed.cached_tokens is not None and resumed.cached_tokens <= 0:
        return GateResult(
            "cache_parity",
            False,
            "prompt cache did not resume on the second repeat (cached_tokens=0; never run with --prompt-cache-gib 0)",
        )
    f_sha = fresh.token_hash()
    for label, reply in zip(("repeat", "resumed"), replies[1:], strict=True):
        r_sha = reply.token_hash()
        n = min(len(f_sha), len(r_sha))
        if f_sha[:n] != r_sha[:n]:
            return GateResult("cache_parity", False, f"{label} {r_sha[:12]} differs from fresh {f_sha[:12]}")
    hit = f"cached {resumed.cached_tokens} tokens" if resumed.cached_tokens is not None else "resumed"
    return GateResult("cache_parity", True, f"resumed == fresh ({resumed.token_hash()[:12]}, {hit})")


def _probe_words(client: Client, vocab: tuple[str, ...], room: int) -> int:
    """How many probe words fit in `room` tokens, by the server's /tokenize; `room` words when it has none."""

    def count(words: int) -> int | None:
        doc = client.json("/tokenize", {"prompt": " ".join(vocab[i % len(vocab)] for i in range(words))})
        n = doc.get("count") if doc else None
        return n if type(n) is int and n > 0 else None

    sample = min(room, 4096)
    got = count(sample)
    if got is None:
        return room
    words = int(room * sample / got)
    for _ in range(4):  # the ratio drifts a little at the edges: trim until it fits
        got = count(words)
        if got is None or got <= room:
            break
        words -= max(1, int((got - room) * words / got) + 1)
    return max(16, words)


def long_context_probe(
    client: Client,
    sizes: tuple[int, ...] = (262144,),
    tokens: int = 16,
    seed: int = 1234,
) -> GateResult:
    """Probe each long-context target size (e.g. 256K, 1M) and require resumed == fresh parity on the shipped server."""
    vocab = ("harbor", "basin", "lumen", "orbit", "grove", "pine", "quay", "ridge")
    rows, bad = [], []
    for size in sizes:
        salt = secrets.token_hex(8)
        # Keep the probe under the window by the server's own token count, so prompt + reply fit inside `size`.
        body_words = _probe_words(client, vocab, max(16, size - tokens - 32))  # 32: the salt and BOS
        prompt = salt + " " + " ".join(vocab[i % len(vocab)] for i in range(body_words))
        req = {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "seed": seed, "ignore_eos": True}
        fresh = client.post(COMPLETIONS, req, stream=True)
        if fresh.error or not fresh.token_hash():
            bad.append(f"{size}: fresh failed ({fresh.error or 'no token hash'})")
            continue
        # As cache_parity: the repeat keeps a raw completion's state, the second repeat resumes it.
        repeat = client.post(COMPLETIONS, req, stream=True)
        resumed = client.post(COMPLETIONS, req, stream=True) if not repeat.error else repeat
        if resumed.error or not resumed.token_hash():
            bad.append(f"{size}: resumed failed ({resumed.error or 'no token hash'})")
            continue
        f_sha, r_sha = fresh.token_hash(), resumed.token_hash()
        n = min(len(f_sha), len(r_sha))
        if f_sha[:n] != r_sha[:n]:
            bad.append(f"{size}: resumed {r_sha[:12]} differs from fresh {f_sha[:12]}")
        rows.append(
            {
                "size": size,
                "fresh": f_sha[:12],
                "resumed": r_sha[:12],
                "cached_tokens": resumed.cached_tokens,
            }
        )
    passed = bool(sizes) and not bad
    summary = (
        ", ".join(f"{r['size']} ({r['resumed']})" for r in rows)
        if passed
        else "; ".join(bad) or "no long-context sizes configured"
    )
    return GateResult("long_context", passed, summary, rows=rows)
