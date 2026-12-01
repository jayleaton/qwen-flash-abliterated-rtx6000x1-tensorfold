"""Resumed == fresh prompt-cache parity gate on one server running with its shipped prompt cache on."""

from __future__ import annotations

import secrets

from ..client import Client
from . import GateResult

COMPLETIONS = "/v1/completions"
BODY = " ".join(f"segment {i}: harbor basin lumen orbit grove pine quay" for i in range(18))


def cache_parity(client: Client, tokens: int = 32, seed: int = 1234) -> GateResult:
    """Send a fresh salted prompt then immediately repeat it: cache must resume and tokens must match."""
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
    resumed = client.post(COMPLETIONS, req, stream=True)
    if resumed.error or not resumed.token_hash():
        return GateResult("cache_parity", False, f"resumed request failed: {resumed.error or 'no token hash'}")
    if resumed.cached_tokens is not None and resumed.cached_tokens <= (fresh.cached_tokens or 0):
        return GateResult(
            "cache_parity",
            False,
            "prompt cache did not resume on repeat (cached_tokens=0; never run with --prompt-cache-gib 0)",
        )
    f_sha, r_sha = fresh.token_hash(), resumed.token_hash()
    n = min(len(f_sha), len(r_sha))
    if f_sha[:n] != r_sha[:n]:
        return GateResult("cache_parity", False, f"resumed {r_sha[:12]} differs from fresh {f_sha[:12]}")
    hit = f"cached {resumed.cached_tokens} tokens" if resumed.cached_tokens is not None else "resumed"
    return GateResult("cache_parity", True, f"resumed == fresh ({r_sha[:12]}, {hit})")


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
        # Keep the probe slightly under the exact window so prompt + reply fit inside `size`.
        body_words = max(16, size - tokens - 8)
        prompt = salt + " " + " ".join(vocab[i % len(vocab)] for i in range(body_words))
        req = {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "seed": seed, "ignore_eos": True}
        fresh = client.post(COMPLETIONS, req, stream=True)
        if fresh.error or not fresh.token_hash():
            bad.append(f"{size}: fresh failed ({fresh.error or 'no token hash'})")
            continue
        resumed = client.post(COMPLETIONS, req, stream=True)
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
