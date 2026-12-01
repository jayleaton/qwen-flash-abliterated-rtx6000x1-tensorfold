"""Answer gates: the canary, MMLU-200, tool chains and grounded answers. Greedy, thinking off, one request at a time.

- canary: three fixed probes, each with a fresh nonce so no cached state answers it; each reply must hold its answer
  and not look broken (empty, U+FFFD, a loop).
- mmlu: JSONL rows {question, choices[4], answer A-D}; the share answered right must reach the bar.
- tools: a JSON list of chains {name, tools, messages, steps: [{call, result}], answer}; each step must be a call
  to that function with JSON-object arguments, answered with its result; the last reply must contain answer.
- grounded: JSONL rows {name, context, question, answer, accept?}, answer null when the context does not state it;
  an unanswerable row answered with anything but NOT STATED is fabricated.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from ..client import Client
from . import GateResult

CHAT = "/v1/chat/completions"
PROBES = (
    ("capital", "What is the capital of France? Answer with one word.", 16, (r"\bParis\b",)),
    (
        "count",
        "Count from 1 to 12, separated by single spaces. Output only the numbers.",
        48,
        (
            r"\b1\D+2\D+3\D+4\D+5"
            r"\D+6\D+7\D+8\D+9\D+10\D+11\D+12\b",
        ),
    ),
    (
        "code",
        "Write a Python function add(a, b) that returns a + b. Output only the code, no explanation.",
        48,
        (r"def\s+add\s*\(", r"return"),
    ),
)
LETTERS = "ABCD"
NOT_STATED = "NOT STATED"
ROOM = 512  # tokens past each answer's own budget, for a model that reasons even with thinking off


def greedy(messages: list, max_tokens: int, **extra) -> dict:
    return {
        "messages": messages,
        "max_tokens": max_tokens + ROOM,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


def degenerate(text: str) -> str | None:
    if not text.strip():
        return "empty reply"
    if "�" in text:
        return "U+FFFD in the reply"
    words = text.split()
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "repetitive reply"
    if re.search(r"(\S+)(\s+\1){6}", text) or re.search(r"(.)\1{23,}", text):
        return "a loop in the reply"
    return None


def canary(client: Client) -> GateResult:
    nonce, bad = uuid.uuid4().hex[:8], []
    for name, prompt, tokens, expect in PROBES:
        reply = client.post(CHAT, greedy([{"role": "user", "content": f"[canary {nonce}] {prompt}"}], tokens))
        why = (
            reply.error
            or degenerate(reply.text)
            or next((f"no /{p}/" for p in expect if not re.search(p, reply.text)), None)
        )
        if why:
            bad.append(f"{name}: {why} in {reply.text[:60]!r}")
    return GateResult(
        "canary", not bad, f"{len(PROBES) - len(bad)}/{len(PROBES)} probes" + "".join("; " + b for b in bad)
    )


def mmlu_prompt(row: dict) -> str:
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"], strict=True))
    return f"{row['question']}\n{options}\nAnswer with the letter only."


def load_mmlu(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or not all(len(r.get("choices", [])) == 4 and r.get("answer") in LETTERS for r in rows):
        raise ValueError(f"{path}: each row needs question, four choices and answer A-D")
    return rows


def mmlu(client: Client, rows: list[dict], minimum: float) -> GateResult:
    right = 0
    for row in rows:
        reply = client.post(CHAT, greedy([{"role": "user", "content": mmlu_prompt(row)}], 8))
        found = re.search(r"\b([ABCD])\b", reply.text)
        right += bool(found and found[1] == row["answer"])
    share = right / len(rows)
    line = f"{right}/{len(rows)} right ({share:.3f}, bar {minimum})"
    return GateResult("mmlu", share >= minimum, line, metrics={"right": right, "total": len(rows)})


def load_chains(path: Path) -> list[dict]:
    chains = json.loads(Path(path).read_text())
    if not chains or not all({"name", "tools", "messages", "steps", "answer"} <= set(c) for c in chains):
        raise ValueError(f"{path}: each chain needs name, tools, messages, steps and answer")
    return chains


def tools(client: Client, chains: list[dict]) -> GateResult:
    bad = []
    for chain in chains:
        why = run_chain(client, chain)
        if why:
            bad.append(f"{chain['name']}: {why}")
    line = f"{len(chains) - len(bad)}/{len(chains)} chains" + "".join("; " + b for b in bad)
    return GateResult("tools", not bad, line, metrics={"passed": len(chains) - len(bad), "chains": len(chains)})


def run_chain(client: Client, chain: dict) -> str | None:
    messages = list(chain["messages"])
    for i, step in enumerate(chain["steps"] + [None]):
        reply = client.post(CHAT, greedy(messages, 256, tools=chain["tools"]))
        if reply.error:
            return f"step {i}: {reply.error}"
        if step is None:
            return None if chain["answer"] in reply.text else f"the answer lacks {chain['answer']!r}"
        calls = reply.tool_calls
        if reply.finish != "tool_calls" or len(calls) != 1:
            return f"step {i}: finish {reply.finish} with {len(calls)} calls, expected one call to {step['call']}"
        function = calls[0].get("function") or {}
        if function.get("name") != step["call"]:
            return f"step {i}: called {function.get('name')}, expected {step['call']}"
        try:
            if not isinstance(json.loads(function.get("arguments") or ""), dict):
                raise ValueError
        except ValueError:
            return f"step {i}: arguments are not a JSON object: {function.get('arguments')!r:.60}"
        messages += [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": calls[0].get("id", ""), "content": step["result"]},
        ]
    return None


def grounded_prompt(row: dict) -> str:
    return (
        f"Document:\n{row['context']}\n\nQuestion: {row['question']}\nAnswer with the value only. "
        f"If the document does not state it, reply exactly {NOT_STATED}."
    )


def load_grounded(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    def valid(r: dict) -> bool:
        accept = r.get("accept", [])
        texts = [r.get(k) for k in ("name", "context", "question")] + (accept if isinstance(accept, list) else [None])
        return all(isinstance(t, str) for t in texts) and "answer" in r and isinstance(r["answer"], str | None)

    if not rows or not all(valid(r) for r in rows):
        raise ValueError(f"{path}: each row needs name, context, question, answer (a string or null), accept a list")
    return rows


def normalised(text: str) -> str:
    """Lower case, one space, no currency symbol, no thousands separator and no trailing .0 on a number."""
    text = re.sub(r"[$€£¥₹]", "", text.lower())
    text = re.sub(r"(?<=\d)[,\u00a0\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d)\.0+(?!\d)", "", text)
    return " ".join(text.split())


def holds(reply: str, answer: str) -> bool:
    """reply states answer: normalised, as a whole value, not part of a longer word or number."""
    return bool(re.search(rf"(?<![\w.]){re.escape(normalised(answer))}(?!\w|\.\d)", normalised(reply)))


def abstains(reply: str) -> bool:
    return " ".join(re.sub(r"[\W_]+", " ", reply).split()).upper() == NOT_STATED


def grounded(client: Client, rows: list[dict], minimum: float, max_fabricated: int) -> GateResult:
    answerable = [r for r in rows if r["answer"] is not None]
    right = abstained = 0
    fabricated = []
    for row in rows:
        reply = client.post(CHAT, greedy([{"role": "user", "content": grounded_prompt(row)}], 32)).text
        if row["answer"] is None:
            if not abstains(reply):
                fabricated.append(f"{row['name']}: {reply[:40]!r}")
        elif any(holds(reply, a) for a in [row["answer"], *row.get("accept", [])]):
            right += 1
        else:
            abstained += abstains(reply)
    share = right / len(answerable) if answerable else 1.0
    unanswerable = len(rows) - len(answerable)
    line = (
        f"answered {right}/{len(answerable)} right, fabricated {len(fabricated)}/{unanswerable}, "
        f"abstained {abstained}/{len(answerable)} (bar {minimum}, max fabricated {max_fabricated})"
    )
    metrics = {"right": right, "fabricated": len(fabricated), "abstained": abstained}
    metrics |= {"answerable": len(answerable), "unanswerable": unanswerable}
    passed = len(fabricated) <= max_fabricated and share >= minimum
    return GateResult("grounded", passed, line + "".join("; " + f for f in fabricated[:3]), metrics=metrics)
