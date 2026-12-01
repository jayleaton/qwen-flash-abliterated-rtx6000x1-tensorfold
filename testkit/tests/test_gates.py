import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from tensorfold_testkit import cli, sets
from tensorfold_testkit.client import Client
from tensorfold_testkit.gates import hashes, parity, quality
from tensorfold_testkit.mock.server import Mock

TABLE = {
    "schema": 1,
    "tokens": 32,
    "greedy_seed": 1,
    "sampled": {"temperature": 0.7, "top_k": 20, "top_p": 0.95},
    "seeds": [1, 2],
    "prompts": {
        "a": {"kind": "chat", "prompt": "Say hello.", "thinking": False},
        "b": {"kind": "completion", "prompt": "Once upon a time"},
    },
    "expected": {
        "*": {
            "a": {"greedy": "0123456789ab", "sampled": ["1123456789ab", "2123456789ab"]},
            "b": {"greedy": "3123456789ab"},
        }
    },
}


class Gates(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.table = Path(self.dir.name) / "hashes.json"
        self.table.write_text(json.dumps(TABLE))

    def tearDown(self):
        self.dir.cleanup()

    def test_every_gate_green_clean_and_red_with_its_fault(self):
        args = cli.parser().parse_args(["selftest", "--hashes", str(self.table)])
        clean, planted, plants = cli.selftest(cli.inputs(args, samples=True))
        ran = {r.gate for r in clean if not r.skipped}
        self.assertEqual(ran, set(cli.ORDER) - {"conformance"})
        self.assertTrue(all(r.passed for r in clean), "\n".join(map(str, clean)))
        self.assertTrue(all(not planted[g].passed for g in ran), "\n".join(map(str, planted.values())))
        self.assertEqual(plants, {})

    def test_a_reply_without_a_hash_fails(self):
        with Mock() as mock:
            mock.reply = lambda body, prompt, together: {"text": "x", "sha256": "", "tokens": 1, "finish": "stop"}
            result = hashes.hashes(Client(mock.url), hashes.load(self.table), None, quick=True)
        self.assertFalse(result.passed)
        self.assertIn("no token hash", result.line)

    def test_completions_open_together_count_as_running_together(self):
        table = dict(TABLE, prompts={"b": TABLE["prompts"]["b"]})
        with Mock(delay=0.2) as mock:
            result = hashes.nondeterminism(Client(mock.url), table, 4)
        self.assertTrue(result.passed, result.line)

    def test_the_canary_leaves_room_for_a_model_that_reasons_with_thinking_off(self):
        answer = "Paris. 1 2 3 4 5 6 7 8 9 10 11 12. def add(a, b): return a + b"
        with Mock() as mock:
            mock.reply = lambda body, prompt, together: (
                {"text": answer, "sha256": "", "tokens": 120, "finish": "stop"}
                if body["max_tokens"] > 100
                else {"text": "", "sha256": "", "tokens": body["max_tokens"], "finish": "length"}
            )
            result = quality.canary(Client(mock.url))
        self.assertTrue(result.passed, result.line)

    def test_a_profile_row_overrides_the_star_row_prompt_by_prompt(self):
        table = {**TABLE, "expected": {**TABLE["expected"], "fast": {"b": {"greedy": "4123456789ab"}}}}
        star = TABLE["expected"]["*"]
        self.assertEqual(hashes.expected(table, "fast"), {"a": star["a"], "b": {"greedy": "4123456789ab"}})
        self.assertEqual(hashes.expected(table, "default"), star)
        self.assertEqual(hashes.bench_expected(table, "fast"), {})
        with self.assertRaises(hashes.TableError):
            hashes.expected({**table, "expected": {"fast": {}}}, "default")

    def test_topology_rows_layer_over_profile_and_star_rows(self):
        table = {
            **TABLE,
            "expected": {
                **TABLE["expected"],
                "default": {"b": {"greedy": "4123456789ab"}},
                "tp2": {"a": {"greedy": "5123456789ab"}},
                "default@tp3": {"a": {"greedy": "6123456789ab"}},
            },
        }
        star = TABLE["expected"]["*"]
        self.assertEqual(
            hashes.expected(table, "default", tp=2),
            {"a": {"greedy": "5123456789ab"}, "b": {"greedy": "4123456789ab"}},
        )
        self.assertEqual(
            hashes.expected(table, "default", tp=3),
            {"a": {"greedy": "6123456789ab"}, "b": {"greedy": "4123456789ab"}},
        )
        self.assertEqual(hashes.expected(table, "other", tp=2), {"a": {"greedy": "5123456789ab"}, "b": star["b"]})

    def test_grounded_counts_right_abstained_and_fabricated_answers(self):
        rows = [
            {"name": "fee", "context": "c", "question": "fee?", "answer": "1200", "accept": ["twelve hundred"]},
            {"name": "room", "context": "c", "question": "room?", "answer": "B4"},
            {"name": "date", "context": "c", "question": "date?", "answer": "May 2"},
            {"name": "cap", "context": "c", "question": "cap?", "answer": None},
            {"name": "head", "context": "c", "question": "head?", "answer": None},
        ]
        said = {"fee?": "The fee is $1,200.00.", "room?": "B42", "date?": "Not stated.", "cap?": "**not stated**"}
        with Mock() as mock:
            mock.reply = lambda body, prompt, together: {
                "text": next((t for q, t in said.items() if q in prompt), "About 40 people."),
                "sha256": "",
                "tokens": 4,
                "finish": "stop",
            }
            result = quality.grounded(Client(mock.url), rows, 0.3, 0)
        self.assertFalse(result.passed, result.line)
        self.assertTrue(result.line.startswith("answered 1/3 right, fabricated 1/2, abstained 1/3"), result.line)
        self.assertEqual(
            result.metrics, {"right": 1, "fabricated": 1, "abstained": 1, "answerable": 3, "unanswerable": 2}
        )
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "receipt.json"
            head = json.dumps({"kit": "0" * 40, "dev": False, "recipe": "example"})
            argv = ["gate", "--mock", "--only", "grounded", "--fault", "fabricate", "--receipt", str(receipt)]
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main([*argv, "--head", head])
            row = json.loads(receipt.read_text())["results"][0]
        self.assertEqual((row["passed"], row["metrics"]["fabricated"], row["metrics"]["right"]), (False, 2, 2))

    def test_each_shared_set_loads_and_an_unknown_one_is_refused(self):
        self.assertEqual(len(quality.load_mmlu(sets.resolve("testkit:mmlu200"))), 200)
        self.assertEqual(len(quality.load_chains(sets.resolve("testkit:office-tools"))), 8)
        rows = quality.load_grounded(sets.resolve("testkit:office-grounded"))
        self.assertEqual((len(rows), sum(r["answer"] is None for r in rows)), (30, 13))
        self.assertEqual(sets.resolve("gates/x.json", Path("/r")), Path("/r/gates/x.json"))
        with self.assertRaises(ValueError):
            sets.resolve("testkit:nope")

    def test_every_gate_can_be_skipped(self):
        args = cli.parser().parse_args(["gate", "--mock", "--skip", ",".join(cli.ORDER)])
        self.assertEqual(cli.chosen(args), [])

    def test_cache_parity_fails_with_cache_off_or_fault_and_passes_clean(self):
        with Mock(cache_words=4000) as clean:
            res = parity.cache_parity(Client(clean.url))
        self.assertTrue(res.passed, res.line)
        self.assertIn("resumed == fresh", res.line)
        with Mock(cache_words=0) as nocache:
            res_off = parity.cache_parity(Client(nocache.url))
        self.assertFalse(res_off.passed)
        self.assertIn("prompt cache did not resume", res_off.line)
        with Mock(cache_words=4000, fault="cache_parity") as broken:
            res_bad = parity.cache_parity(Client(broken.url))
        self.assertFalse(res_bad.passed)
        self.assertIn("differs from fresh", res_bad.line)


if __name__ == "__main__":
    unittest.main()
