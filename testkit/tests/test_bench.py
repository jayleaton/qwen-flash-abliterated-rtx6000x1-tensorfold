import json
import tempfile
import unittest
from pathlib import Path

from tensorfold_testkit import bench, receipt


def samples(a: float, b: float, control_end: float = 100.0, b_hash: str = "aa" * 6) -> list[bench.Sample]:
    def s(arm, tps, sha="aa" * 6):
        return bench.Sample(arm, {"decode.code.x1": tps, "cold.8192": 1000.0}, {"decode.code.x1": sha})

    return [s("C", 100), s("A", a), s("B", b, b_hash), s("B", b, b_hash), s("A", a), s("C", control_end)]


class Salt(unittest.TestCase):
    def test_each_salt_is_a_new_prefix_of_the_prompts_own_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "ids.json"
            prompt.write_text(json.dumps(list(range(1000, 1300))))
            runs = [json.loads(bench.salted(prompt, salt, Path(tmp)).read_text()) for salt in ("a-01", "a-02", "a-01")]
        self.assertEqual([r[bench.SALT_TOKENS :] for r in runs], [list(range(1000, 1300))] * 3)
        self.assertTrue(all(set(r[: bench.SALT_TOKENS]) <= set(range(1000, 1300)) for r in runs))
        self.assertNotEqual(runs[0][: bench.SALT_TOKENS], runs[1][: bench.SALT_TOKENS])
        self.assertEqual(runs[0], runs[2])

    def test_avoid_first_prevents_first_token_prefix_collisions_across_cold_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "ids.json"
            prompt.write_text(json.dumps([10, 20, 30, 40, 50, 60, 70, 80]))
            used: set[int] = set()
            firsts = [
                json.loads(bench.salted(prompt, f"s/{k}", Path(tmp), f"s-{k}", avoid_first=used).read_text())[0]
                for k in range(6)
            ]
        self.assertEqual(len(set(firsts)), 6)
        self.assertTrue(set(firsts) <= {10, 20, 30, 40, 50, 60, 70, 80})


class Parity(unittest.TestCase):
    def test_a_resumed_reply_that_differs_from_the_cold_one_is_a_problem(self):
        cold = {"rows": [{"prompt_tokens": 8208, "ttft_s": 2.0, "token_sha256": "ab" * 32}]}
        got = {}
        for qualified in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "cold-8192.json").write_text(json.dumps(cold))
                (Path(tmp) / "parity-8192.json").write_text(json.dumps({"qualified": qualified, "rows": []}))
                got[qualified] = bench.read(Path(tmp), ["cold.8192"], "B").problems
        self.assertEqual(got[True], [])
        self.assertEqual(got[False], ["parity.8192: a resumed reply differs from the cold one"])

    def test_multi_salted_cold_files_take_median_of_first_sight_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Each salted file has a fast first-sight row and a slower repeated keep-save row; only first counts.
            for k, ttft in enumerate((1.0, 0.6, 0.59, 0.61, 0.58)):
                doc = {
                    "rows": [
                        {
                            "phase": "first",
                            "prompt_tokens": 8208,
                            "cached_tokens": 0,
                            "ttft_s": ttft,
                            "token_sha": "aa",
                        },
                        {"phase": "repeated", "prompt_tokens": 8208, "cached_tokens": 0, "ttft_s": 0.95},
                    ]
                }
                (root / f"cold-8192-{k}.json").write_text(json.dumps(doc))
            sample = bench.read(root, ["cold.8192"], "B")
            self.assertEqual(sample.metrics["cold.8192"], round(8208 / 0.6))


class Decide(unittest.TestCase):
    def test_each_verdict(self):
        cases = {
            "no difference": samples(100, 101),
            "better": samples(100, 104),
            "worse": samples(100, 96),
            "void": samples(100, 104, control_end=105),
            "tokens differ": samples(100, 104, b_hash="bb" * 6),
        }
        for word, got in cases.items():
            self.assertEqual(bench.decide(got, "A", "B", 0.03, "C")["verdict"], word)

    def test_arms_of_different_contracts_are_each_held_to_their_own_hashes(self):
        got = samples(100, 104, b_hash="bb" * 6)
        want = {"A": {"decode.code": "aa" * 6}, "B": {"decode.code": "bb" * 6}, "C": {"decode.code": "aa" * 6}}
        self.assertEqual(bench.decide(got, "A", "B", 0.03, "C", want)["verdict"], "better")
        want["B"] = {"decode.code": "cc" * 6}
        verdict = bench.decide(got, "A", "B", 0.03, "C", want)
        self.assertEqual(verdict["verdict"], "tokens differ")
        self.assertEqual({p.split(" ")[0] for p in verdict["problems"]}, {"B"})

    def test_arms_of_one_contract_must_agree_with_each_other(self):
        got = samples(100, 104, b_hash="bb" * 6)
        for same in ({}, {"decode.code": "aa" * 6}):
            verdict = bench.decide(got, "A", "B", 0.03, "C", {"A": same, "B": same, "C": same})
            self.assertEqual(verdict["verdict"], "tokens differ")

    def test_the_control_is_checked_against_the_hashes_it_is_given(self):
        got = samples(100, 104)
        got[0].hashes["decode.code.x1"] = got[-1].hashes["decode.code.x1"] = "dd" * 6
        want = {"A": {"decode.code": "aa" * 6}, "B": {"decode.code": "aa" * 6}, "C": {"decode.code": "aa" * 6}}
        verdict = bench.decide(got, "A", "B", 0.03, "C", want)
        self.assertEqual(verdict["verdict"], "tokens differ")
        self.assertEqual({p.split(" ")[0] for p in verdict["problems"]}, {"C"})

    def test_order(self):
        self.assertEqual(bench.order("A", "B", 2, "C"), ["C", "A", "B", "B", "A", "C"])
        self.assertEqual(bench.order("A", "B", 1, None), ["A", "B"])
        with self.assertRaises(bench.BenchError):
            bench.order("A", "B", 3, None)


class Receipt(unittest.TestCase):
    def test_a_receipt_naming_a_path_or_an_address_is_refused(self):
        head = {"kit": "dev:x", "dev": True, "recipe": "r"}
        with tempfile.TemporaryDirectory() as d:
            path = receipt.write(Path(d) / "r.json", "gate", head, {"results": []})
            self.assertEqual(receipt.verify(path)["kind"], "gate")
            for leak in (
                "/".join(["", "home", "someone", "model"]),
                ".".join(["10", "0", "0", "7"]),
                "http" + "://x.org",
            ):
                with self.assertRaises(receipt.ReceiptError):
                    receipt.write(Path(d) / "r.json", "gate", head, {"results": [leak]})
            receipt.write(Path(d) / "r.json", "gate", head, {"results": ["GET /v1/load never showed two requests"]})


if __name__ == "__main__":
    unittest.main()
