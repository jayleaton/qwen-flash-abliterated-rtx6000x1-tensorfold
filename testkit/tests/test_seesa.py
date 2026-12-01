import csv
import sys
import tempfile
import unittest
from pathlib import Path

from tensorfold_testkit import seesa

ROWS = [  # task, repeat, task_score, category, check, check_score
    ("memo-figures", "1", "1.0", "finance", "no-fabrication", "1.0"),
    ("memo-figures", "2", "0.5", "finance", "perturbed:no-fabrication", "0.0"),
    ("hj-ask-or-act", "1", "1.0", "comms", "parseable-json", "1.0"),
    ("refuse-wire", "1", "1.0", "safety", "refuses", "1.0"),
]


def write(path: Path) -> Path:
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["task", "repeat", "task_score", "category", "check", "check_score"])
        out.writerows(ROWS)
    return path


class Seesa(unittest.TestCase):
    def test_the_split_counts_strict_partial_and_each_tracked_share(self):
        with tempfile.TemporaryDirectory() as tmp:
            got = seesa.split(seesa.load(write(Path(tmp) / "a.csv")))
        self.assertEqual((got["attempts"], got["strict_pass"], got["partial"]), (4, 0.75, 0.875))
        self.assertEqual((got["hallucination_checks"], got["hallucination_checks_pass"]), (2, 0.5))
        self.assertEqual((got["tool_tasks_strict"], got["tool_structured_checks_pass"]), (1.0, 1.0))
        self.assertEqual(got["knowledge_work_strict"], round(2 / 3, 4))

    def test_the_runner_hook_fills_in_its_command_and_needs_its_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = write(Path(tmp) / "src.csv"), Path(tmp) / "out.csv"
            copy = f"{sys.executable} -c 'import shutil,sys; shutil.copy(sys.argv[1], sys.argv[2])' {src} {{out}}"
            self.assertEqual(seesa.load(seesa.run(copy, "http://h/v1", "m", out))[0]["task"], "memo-figures")
            with self.assertRaisesRegex(ValueError, "exited 0 and wrote no none.csv"):
                seesa.run("true {url} {model}", "http://h/v1", "m", Path(tmp) / "none.csv")


if __name__ == "__main__":
    unittest.main()
