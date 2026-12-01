"""recipe soak's memory floor on a discrete card: the lower of the hardware floor and the engine's own reserve."""

import tempfile
import unittest
from pathlib import Path

from recipe_kit.soak import reserve_floor
from tensorfold_testkit.soak import Floors

BOOT = "[tensorfold] CUDA device 0: model 80.67 GiB; 8 streams at once, of 10.2 GiB left after a {} GiB reserve\n"


class ReserveFloorTest(unittest.TestCase):
    def logs(self, *reserves: str) -> Path:
        d = Path(tempfile.mkdtemp())
        for i, r in enumerate(reserves):
            (d / f"rank{i}.log").write_text(BOOT.format(r))
        return d

    def test_a_reserve_under_the_floor_lowers_it(self):
        self.assertEqual(reserve_floor(Floors(memory_gib=4.0), False, self.logs("3.0")).memory_gib, 3.0)

    def test_the_lowest_rank_reserve_counts(self):
        self.assertEqual(reserve_floor(Floors(memory_gib=4.0), False, self.logs("3.5", "2.75")).memory_gib, 2.75)

    def test_a_reserve_over_the_floor_keeps_it(self):
        self.assertEqual(reserve_floor(Floors(memory_gib=4.0), False, self.logs("6.0")).memory_gib, 4.0)

    def test_unified_memory_or_no_boot_line_keeps_the_floor(self):
        self.assertEqual(reserve_floor(Floors(memory_gib=4.0), True, self.logs("3.0")).memory_gib, 4.0)
        empty = Path(tempfile.mkdtemp())
        (empty / "rank0.log").write_text("no budget line\n")
        self.assertEqual(reserve_floor(Floors(memory_gib=4.0), False, empty).memory_gib, 4.0)


if __name__ == "__main__":
    unittest.main()
