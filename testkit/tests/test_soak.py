import unittest
from unittest import mock

from tensorfold_testkit import soak


class Quiet(unittest.TestCase):
    def test_a_probe_waits_for_the_server_to_finish_what_a_client_left(self):
        loads = [{"running": 1, "waiting": 0}, {"running": 1, "waiting": 1}, {"running": 0, "waiting": 0}]
        with mock.patch.object(soak, "load", side_effect=loads) as polled, mock.patch.object(soak.time, "sleep"):
            soak.Soak("http://stand-in", "m", soak.Options()).quiet()
        self.assertEqual(polled.call_count, 3)

    def test_a_server_without_a_load_endpoint_is_not_waited_on(self):
        with mock.patch.object(soak, "load", return_value={}) as polled:
            soak.Soak("http://stand-in", "m", soak.Options()).quiet()
        self.assertEqual(polled.call_count, 1)


class Meter(unittest.TestCase):
    def read(self, gpus, stdout):
        done = mock.Mock(stdout=stdout)
        with mock.patch.object(soak.subprocess, "run", return_value=done) as run:
            out = soak.meter(False, gpus)()
        return run.call_args.args[0], out

    def test_the_soaked_gpus_alone_set_the_free_memory(self):
        argv, out = self.read(["1"], "90000, 97887, 60, 600\n")
        self.assertEqual(argv[1:3], ["-i", "1"])
        self.assertEqual(out["free_gib"], round((97887 - 90000) / 1024, 2))

    def test_without_gpus_every_device_is_read_and_the_fullest_sets_the_floor(self):
        argv, out = self.read(None, "94700, 97887, 60, 600\n90000, 97887, 61, 600\n")
        self.assertNotIn("-i", argv)
        self.assertEqual(out["free_gib"], round((97887 - 94700) / 1024, 2))
        self.assertEqual(out["temp_c"], 61)
