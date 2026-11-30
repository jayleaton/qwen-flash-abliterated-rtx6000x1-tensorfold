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
