"""Replay engine protocol lines with a simulated host memory trace and clock."""
import io
import queue
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from serve.engine.errors import EngineError
from serve.engine.process import ProcessEngine


LOW = "ERR RAM low (1657 MiB free < 2048 MiB guard): request stopped; other programs took 765 MiB since the engine was ready"
CRITICAL = "ERR RAM critical (898 MiB free < 1024 MiB hard floor): request stopped; lower --resident-budget-gib"


class RamRetry(unittest.TestCase):
    def setUp(self):
        self.engine = ProcessEngine("basalt", [], lazy=True)
        self.engine.ram_retry_s = 30
        self.engine.ram_retry_floor_mib = 2048
        self.engine.ended = False
        self.engine.proc = mock.Mock(stdin=io.StringIO())
        self.engine.proc.poll.return_value = None
        self.engine.lines = queue.Queue()
        self.cancel = threading.Event()
        self.now = 0
        self.free = lambda: 2200
        self.cancel.wait = self.advance
        ps = SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=self.free() << 20), Error=RuntimeError)
        self.enterContext(mock.patch.dict("sys.modules", psutil=ps))
        self.enterContext(mock.patch("serve.engine.process.time.monotonic", lambda: self.now))
        self.enterContext(mock.patch("serve.engine.process.gc.collect"))

    def advance(self, seconds):
        self.now += seconds
        return self.cancel.is_set()

    def generate(self, *lines):
        for line in lines:
            self.engine.lines.put(line)
        return self.engine.generate([101, 102], 16, {"temperature": 0}, self.cancel)

    def commands(self):
        return self.engine.proc.stdin.getvalue().splitlines()

    def test_recovery_requires_stable_ram_and_replays_the_same_request_once(self):
        self.free = lambda: 1500 if self.now in (3, 11) or 4 <= self.now <= 8 else 2200
        result = list(self.generate("PP 1 2 5 200", LOW, "T 42", "T 51", "DONE 2 2 5 2 stop"))
        self.assertEqual(result, [None, None, 42, 51])  # progress, heartbeat, then a single answer
        self.assertEqual(self.now, 14)
        self.assertEqual(len(self.commands()), 2)
        self.assertEqual(self.commands()[0], self.commands()[1])

    def test_repeated_pressure_has_one_shared_deadline(self):
        self.engine.ram_retry_s = 5
        with self.assertRaisesRegex(EngineError, "RAM critical"):
            list(self.generate(LOW, CRITICAL))
        self.assertEqual((self.now, len(self.commands())), (5, 2))

    def test_retry_count_is_bounded(self):
        with self.assertRaisesRegex(EngineError, "RAM low"):
            list(self.generate(CRITICAL, LOW, LOW))
        self.assertEqual(len(self.commands()), 3)

    def test_cancel_during_pressure(self):
        self.free = lambda: 500
        run = self.generate(CRITICAL)
        self.assertIsNone(next(run))
        self.cancel.set()
        self.assertEqual(list(run), [])
        self.assertEqual(len(self.commands()), 1)

    def test_partial_output_is_never_replayed(self):
        run = self.generate("T 0", LOW)
        self.assertEqual(next(run), 0)
        with self.assertRaisesRegex(EngineError, "RAM low"):
            next(run)
        self.assertEqual((self.now, len(self.commands())), (0, 1))

    def test_other_errors_and_disabled_recovery_do_not_wait(self):
        with self.assertRaisesRegex(EngineError, "device failure"):
            list(self.generate("ERR device failure"))
        self.engine.ram_retry_s = 0
        with self.assertRaisesRegex(EngineError, "RAM low"):
            list(self.generate(LOW))
        self.assertEqual((self.now, len(self.commands())), (0, 2))
