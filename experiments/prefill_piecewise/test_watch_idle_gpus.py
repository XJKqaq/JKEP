"""CPU checks for the watcher: never launch against busy, missing or unknown GPUs."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.prefill_piecewise import watch_idle_gpus as watcher


def response(value):
    return subprocess.CompletedProcess([], 0, stdout=value, stderr="")


class WatcherTests(unittest.TestCase):
    def test_idle_needs_all_cards_and_no_compute_process(self):
        inventory = "0, GPU-a, 18, 0\n1, GPU-b, 17, 0\n"
        for processes, expected in (("", True), ("GPU-b, 1234\n", False)):
            with patch.object(watcher.subprocess, "run", side_effect=[response(inventory), response(processes)]):
                self.assertEqual(watcher.query_gpus([0, 1], 100, 5)["idle"], expected)
        with patch.object(watcher.subprocess, "run", side_effect=[response(inventory), response("")]):
            self.assertFalse(watcher.query_gpus([0, 1, 2], 100, 5)["idle"])

    def test_query_failure_and_unknown_utilization_are_busy(self):
        for answer in (subprocess.TimeoutExpired("nvidia-smi", 10), response("0, GPU-a, 18, N/A\n")):
            with patch.object(watcher.subprocess, "run", side_effect=[answer]):
                result = watcher.query_gpus([0], 100, 5)
                self.assertFalse(result["idle"])
                self.assertIn("error", result)

    def test_memory_and_utilization_limits(self):
        for memory, utilization in ((101, 0), (18, 6)):
            with patch.object(watcher.subprocess, "run", side_effect=[
                response(f"0, GPU-a, {memory}, {utilization}\n"), response("")
            ]):
                self.assertFalse(watcher.query_gpus([0], 100, 5)["idle"])

    def test_wait_then_launch_exactly_once_and_store_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            marker = directory / "ran.txt"
            snapshots = [dict(idle=False, checked_at="t0"), dict(idle=True, checked_at="t1"),
                         dict(idle=True, checked_at="t2"), dict(idle=True, checked_at="t3")]
            command = [sys.executable, "-c", "import pathlib,sys;pathlib.Path(sys.argv[1]).write_text('one');print('done')", str(marker)]
            with (patch.object(watcher, "query_gpus", side_effect=snapshots) as probe,
                  contextlib.redirect_stdout(io.StringIO())):
                result = watcher.main(["--gpus", "0,1", "--state-dir", str(directory / "state"),
                                       "--cwd", str(directory), "--poll-seconds", "0.001", "--", *command])
            self.assertEqual(result, 0)
            self.assertEqual(probe.call_count, 4)
            self.assertEqual(marker.read_text(), "one")
            state = json.loads((directory / "state/status.json").read_text())
            self.assertEqual(state["status"], "completed")
            self.assertEqual(state["exit_code"], 0)
            self.assertFalse(state["restored_holder"])
            self.assertIn("done", (directory / "state/benchmark.log").read_text())

    def test_failed_benchmark_is_recorded_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with (patch.object(watcher, "query_gpus", return_value=dict(idle=True, checked_at="t")) as probe,
                  contextlib.redirect_stdout(io.StringIO())):
                result = watcher.main(["--state-dir", str(directory / "state"), "--cwd", str(directory),
                                       "--idle-samples", "1", "--poll-seconds", "0.001", "--",
                                       sys.executable, "-c", "raise SystemExit(7)"])
            self.assertEqual(result, 7)
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(json.loads((directory / "state/status.json").read_text())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
