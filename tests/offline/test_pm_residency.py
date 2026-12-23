# SPDX-License-Identifier: MIT
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

tool = Path(__file__).resolve().parents[2] / "tools" / "pm_residency.py"
spec = importlib.util.spec_from_file_location("pm_residency", tool)
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)
GPU = "0000:01:00.0"


class Residency(unittest.TestCase):
    def test_siblings_and_missing_counters(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (GPU, "0000:01:00.1", "0000:02:00.0"):
                power = root / "sys/bus/pci/devices" / name / "power"
                power.mkdir(parents=True)
                (power / "runtime_status").write_text("suspended\n")
            devices, system = pm.snapshot(GPU, root)
            self.assertEqual(set(devices), {GPU, "0000:01:00.1"})
            self.assertEqual(devices[GPU]["power/runtime_status"], "suspended")
            self.assertIsNone(system["system_SLP_S0_us"])

    def test_per_device_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu = root / "proc/driver/nvidia/gpus" / GPU
            gpu.mkdir(parents=True)
            (gpu / "information").write_text("Device Minor: \t 2\n")
            (root / "sys/bus/pci/devices" / GPU / "drm/renderD129").mkdir(parents=True)
            proc = root / "proc/123"
            (proc / "fd").mkdir(parents=True)
            (proc / "comm").write_text("test\n")
            for i, path in enumerate(("nvidia2", "nvidia2", "nvidia-rs-rmapi-gpu2",
                                      "nvidiactl", "nvidia0", "nvidia-uvm",
                                      "dri/renderD128", "dri/renderD129")):
                (proc / "fd" / str(i)).symlink_to("/dev/" + path)
            self.assertEqual(list(pm.visible_clients(GPU, root)), [
                (123, "test", ["/dev/dri/renderD129", "/dev/nvidia-rs-rmapi-gpu2",
                               "/dev/nvidia2"])])

    def test_resume_errors_with_successful_suspend(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sys/bus/pci/devices" / GPU).mkdir(parents=True)
            stats = root / "sys/power/suspend_stats"
            stats.mkdir(parents=True)
            (stats / "success").write_text("7")
            (stats / "failed_resume").write_text("3")
            _, before = pm.snapshot(GPU, root)
            (stats / "success").write_text("8")
            (stats / "failed_resume").write_text("5")
            _, after = pm.snapshot(GPU, root)
            changes = dict(pm.system_deltas(before, after))
            self.assertEqual(changes["suspend_success"], 1)
            self.assertEqual(changes["suspend_failed_resume"], 2)
            self.assertIsNone(changes["suspend_failed_resume_early"])
            self.assertIsNone(changes["system_SLP_S0_us"])

    def test_deltas(self):
        self.assertEqual(pm.delta("17", "17"), 0)
        self.assertEqual(pm.delta("17", "50"), 33)
        for bad in (None, "bad", "0"):
            self.assertIsNone(pm.delta("17", bad))

    def test_only_new_probes_for_target(self):
        def event(bdf, ts, rate):
            msg = (f"nvidia_rs {bdf}: ga10x: pre-GSP tensor speed-select probe "
                   f"(rate, plm, ss0, readout) {rate} ffffffff 88888888 0")
            return json.dumps({"MESSAGE": msg, "__MONOTONIC_TIMESTAMP": str(ts)})

        lines = [event(GPU, 42, 2), event("0000:01:00.1", 50, 2), "bad"]
        self.assertEqual(list(pm.recent_probes(lines, GPU, 42)), [])
        lines += [event(GPU, 60, 1), event(GPU, 90, 2)]
        self.assertEqual(list(pm.recent_probes(lines, GPU, 42)), ["half", "full"])


if __name__ == "__main__":
    unittest.main()
