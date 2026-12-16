import importlib.util
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from edgedive.agents import Marker
from edgedive.bandwidth import ScaleProbe, assign, infer_sequence, summarize, throughput
from edgedive.counters import METRICS, ProfileFrame, parse_raw, profile
from edgedive.sources import synthetic

RAW = (
    "==PROF== Collecting\n"
    '"ID","Kernel Name","dram__bytes_write.sum","gpu__time_duration.sum","dram__bytes_read.sum"\n'
    '"","","byte","nsecond","byte"\n'
    '"0","f(a,b)","2,000","10.00","500"\n'
    '"1","g","0","90","500"\n'
)


class CounterTests(unittest.TestCase):
    def test_raw_base_units(self):
        result = parse_raw(RAW)
        self.assertEqual(result["kernels"], 2)
        self.assertEqual(result["read_bytes"], 1000)
        self.assertEqual(result["write_bytes"], 2000)
        self.assertEqual(result["kernel_duration_sum_ns"], 100)
        self.assertEqual(result["kernel_dram_gbps"], 30)

    def test_incomplete_metrics(self):
        for bad in (
            RAW.replace("nsecond", "msecond"),
            RAW.replace("byte", "Kbyte"),
            RAW.replace("2,000", "2,00"),
            RAW.replace("90", "0"),
            RAW.replace("500", "n/a"),
            RAW.replace(METRICS[0], "something_else"),
            RAW + "2,f,200\n",
            RAW + "==ERROR== cannot collect",
            "",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_raw(bad)
        with self.assertRaises(PermissionError):
            parse_raw(RAW + "==ERROR== ERR_NVGPUCTRPERM")

    def test_absent_profiler(self):
        with tempfile.TemporaryDirectory() as tmp, patch("shutil.which", return_value=None):
            result = profile(Path(tmp) / "job", 1, ["--backend", "mini"])
            self.assertEqual(result["status"], "ncu_missing")
            self.assertIsNone(result["read_bytes"])

    def test_permission_denied(self):
        def denied(cmd, **kwargs):
            self.assertIn("--query-metrics", cmd)
            kwargs["stdout"].write("==ERROR== ERR_NVGPUCTRPERM")
            return CompletedProcess(cmd, 1)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("shutil.which", return_value="ncu"),
            patch("subprocess.run", side_effect=denied),
        ):
            result = profile(Path(tmp) / "job", 1, ["--backend", "mini"])
            self.assertEqual(result["status"], "permission_denied")
            for k in ("read_bytes", "write_bytes", "kernel_dram_gbps"):
                self.assertIsNone(result[k])

    def test_cuda_failure_is_distinct_from_counter_permissions(self):
        def unsupported(cmd, **kwargs):
            if "--query-metrics" in cmd:
                return CompletedProcess(cmd, 0)
            kwargs["stdout"].write("cudaGetDeviceCount() Error 36: API call is not supported")
            return CompletedProcess(cmd, 1)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("shutil.which", return_value="ncu"),
            patch("subprocess.run", side_effect=unsupported),
        ):
            result = profile(Path(tmp) / "job", 1, ["--backend", "mini"])
            self.assertEqual(result["status"], "cuda_api_unsupported")
            self.assertIsNone(result["kernel_dram_gbps"])

    def test_profile_command(self):
        def collect(cmd, **kwargs):
            if "--query-metrics" in cmd:
                return CompletedProcess(cmd, 0)
            self.assertEqual(cmd[cmd.index("--profile-from-start") + 1], "off")
            self.assertEqual(cmd[cmd.index("--profile-frame") + 1], "2")
            self.assertEqual(cmd[cmd.index("--frames") + 1], "3")
            root = Path(cmd[-1])
            root.mkdir()
            (root / "summary.json").write_text("{}")
            Path(cmd[cmd.index("--log-file") + 1]).write_text(RAW)
            return CompletedProcess(cmd, 0)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("shutil.which", return_value="ncu"),
            patch("subprocess.run", side_effect=collect),
        ):
            result = profile(Path(tmp) / "job", 2, ["--backend", "mini"])
            self.assertEqual(result["status"], "measured")
            self.assertEqual(result["kernel_dram_gbps"], 30)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_one_request_in_range(self):
        from edgedive.backends import Reference

        backend = Reference()
        with (
            patch.object(backend, "infer", return_value=1),
            patch("torch.cuda.device"),
            patch("torch.cuda.synchronize") as sync,
            patch("torch.cuda.profiler.profile") as scope,
        ):
            model = ProfileFrame(backend, "cuda", 1)
            model.infer(None)
            self.assertEqual(scope.call_count, 0)
            model.infer(None)
            model.infer(None)
            self.assertEqual(scope.call_count, 1)
            self.assertEqual(sync.call_count, 2)


class BandwidthTests(unittest.TestCase):
    def test_foreground_without_probe(self):
        model = Marker(robot=True)
        model.cache = None
        predictions, times, samples, excluded, modes = infer_sequence(model, synthetic(3), 0)
        self.assertEqual(len(predictions), 3)
        self.assertEqual(len(times), 3)
        self.assertEqual((samples, excluded, modes), ([], 0, {"dense": 3}))

    def test_units_and_distribution(self):
        self.assertEqual(throughput(1_000_000, 1_000_000, 2), 1)
        stats = summarize([1, 3], 3_000_000)
        self.assertEqual(stats["aggregate_gbps"], 3)
        self.assertEqual(stats["p50_gbps"], 4)
        for number in (0, -1, float("nan"), float("inf")):
            self.assertRaises(ValueError, throughput, 1, 1, number)
        self.assertRaises(ValueError, summarize, [], 1)

    def test_complete_overlap_only(self):
        samples = [(1, 4, 1), (4, 8, 2), (8, 11, 3), (12, 15, 4), (18, 19, 5)]
        self.assertEqual(assign(samples, [(3, 10), (12, 16)]), [(0, 2), (1, 4)])
        self.assertEqual(assign(samples, []), [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch")
    def test_cuda_if_available(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        probe = ScaleProbe(4, 2)
        self.assertGreater(probe.sample(), 0)
        self.assertEqual(probe.payload, 8 * 2**20)
        probe.validate()
