"""Unit tests for frozen benchmark artifact registry."""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from xg_core.registry import (  # noqa: E402
    BenchmarkIntegrityError,
    BenchmarkNotFoundError,
    load_benchmark,
)


class RegistryTest(unittest.TestCase):
    def test_load_success_and_contracts(self):
        from xg_core import load_benchmark as top_level_load
        bench = top_level_load()
        self.assertEqual(bench, load_benchmark())
        self.assertIn("predictions_2025", bench.paths)
        self.assertEqual(bench.load_table("placement_2025"), bench.table("placement_2025"))
        self.assertEqual(bench.name, "v1_placement_dc")
        self.assertEqual(bench.version, "1.0.0")
        self.assertEqual(set(bench.schemas), {"model_a", "model_c", "placement", "team_matches"})
        self.assertEqual(len(bench.schemas["model_a"]["columns"]), 122)
        self.assertEqual(len(bench.schemas["model_c"]["columns"]), 95)
        self.assertEqual(len(bench.schemas["placement"]["finishing_data"]["columns"]), 11)
        self.assertEqual(len(bench.schemas["team_matches"]["columns"]), 12)
        self.assertEqual(bench.hyperparameters["model_a"]["selected_rating"],
                         "cand_ga0.04_gd0.04_c0.85")
        self.assertEqual(bench.hyperparameters["placement"]["k1"], 25)
        self.assertEqual(bench.hyperparameters["placement"]["carry"], 1.0)
        self.assertEqual(bench.hyperparameters["score_model"]["rho_placement"],
                         -0.039300823489099544)
        self.assertEqual(bench.hyperparameters["score_model"]["rho_base"],
                         -0.03863170857098721)
        self.assertIn("2024/2025", bench.expected_metrics)
        self.assertIn("2025/2026", bench.expected_metrics)
        self.assertAlmostEqual(
            bench.expected_metrics["2024/2025"]["log_loss"], 0.9826495601757709, places=15)
        self.assertAlmostEqual(
            bench.expected_metrics["2025/2026"]["log_loss"], 0.9951630263644942, places=15)
        self.assertAlmostEqual(
            bench.market_frontier["market"]["log_loss"], 0.9774406425506449, places=15)

    def test_frozen_artifact_row_counts_and_lazy_tables(self):
        bench = load_benchmark()
        expected = {
            "predictions_2025": 3504,
            "benchmark_forecasts_2025": 1752,
            "placement_2025": 3504,
            "placement_2024_inputs": 1751,
        }
        for aid, rows in expected.items():
            table = bench.table(aid)
            self.assertEqual(len(table), rows, aid)
            self.assertIs(table, bench.table(aid), "lazy table should be cached")
        self.assertEqual(bench.table("predictions_2025")[0]["row"], "17954")
        self.assertEqual(bench.table("benchmark_forecasts_2025")[0]["match_id"], "4837112")
        self.assertEqual(len(bench.table("placement_2024_inputs")), 1751)
        ref = bench.read_json("reference_2024")
        self.assertEqual(ref["metrics"]["matches"], 1751)
        self.assertAlmostEqual(ref["metrics"]["log_loss"], 0.9826495601757709, places=15)

    def test_load_with_root_override_and_cwd_independence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc",
                            root / "v1_placement_dc")
            bench = load_benchmark(root=root)
            self.assertEqual(bench.bundle_dir, (root / "v1_placement_dc").resolve())
            direct = load_benchmark(root=root / "v1_placement_dc")
            self.assertEqual(direct.name, "v1_placement_dc")
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                bench = load_benchmark()
                self.assertEqual(len(bench.table("predictions_2025")), 3504)
            finally:
                os.chdir(old_cwd)

    def test_unknown_version_error(self):
        with self.assertRaises(BenchmarkNotFoundError):
            load_benchmark("no_such_release")
        with self.assertRaises(BenchmarkNotFoundError):
            load_benchmark("bad/name")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(BenchmarkNotFoundError):
                load_benchmark("v1_placement_dc", root=Path(tmp) / "missing")

    def test_tamper_detection_same_size_and_size_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc",
                            root / "v1_placement_dc")
            target = root / "v1_placement_dc" / "predictions_2025.csv.gz"
            data = bytearray(target.read_bytes())
            data[0] = ord("Y") if data[0] != ord("Y") else ord("Z")
            target.write_bytes(bytes(data))
            with self.assertRaises(BenchmarkIntegrityError):
                load_benchmark(root=root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc",
                            root / "v1_placement_dc")
            target = root / "v1_placement_dc" / "placement_2025.csv.gz"
            with target.open("ab") as fh:
                fh.write(b"tamper")
            with self.assertRaises(BenchmarkIntegrityError):
                load_benchmark(root=root)

    def test_missing_artifact_and_manifest_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            bundle = root / "v1_placement_dc"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc", bundle)
            (bundle / "placement_2024_inputs.csv.gz").unlink()
            with self.assertRaises(BenchmarkIntegrityError):
                load_benchmark(root=root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            bundle = root / "v1_placement_dc"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc", bundle)
            manifest_path = bundle / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["artifacts"] = [a for a in manifest["artifacts"]
                                     if a["id"] != "schema_model_c"]
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(BenchmarkIntegrityError):
                load_benchmark(root=root)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "artifacts"
            bundle = root / "v1_placement_dc"
            shutil.copytree(ROOT / "artifacts" / "v1_placement_dc", bundle)
            (bundle / "manifest.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(BenchmarkIntegrityError):
                load_benchmark(root=root)


if __name__ == "__main__":
    unittest.main()
