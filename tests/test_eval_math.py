from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_suite as suite

HAS_SCIPY = find_spec("scipy") is not None


class DetectionTests(unittest.TestCase):
    def test_ap_precision_envelope(self):
        scores = [0.8, 0.9, 0.7, 0.6, 0.5]
        tp = [True, False, False, True, True]
        self.assertAlmostEqual(suite.compute_ap_all_point(scores, tp, 4), 3 / 4 * 3 / 5)
        self.assertEqual(suite.compute_ap_all_point([1, 0.5], [1, 1], 2), 1.0)
        self.assertEqual(suite.compute_ap_all_point([], [], 2), 0.0)
        self.assertTrue(math.isnan(suite.compute_ap_all_point([], [], 0)))

    def test_matching_by_confidence_and_ultralytics_iou(self):
        gts = {"a": [[0, 0, 10, 10], [2, 0, 12, 10]]}
        preds = {"a": [[0, 0, 10, 10, 0.8], [0, 0, 10, 10, 0.9]]}
        matches = suite.match_detections_greedy(preds, gts)
        np.testing.assert_array_equal(matches.scores, [0.9, 0.8])
        np.testing.assert_array_equal(matches.tp_flags, [True, True])
        check = suite.match_detections_greedy(preds, gts, mode="iou")
        np.testing.assert_array_equal(check.tp_flags, [False, True])
        self.assertEqual(matches.n_gt, 2)
        self.assertEqual(matches.n_images, 1)

    def test_froc_all_slices_and_peak(self):
        gts = {"a": [[0, 0, 10, 10]], "b": [[1, 1, 6, 6]], "c": [], "d": []}
        preds = {"a": [[0, 0, 10, 10, 0.8], [1, 1, 9, 9, 0.7]], "c": [[1, 1, 9, 9, 0.9]]}
        matches = suite.match_detections_greedy(preds, gts)
        self.assertEqual((matches.n_images, matches.n_gt), (4, 2))
        result = suite.compute_froc(*matches, budgets=[0.1, 0.25, 0.45, 4.0])
        self.assertEqual(result["at_budget"], {0.1: 0, 0.25: 0.5, 0.45: 0.5, 4.0: 0.5})
        self.assertEqual(result["peak"], {"sensitivity": 0.5, "fp_per_slice": 0.25})
        self.assertEqual(result["curve"], [(0.25, 0, 0.9), (0.25, 0.5, 0.8), (0.5, 0.5, 0.7)])

    def test_froc_ties_zero_fp_and_empty_predictions(self):
        result = suite.compute_froc([0.9, 0.8, 0.8], [1, 1, 0], 2, 2, [0, 0.2, 0.5, 1])
        self.assertEqual(result["at_budget"], {0: 0.5, 0.2: 0.5, 0.5: 1.0, 1: 1.0})
        self.assertEqual(len(result["curve"]), 2)
        empty = suite.compute_froc([], [], 2, 3)
        self.assertEqual(empty["curve"], [])
        self.assertEqual(empty["peak"], {"sensitivity": 0, "fp_per_slice": 0})
        self.assertFalse(any(empty["at_budget"].values()))

    def test_ece_actual_mean_confidence_and_cutoffs(self):
        self.assertAlmostEqual(suite.compute_ece([0.11, 0.12], [1, 0]), 0.5 - 0.115)
        self.assertAlmostEqual(suite.compute_ece([1, 0.0009, 0.001], [0, 1, 1]), (1 + 0.999) / 2)
        self.assertAlmostEqual(suite.compute_ece([1, 0.91], [0, 1]), 0.455)
        self.assertEqual(suite.compute_ece([0.0001], [1]), 0.0)
        self.assertEqual(suite.compute_ece([], []), 0.0)

    def test_size_filter_ignored_matches_and_unmatched_area(self):
        gts = {"a": [[0, 0, 100, 100], [150, 0, 182, 32]]}
        preds = {"a": [[0, 0, 92, 92, 0.95], [250, 0, 270, 20, 0.9], [150, 0, 182, 32, 0.85]]}
        result = suite.compute_size_stratified_ap50(preds, gts, {"a": (640, 640)})
        self.assertEqual(result["small"], {"n_gt": 0, "ap50": None})
        self.assertEqual(result["medium"], {"n_gt": 1, "ap50": 1.0})
        self.assertEqual(result["large"], {"n_gt": 1, "ap50": 1.0})

    def test_size_priority_and_normalized_boundaries(self):
        gts = {"a": [[0, 0, 192, 96], [0, 0, 180, 90]], "b": [[0, 0, 60, 30]]}
        preds = {"a": [[0, 0, 192, 96, 0.9]], "b": [[80, 80, 140, 110, 0.99], [0, 0, 60, 30, 0.8]]}
        result = suite.compute_size_stratified_ap50(preds, gts, {"a": (1280, 640), "b": (1280, 640)})
        self.assertEqual(result["small"], {"n_gt": 1, "ap50": 0.5})
        self.assertEqual(result["medium"], {"n_gt": 1, "ap50": 1.0})
        self.assertEqual(result["large"], {"n_gt": 1, "ap50": 1.0})


class StatisticsTests(unittest.TestCase):
    def test_holm_order_monotonicity_and_cap(self):
        adjusted = suite.holm_bonferroni([0.03, 0.8, 0.01, 0.025, 0.9])
        np.testing.assert_allclose(adjusted, [0.1, 1, 0.05, 0.1, 1])
        self.assertEqual(suite.holm_bonferroni([]), [])

    def test_welch_and_pooled_effect(self):
        equal = suite.welch_ttest_summary([1, 2, 3], [3, 4, 5])
        self.assertEqual(equal["cohens_d"], -2.0)
        self.assertAlmostEqual(equal["df"], 4.0)
        self.assertAlmostEqual(equal["t_stat"], -math.sqrt(6))
        result = suite.welch_ttest_summary([1, 2, 3], [0, 4])
        self.assertEqual(result["cohens_d"], 0.0)
        result = suite.welch_ttest_summary([2, 3, 4], [0, 4])
        self.assertEqual(result["n_a"], 3)
        self.assertEqual(result["n_b"], 2)
        self.assertAlmostEqual(result["std_b"], math.sqrt(8))
        self.assertAlmostEqual(result["cohens_d"], 1 / math.sqrt(10 / 3))
        self.assertAlmostEqual(result["df"], (1 / 3 + 4) ** 2 / (1 / 18 + 16))
        self.assertIsNone(suite.welch_ttest_summary([1], [2])["t_stat"])
        self.assertIsNone(suite.welch_ttest_summary([1, 1], [2, 2])["cohens_d"])
        self.assertIsNone(suite.welch_ttest_summary([0.1] * 3, [0.3] * 3)["t_stat"])

    @unittest.skipUnless(HAS_SCIPY, "SciPy reference distribution unavailable")
    def test_welch_scipy(self):
        from scipy import stats

        a, b = [0.2, 0.6, 0.8], [0.3, 0.4, 0.2, 0.7]
        result = suite.welch_ttest_summary(a, b)
        ref = stats.ttest_ind(a, b, equal_var=False)
        self.assertAlmostEqual(result["p_value"], ref.pvalue, places=12)
        for key, values in [("ci95_a", a), ("ci95_b", b)]:
            expected = stats.t.interval(0.95, len(values) - 1, loc=np.mean(values), scale=stats.sem(values))
            np.testing.assert_allclose(result[key], expected, atol=1e-12)


class EvaluationTests(unittest.TestCase):
    def test_opt_in_inference_and_empty_validation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "runs" / "yolo11n" / "F2B" / "seed_3"
            (run / "weights").mkdir(parents=True)
            (run / "weights" / "best.pt").touch()
            (run / "manifest.json").write_text(json.dumps({"resolved_args": {"batch": 4, "eval_iou": 0.63}}))
            metrics = dict(map50_95=0.3, map50=0.7, precision=0.8, recall=0.6)
            summary = dict(config_name="yolo11n", direction="F2B", seed=3, status="completed",
                           source_val=metrics, target_test=None, best_weights="/old/runs/yolo11n/F2B/seed_3/weights/best.pt")
            (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            for kind in ("images", "labels"):
                (root / "brain" / kind / "val").mkdir(parents=True)
            Image.new("RGB", (64, 64)).save(root / "brain/images/val/01.jpg")
            (root / "brain/labels/val/01.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
            out = root / "out"
            args = ["--runs-root", str(root / "runs"), "--data-root", tmp, "--out-dir", str(out),
                    "--br35h-dir", "brain"]
            with self.assertRaisesRegex(FileNotFoundError, "--run-inference"):
                suite.main(args)

            class ValidatorStub:
                def __init__(self, weights):
                    self.weights = weights

                def add_callback(self, event, callback):
                    self.callback = callback

                def val(self, **options):
                    assert Path(self.weights).is_file()
                    assert options["batch"] == 4 and options["iou"] == 0.63
                    assert options["save_json"] and options["split"] == "val"
                    self.callback(SimpleNamespace(jdict=[]))
                    return SimpleNamespace(save_dir=Path(options["project"]) / options["name"],
                                           box=SimpleNamespace(map=0, map50=0, mp=0, mr=0))

            with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=ValidatorStub)}), patch.object(
                sys, "path", sys.path.copy()
            ):
                suite.main(args + ["--run-inference"])
            result = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))["runs"][0]
            self.assertEqual(result["n_images"], 1)
            self.assertEqual(result["n_detections"], 0)
            self.assertEqual(result["target_test"]["map50"], 0)
            self.assertEqual(json.loads(Path(result["predictions_json"]).read_text(encoding="utf-8")), [])

    def test_image_ids_and_coco_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.json"
            ids = [1002, "1002", "y501", "1002_jpg.rf.abcdef", 7]
            rows = [{"image_id": i, "bbox": [2, 3, 4, 5], "category_id": 1, "score": 0.9} for i in ids]
            path.write_text(json.dumps(rows), encoding="utf-8")
            sizes = dict.fromkeys(("1002", "y501", "1002_jpg.rf.abcdef", "0007"), (20, 20))
            preds = suite.load_predictions(path, sizes, 0.001)
            self.assertEqual(set(preds), set(sizes))
            self.assertEqual(preds["1002"], [[2, 3, 6, 8, 0.9]] * 2)
            with self.assertRaisesRegex(ValueError, "image_id"):
                suite.load_predictions(path, {}, 0.001)

    def test_end_to_end_seed_tables(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            for direction, name, split in (("B2F", "BrainTumor_detection", "test"), ("F2B", "br35h-simple", "val")):
                images, labels = (root / name / kind / split for kind in ("images", "labels"))
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for i in (1, 2):
                    Image.new("RGB", (100, 100)).save(images / f"{i}.png")
                    (labels / f"{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
                Image.new("RGB", (100, 100)).save(images / "background.png")
                for config, delta in [("yolo11n", 0.0), ("crosstumor_det", 0.1)]:
                    for seed in (0, 1):
                        run = root / "runs" / config / direction / f"seed_{seed}"
                        run.mkdir(parents=True)
                        metrics = dict(map50_95=0.3 + 0.2 * seed + delta, map50=0.7, precision=0.8, recall=0.6)
                        summary = dict(config_name=config, direction=direction, seed=seed, status="completed",
                                       source_val=metrics, target_test=dict(metrics, predictions_json="predictions.json"))
                        (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
                        preds = [{"image_id": 1, "bbox": [40, 40, 20, 20], "score": 0.8, "category_id": 1}]
                        (run / "predictions.json").write_text(json.dumps(preds if seed else []), encoding="utf-8")
            suite.main(["--runs-root", str(root / "runs"), "--data-root", tmp, "--out-dir", str(out)])
            report = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["runs"]), 8)
            self.assertEqual(report["runs"][0]["n_images"], 3)
            self.assertEqual(report["runs"][0]["n_gt"], 2)
            self.assertEqual(len(report["stats_tests"]), 2)
            clinical = report["tables"]["clinical"][0]
            self.assertAlmostEqual(clinical["sens_at_0.5_mean"], 0.25)
            self.assertAlmostEqual(clinical["sens_at_0.5_std"], math.sqrt(0.125))
            self.assertAlmostEqual(clinical["map50_95_mean"], 0.5)
            self.assertAlmostEqual(report["tables"]["main_core"][0]["delta_pct"], 25.0)
            with (out / "table_sizestrat.csv").open(encoding="utf-8") as f:
                self.assertEqual(next(csv.DictReader(f))["small_ap50_mean"], "n/a")
            self.assertIn(r"crosstumor\_det", (out / "tables_generated.tex").read_text(encoding="utf-8"))
            self.assertEqual(len(list(out.glob("*.csv"))), 7)

    def test_swa_filter_and_iou_label(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("images", "labels"):
                (root / "BrainTumor_detection" / kind / "test").mkdir(parents=True)
            Image.new("RGB", (64, 64)).save(root / "BrainTumor_detection/images/test/1.png")
            (root / "BrainTumor_detection/labels/test/1.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            for cfg, m in (("cfg_a", 0.30), ("cfg_b", 0.45), ("cfg_skip", 0.90)):
                run = root / "runs" / cfg / "B2F" / "seed_0"
                (run / "swa_target_eval").mkdir(parents=True)
                metrics = dict(map50_95=m, map50=0.6, precision=0.7, recall=0.5)
                (run / "swa_summary.json").write_text(json.dumps(dict(
                    config_name=cfg, direction="B2F", seed=0, status="completed",
                    swa_weights="weights/swa.pt", source_val=metrics,
                    target_test=dict(metrics, predictions_json="swa_target_eval/predictions.json"),
                )), encoding="utf-8")
                (run / "swa_target_eval/predictions.json").write_text("[]", encoding="utf-8")
            out = root / "out"
            suite.main([
                "--runs-root", str(root / "runs"), "--data-root", tmp, "--out-dir", str(out),
                "--swa", "--configs", "cfg_a", "cfg_b", "--directions", "B2F",
                "--core", "cfg_a", "cfg_b", "--baseline", "cfg_a", "--ours", "cfg_b", "--iou-thr", "0.75",
            ])
            report = json.loads((out / "eval_results.json").read_text(encoding="utf-8"))
            self.assertEqual({r["config"] for r in report["runs"]}, {"cfg_a", "cfg_b"})
            self.assertIn("AP75", (out / "tables_generated.tex").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
