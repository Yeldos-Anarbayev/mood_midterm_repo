"""
MSITM 5134 — Management of Organizational Data (Endterm II, Group 9)
Mandatory Automated Model & System Tests (`tests_endterm_group9.py`)

Covers the three required verification domains:
  1. Data Quality & Zero-Leakage (split isolation, train-only preprocessing,
     target-column invariance, validation-only lookup, disjoint test batches).
  2. Functional Validity, Reproducibility & MAPE-K Self-Adaptation (deterministic
     seeds, strict causal isolation without current-batch labels, >=1 structured
     adaptation event with trigger/previous_state/action/new_state/outcome,
     and persisted JSON/CSV/SQLite/figure artifacts).
  3. Inference Performance & Cost Reduction (adaptive policy outperforms both
     corrected baseline and adaptation-disabled MLP on aggregate decision cost
     and missed defects, with sub-50ms per-batch inference latency).
"""

from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from endterm_data import (
    DB_PATH,
    OUTPUTS_DIR,
    generate_prevalence_shift_batches,
    load_clean_splits,
    verify_zero_leakage,
)
from endterm_group9_pipeline import (
    C_FN,
    C_FP,
    DEFAULT_REPLAY_REGIMES,
    FIGURES_DIR,
    SEED,
    AdaptiveCostController,
    fit_feature_pipeline,
    predict_probabilities,
    train_weighted_logreg,
    train_weighted_mlp,
    transform_features,
)


class TestDataQualityAndZeroLeakage(unittest.TestCase):
    """Check 1: Data Quality, Split Independence, and Zero Target/Feature Leakage."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.val_df, cls.test_df = load_clean_splits()

    def test_splits_zero_hash_commit_and_sample_overlap(self) -> None:
        audit = verify_zero_leakage(self.train_df, self.val_df, self.test_df)
        self.assertTrue(audit["all_zero_leakage_passed"])
        for pair in audit["pairwise"]:
            self.assertEqual(pair["sample_overlap"], 0)
            self.assertEqual(pair["hash_overlap"], 0)
            self.assertEqual(pair["commit_overlap"], 0)

    def test_preprocessing_fits_only_on_train_and_ignores_target_columns(self) -> None:
        # Fitting on val_df must be rejected explicitly
        with self.assertRaises(ValueError):
            fit_feature_pipeline(self.val_df.head(100))

        # Fit on a small train slice and verify test transform is invariant to label/status/cwe mutation
        train_sub = self.train_df.head(400).copy()
        test_sub = self.test_df.head(80).copy()
        pipe = fit_feature_pipeline(train_sub, n_svd=32, seed=SEED)

        X_orig = transform_features(pipe, test_sub)
        test_mutated = test_sub.copy()
        test_mutated["label"] = 1 - test_mutated["label"]
        test_mutated["status"] = "MUTATED_STATUS"
        test_mutated["partition_code"] = "P9"
        test_mutated["cwe_id"] = "CWE-999"
        X_mut = transform_features(pipe, test_mutated)

        np.testing.assert_allclose(X_orig, X_mut, atol=1e-7)

    def test_validation_lookup_uses_val_only_and_batches_are_disjoint(self) -> None:
        lookup_path = OUTPUTS_DIR / "endterm_validation_lookup.json"
        self.assertTrue(lookup_path.is_file())
        lookup = json.loads(lookup_path.read_text(encoding="utf-8"))
        self.assertEqual(lookup["source_split"], "val_only")
        self.assertEqual(lookup["n_val_samples"], len(self.val_df))
        self.assertEqual(lookup["c_fn"], C_FN)
        self.assertEqual(lookup["c_fp"], C_FP)

        batches = generate_prevalence_shift_batches(
            test_df=self.test_df,
            regimes=DEFAULT_REPLAY_REGIMES,
            disjoint=True,
            seed=SEED,
            train_df=self.train_df,
            val_df=self.val_df,
        )
        seen_ids: set[str] = set()
        test_ids = set(self.test_df["sample_id"])
        forbidden_ids = set(self.train_df["sample_id"]) | set(self.val_df["sample_id"])
        for b in batches:
            sids = set(b["df"]["sample_id"])
            self.assertTrue(sids.issubset(test_ids))
            self.assertTrue(sids.isdisjoint(forbidden_ids))
            self.assertTrue(sids.isdisjoint(seen_ids))
            seen_ids.update(sids)


class TestFunctionalValidityAndAdaptation(unittest.TestCase):
    """Check 2: Functional Validity, Deterministic Reproducibility & MAPE-K Adaptation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train_df, cls.val_df, cls.test_df = load_clean_splits()

    def test_weighted_mlp_and_logreg_reproducibility(self) -> None:
        tr_sub = self.train_df.head(500).copy()
        va_sub = self.val_df.head(200).copy()
        pipe = fit_feature_pipeline(tr_sub, n_svd=32, seed=SEED)
        X_tr = transform_features(pipe, tr_sub)
        X_va = transform_features(pipe, va_sub)
        y_tr = tr_sub["label"].to_numpy(dtype=int)
        y_va = va_sub["label"].to_numpy(dtype=int)

        lr1 = train_weighted_logreg(X_tr, y_tr, seed=SEED)
        lr2 = train_weighted_logreg(X_tr, y_tr, seed=SEED)
        p_lr1, _ = predict_probabilities(lr1, X_va)
        p_lr2, _ = predict_probabilities(lr2, X_va)
        np.testing.assert_allclose(p_lr1, p_lr2, atol=1e-7)

        mlp1, _ = train_weighted_mlp(X_tr, y_tr, X_va, y_va, pos_weight=6.0, epochs=4, seed=SEED)
        mlp2, _ = train_weighted_mlp(X_tr, y_tr, X_va, y_va, pos_weight=6.0, epochs=4, seed=SEED)
        p_m1, _ = predict_probabilities(mlp1, X_va)
        p_m2, _ = predict_probabilities(mlp2, X_va)
        np.testing.assert_allclose(p_m1, p_m2, atol=1e-6)
        self.assertTrue(np.all((p_m1 >= 0.0) & (p_m1 <= 1.0)))

    def test_mapek_causal_isolation_and_adaptation_events(self) -> None:
        lookup = json.loads((OUTPUTS_DIR / "endterm_validation_lookup.json").read_text(encoding="utf-8"))
        ctrl = AdaptiveCostController(
            lookup_table=lookup,
            dataset_version="test-version",
            dataset_sha256="test-sha",
            initial_band="low",
        )
        probs = np.array([0.10, 0.25, 0.55, 0.80])
        # Prediction on Batch 1 cannot take labels; runs solely on current state ('low')
        pred_b1, thr_b1, _ = ctrl.predict_batch(probs)
        self.assertEqual(thr_b1, lookup["bands"]["low"]["optimal_threshold"])
        self.assertEqual(pred_b1.tolist(), [0, 0, 1, 1])

        # Delayed feedback from Batch 1 (~2.5% positive) -> no shift
        ev1 = ctrl.observe_delayed_feedback(1, "B1_low", np.array([0] * 39 + [1]), 10.0)
        self.assertIsNone(ev1)

        # Batch 2 arrives under low threshold (blind to Batch 2 labels!)
        _, thr_b2, _ = ctrl.predict_batch(probs)
        self.assertEqual(thr_b2, lookup["bands"]["low"]["optimal_threshold"])

        # Delayed feedback from completed Batch 2 (~45% positive) -> triggers low -> high
        ev2 = ctrl.observe_delayed_feedback(2, "B2_high", np.array([1] * 9 + [0] * 11), 40.0)
        self.assertIsNotNone(ev2)
        assert ev2 is not None
        for required_key in ("trigger", "previous_state", "action", "new_state", "outcome"):
            self.assertIn(required_key, ev2)
            self.assertTrue(len(str(ev2[required_key])) > 0)
        self.assertEqual(ctrl.current_band, "high")
        self.assertEqual(ctrl.current_threshold, lookup["bands"]["high"]["optimal_threshold"])

    def test_persisted_artifacts_and_sqlite_tables(self) -> None:
        for fp in [
            OUTPUTS_DIR / "endterm_group9_metrics.json",
            OUTPUTS_DIR / "endterm_adaptation_log.json",
            OUTPUTS_DIR / "endterm_batch_comparison.csv",
            OUTPUTS_DIR / "endterm_validation_lookup.json",
            FIGURES_DIR / "fig_endterm1_cost_thresholds.png",
            FIGURES_DIR / "fig_endterm2_model_pr_roc.png",
            FIGURES_DIR / "fig_endterm3_adaptive_batch_replay.png",
            FIGURES_DIR / "fig_endterm4_confusion_cost_tradeoff.png",
        ]:
            self.assertTrue(fp.is_file(), f"Missing artifact: {fp}")
            self.assertGreater(fp.stat().st_size, 0, f"Empty artifact: {fp}")

        adapt_log = json.loads((OUTPUTS_DIR / "endterm_adaptation_log.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(adapt_log["n_adaptation_events"], 1)
        for ev in adapt_log["adaptation_events"]:
            for required_key in ("trigger", "previous_state", "action", "new_state", "outcome"):
                self.assertIn(required_key, ev)

        conn = sqlite3.connect(DB_PATH)
        try:
            cur = conn.cursor()
            self.assertEqual(cur.execute("PRAGMA integrity_check;").fetchone()[0], "ok")
            exp_count = cur.execute("SELECT COUNT(*) FROM endterm_experiments;").fetchone()[0]
            ev_count = cur.execute("SELECT COUNT(*) FROM endterm_adaptation_events;").fetchone()[0]
            self.assertEqual(exp_count, 7)
            self.assertGreaterEqual(ev_count, 1)
        finally:
            conn.close()


class TestInferencePerformanceAndCostReduction(unittest.TestCase):
    """Check 3: Inference Performance, Cost Reduction & Minority Recall Gains."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.metrics = json.loads((OUTPUTS_DIR / "endterm_group9_metrics.json").read_text(encoding="utf-8"))
        cls.batch_df = pd.read_csv(OUTPUTS_DIR / "endterm_batch_comparison.csv")

    def test_adaptive_policy_reduces_cost_and_missed_defects_vs_disabled(self) -> None:
        agg = self.metrics["prevalence_shift_replay"]["aggregate_metrics_by_policy"]
        adaptive = agg["Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)"]
        static_val = agg["Static Cost-Sensitive (Weighted MLP, fixed t*_low)"]
        mlp_050 = agg["New Method Alone (Weighted MLP, fixed t=0.50)"]
        baseline = agg["Corrected Baseline (Weighted LogReg, t=0.50)"]

        for comp_name, comp in [
            ("baseline", baseline),
            ("mlp_fixed_050", mlp_050),
            ("static_val_optimal", static_val),
        ]:
            self.assertLess(
                adaptive["decision_cost"],
                comp["decision_cost"],
                f"Adaptive cost should beat {comp_name}",
            )
            self.assertLess(
                adaptive["fn"],
                comp["fn"],
                f"Adaptive missed defects (FN) should beat {comp_name}",
            )
            self.assertGreater(
                adaptive["minority_recall"],
                comp["minority_recall"],
                f"Adaptive minority recall should beat {comp_name}",
            )

        imps = self.metrics["prevalence_shift_replay"]["quantitative_improvements"]
        for key in ("adaptive_vs_baseline_logreg", "adaptive_vs_new_mlp_fixed_050", "adaptive_vs_static_val_optimal"):
            self.assertGreater(imps[key]["missed_defect_reduction_pct"], 0.0)
            self.assertGreater(imps[key]["decision_cost_reduction_pct"], 0.0)

    def test_batch_inference_latency_within_operational_budget(self) -> None:
        per_batch = self.batch_df[self.batch_df["batch_id"] != "ALL"]
        self.assertEqual(len(per_batch), 20)  # 5 batches x 4 policies
        max_lat = float(per_batch["inference_latency_ms"].max())
        self.assertLess(max_lat, 50.0, f"Per-batch inference latency too high: {max_lat:.2f} ms")


if __name__ == "__main__":
    unittest.main(verbosity=2)
