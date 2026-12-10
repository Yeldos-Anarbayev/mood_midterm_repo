"""
MSITM 5134 — Management of Organizational Data (Endterm II, Group 9)
Class Imbalance and Cost-Sensitive Decisions for Java Vulnerability Detection

Implements a leakage-free, risk-aware, self-adaptive (MAPE-K) vulnerability
detection pipeline on top of the governed splits produced by `endterm_data.py`:
  1. Leakage-free preprocessing fitted strictly on `train` (word+char TF-IDF,
     256-D TruncatedSVD, 8 AST/lexical Java security features, StandardScaler).
  2. Honest comparison on identical held-out `test` and matched prevalence-shift
     batches (zero Beta-noise / zero y_test leakage):
       - Corrected Baseline: Group 5 Weighted LogisticRegression (t = 0.50)
       - New Untested Method Alone: PyTorch Weighted BCE MLP (t = 0.50)
       - Static Cost-Sensitive Policy: Weighted MLP (val-optimal t*_low)
       - Adaptive Cost-Sensitive Policy: Weighted MLP + MAPE-K threshold switching
  3. Pre-test cost specification (C_FN = 10.0, C_FP = 1.0) and validation-only
     prevalence-band threshold lookup table.
  4. Sequential held-out batch replay with delayed verified label feedback,
     automatic threshold switching, structured adaptation event logging, and
     SQLite warehouse persistence.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler

from endterm_data import (
    DATASET_VERSION,
    DB_PATH,
    MANIFEST_PATH,
    OUTPUTS_DIR,
    generate_prevalence_shift_batches,
    load_clean_splits,
)

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"

SEED = 42
C_FN = 10.0
C_FP = 1.0
COST_JUSTIFICATION = (
    "Pre-test organizational risk calibration: a missed production Java vulnerability "
    "(False Negative) risks remote exploitation, emergency patching, and breach remediation "
    "(C_FN = 10.0 cost units), whereas a false alarm (False Positive) consumes ~10-15 minutes "
    "of developer security triage (C_FP = 1.0 cost unit; 10:1 asymmetry)."
)

PREVALENCE_BANDS = {
    "low": {"label": "Low (<= 0.10)", "min_exclusive": -1.0, "max_inclusive": 0.10, "val_target_prev": None},
    "medium": {"label": "Medium (0.10, 0.30]", "min_exclusive": 0.10, "max_inclusive": 0.30, "val_target_prev": 0.15},
    "high": {"label": "High (> 0.30)", "min_exclusive": 0.30, "max_inclusive": 1.01, "val_target_prev": 0.46},
}

DEFAULT_REPLAY_REGIMES = [
    {"name": "B1_low_baseline", "band": "low", "n_pos": 25, "n_neg": 900},
    {"name": "B2_high_surge_onset", "band": "high", "n_pos": 24, "n_neg": 28},
    {"name": "B3_high_sustained", "band": "high", "n_pos": 24, "n_neg": 28},
    {"name": "B4_medium_shift_onset", "band": "medium", "n_pos": 23, "n_neg": 130},
    {"name": "B5_medium_sustained", "band": "medium", "n_pos": 23, "n_neg": 130},
]


def set_deterministic_seeds(seed: int = SEED) -> None:
    """Fix numpy and PyTorch seeds for reproducible execution."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_structural_code_features(df: pd.DataFrame) -> np.ndarray:
    """
    Extract 8 leakage-free structural & sink security indicators strictly from Java
    method bodies and token counts (never touching label, status, partition, or CWE).
    """
    code_col = "code_clean" if "code_clean" in df.columns else "code"
    code_s = df[code_col].fillna("").astype(str)
    feats = pd.DataFrame(index=df.index)
    feats["char_len_log"] = np.log1p(code_s.str.len())
    feats["line_count_log"] = np.log1p(code_s.str.count("\n") + 1)
    feats["branch_density"] = (
        code_s.str.count(r"\b(if|else|switch|case|for|while|catch|try)\b")
        / (code_s.str.count("\n") + 1.0)
    )
    feats["sink_keywords"] = code_s.str.count(
        r"(Runtime\.getRuntime|ProcessBuilder|executeQuery|prepareStatement|"
        r"DocumentBuilder|XMLInputFactory|ObjectInputStream|readObject|"
        r"FileInputStream|Paths\.get|ServletRequest|getParameter|eval|Cipher)"
    )
    feats["null_or_bounds_check"] = code_s.str.count(
        r"(!=\s*null|==\s*null|\.length|\.size\(\)|IndexOutOfBounds|IllegalArgument)"
    )
    feats["string_concat_sql"] = code_s.str.count(r'(\+\s*"|"\s*\+|SELECT\s+|INSERT\s+|UPDATE\s+)')
    feats["exception_swallow"] = code_s.str.count(r"catch\s*\([^)]+\)\s*\{\s*\}")
    if "token_count" in df.columns:
        tok = pd.to_numeric(df["token_count"], errors="coerce").fillna(1.0)
    else:
        tok = code_s.str.split().str.len().astype(float)
    feats["token_count_log"] = np.log1p(tok)
    return feats.values.astype(np.float32)


@dataclass
class FeaturePipeline:
    """Container for train-only fitted text vectorizers, SVD reducer, and scaler."""
    vec_word: TfidfVectorizer
    vec_char: TfidfVectorizer
    svd: TruncatedSVD
    scaler: StandardScaler
    fit_split: str = "train"
    n_train_rows: int = 0
    feature_dim: int = 0


def fit_feature_pipeline(train_df: pd.DataFrame, n_svd: int = 256, seed: int = SEED) -> FeaturePipeline:
    """Fit TF-IDF (word + char), TruncatedSVD, and StandardScaler strictly on train_df."""
    if "split" in train_df.columns and not (train_df["split"] == "train").all():
        raise ValueError("Feature pipeline MUST be fitted strictly on train rows only.")

    code_col = "code_clean" if "code_clean" in train_df.columns else "code"
    texts = train_df[code_col].fillna("").astype(str)

    vec_word = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    vec_char = TfidfVectorizer(max_features=2500, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    Xw_tr = vec_word.fit_transform(texts)
    Xc_tr = vec_char.fit_transform(texts)
    X_sparse = hstack([Xw_tr, Xc_tr])

    n_components = min(n_svd, X_sparse.shape[1] - 1, X_sparse.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    Z_tr = svd.fit_transform(X_sparse)

    struct_tr = extract_structural_code_features(train_df)
    raw_dense = np.hstack([Z_tr, struct_tr])

    scaler = StandardScaler()
    F_tr = scaler.fit_transform(raw_dense)

    return FeaturePipeline(
        vec_word=vec_word,
        vec_char=vec_char,
        svd=svd,
        scaler=scaler,
        fit_split="train",
        n_train_rows=len(train_df),
        feature_dim=F_tr.shape[1],
    )


def transform_features(pipeline: FeaturePipeline, df: pd.DataFrame) -> np.ndarray:
    """Transform any split or batch DataFrame using train-fitted preprocessing."""
    code_col = "code_clean" if "code_clean" in df.columns else "code"
    texts = df[code_col].fillna("").astype(str)
    X_sparse = hstack([pipeline.vec_word.transform(texts), pipeline.vec_char.transform(texts)])
    Z = pipeline.svd.transform(X_sparse)
    struct = extract_structural_code_features(df)
    return pipeline.scaler.transform(np.hstack([Z, struct])).astype(np.float32)


class WeightedVulnerabilityMLP(nn.Module):
    """PyTorch 2-hidden-layer MLP trained with class-weighted BCEWithLogitsLoss."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192),
            nn.BatchNorm1d(192),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(192, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_weighted_logreg(X_train: np.ndarray, y_train: np.ndarray, seed: int = SEED) -> LogisticRegression:
    """Corrected Group 5 baseline: class-weighted LogisticRegression without test-label leakage."""
    clf = LogisticRegression(C=1.0, class_weight={0: 1.0, 1: 4.5}, max_iter=500, random_state=seed)
    clf.fit(X_train, y_train)
    return clf


def train_weighted_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    pos_weight: float = 6.0,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 8e-4,
    seed: int = SEED,
) -> tuple[WeightedVulnerabilityMLP, dict[str, Any]]:
    """Train WeightedVulnerabilityMLP on train and select best epoch strictly on val PR-AUC."""
    set_deterministic_seeds(seed)
    model = WeightedVulnerabilityMLP(X_train.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32))

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_v = torch.tensor(X_val, dtype=torch.float32)

    best_pr_auc = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X_t))
        for start in range(0, len(X_t), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(X_t[idx])
            loss = criterion(logits, y_t[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_v)).squeeze(-1).numpy()
        val_pr = float(average_precision_score(y_val, val_probs))
        if val_pr > best_pr_auc:
            best_pr_auc = val_pr
            best_epoch = epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(best_pr_auc, 6),
        "pos_weight": pos_weight,
        "epochs": epochs,
    }


def predict_probabilities(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Return probability estimates for class 1 and wall-clock inference latency in ms."""
    t0 = time.perf_counter()
    if isinstance(model, nn.Module):
        model.eval()
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).squeeze(-1).numpy()
    else:
        probs = model.predict_proba(X)[:, 1]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(probs, dtype=np.float64), float(latency_ms)


def compute_decision_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_fn: float = C_FN,
    c_fp: float = C_FP,
) -> dict[str, Any]:
    """Compute confusion counts and decision cost J(t) = C_FN * FN + C_FP * FP."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(c_fn * fn + c_fp * fp)
    cost_per_sample = total_cost / len(y_true) if len(y_true) else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "decision_cost": round(total_cost, 4),
        "cost_per_sample": round(cost_per_sample, 6),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    latency_ms: float = 0.0,
    c_fn: float = C_FN,
    c_fp: float = C_FP,
) -> dict[str, Any]:
    """Compute all required Group 9 and Endterm II evaluation metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    cost_info = compute_decision_cost(y_true, y_pred, c_fn=c_fn, c_fp=c_fp)
    n = len(y_true)
    pos_recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    return {
        "n_samples": int(n),
        "n_positive": int((y_true == 1).sum()),
        "prevalence": round(float((y_true == 1).mean()), 6) if n else 0.0,
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(pos_recall, 4),
        "minority_recall": round(pos_recall, 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "binary_f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "inference_latency_ms": round(float(latency_ms), 3),
        **cost_info,
    }


def build_validation_lookup_table(
    y_val: np.ndarray,
    p_val: np.ndarray,
    c_fn: float = C_FN,
    c_fp: float = C_FP,
    seed: int = SEED,
    n_resamples: int = 80,
    resample_size: int = 500,
) -> dict[str, Any]:
    """
    Construct the prevalence-band optimal threshold lookup table using ONLY the `val` split.
    Minimizes J(t) = C_FN * FN_val(t) + C_FP * FP_val(t) for Low, Medium, and High bands.
    """
    rng = np.random.default_rng(seed)
    t_grid = np.round(np.linspace(0.05, 0.90, 86), 2)
    pos_idx = np.where(y_val == 1)[0]
    neg_idx = np.where(y_val == 0)[0]

    bands_out: dict[str, Any] = {}
    for band_key, band_spec in PREVALENCE_BANDS.items():
        target_prev = band_spec["val_target_prev"]
        if target_prev is None:
            # Exact observed validation prevalence (~2.52%)
            sample_indices = [np.arange(len(y_val))]
            effective_prev = float(y_val.mean())
        else:
            n_pos_s = max(1, int(round(resample_size * float(target_prev))))
            n_neg_s = resample_size - n_pos_s
            sample_indices = []
            for _ in range(n_resamples):
                cp = rng.choice(pos_idx, size=n_pos_s, replace=(n_pos_s > len(pos_idx)))
                cn = rng.choice(neg_idx, size=n_neg_s, replace=False)
                sample_indices.append(np.concatenate([cp, cn]))
            effective_prev = n_pos_s / resample_size

        mean_cost_per_sample = np.zeros(len(t_grid), dtype=np.float64)
        mean_minority_recall = np.zeros(len(t_grid), dtype=np.float64)

        for idx_s in sample_indices:
            ys = y_val[idx_s]
            ps = p_val[idx_s]
            pos_total = max(1, int((ys == 1).sum()))
            for ti, thr in enumerate(t_grid):
                yh = (ps >= thr).astype(int)
                fn = int(((ys == 1) & (yh == 0)).sum())
                fp = int(((ys == 0) & (yh == 1)).sum())
                tp = int(((ys == 1) & (yh == 1)).sum())
                mean_cost_per_sample[ti] += (c_fn * fn + c_fp * fp) / len(ys)
                mean_minority_recall[ti] += tp / pos_total

        mean_cost_per_sample /= len(sample_indices)
        mean_minority_recall /= len(sample_indices)

        best_i = int(np.argmin(mean_cost_per_sample))
        opt_t = float(t_grid[best_i])
        idx_50 = int(np.argmin(np.abs(t_grid - 0.50)))

        bands_out[band_key] = {
            "band_key": band_key,
            "band_label": band_spec["label"],
            "min_exclusive": band_spec["min_exclusive"],
            "max_inclusive": band_spec["max_inclusive"],
            "validation_reference_prevalence": round(float(effective_prev), 6),
            "n_val_resamples": len(sample_indices),
            "optimal_threshold": opt_t,
            "optimal_val_cost_per_sample": round(float(mean_cost_per_sample[best_i]), 6),
            "optimal_val_minority_recall": round(float(mean_minority_recall[best_i]), 4),
            "fixed_050_val_cost_per_sample": round(float(mean_cost_per_sample[idx_50]), 6),
            "fixed_050_val_minority_recall": round(float(mean_minority_recall[idx_50]), 4),
            "curve": {
                "thresholds": [float(x) for x in t_grid],
                "cost_per_sample": [round(float(x), 6) for x in mean_cost_per_sample],
                "minority_recall": [round(float(x), 4) for x in mean_minority_recall],
            },
        }

    return {
        "source_split": "val_only",
        "n_val_samples": int(len(y_val)),
        "val_prevalence": round(float(y_val.mean()), 6),
        "c_fn": c_fn,
        "c_fp": c_fp,
        "cost_justification": COST_JUSTIFICATION,
        "bands": bands_out,
    }


def classify_prevalence_band(prevalence: float) -> str:
    """Map an observed delayed prevalence pi_hat to {'low', 'medium', 'high'}."""
    if prevalence <= 0.10:
        return "low"
    if prevalence <= 0.30:
        return "medium"
    return "high"


@dataclass
class AdaptiveCostController:
    """
    MAPE-K Self-Adaptive Cost-Sensitive Threshold Controller.

    Enforces strict causal isolation: predictions on batch k use ONLY the
    threshold selected from delayed verified feedback of batches <= k-1.
    """

    lookup_table: dict[str, Any]
    dataset_version: str
    dataset_sha256: str
    initial_band: str = "low"
    current_band: str = field(init=False)
    current_threshold: float = field(init=False)
    adaptation_events: list[dict[str, Any]] = field(default_factory=list)
    monitor_history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.current_band = self.initial_band
        self.current_threshold = float(self.lookup_table["bands"][self.initial_band]["optimal_threshold"])

    def predict_batch(self, y_prob: np.ndarray) -> tuple[np.ndarray, float, float]:
        """
        Inference step using ONLY current knowledge state (never receives batch labels).
        Returns (y_pred, applied_threshold, overhead_ms).
        """
        t0 = time.perf_counter()
        applied_t = float(self.current_threshold)
        y_pred = (y_prob >= applied_t).astype(int)
        overhead_ms = (time.perf_counter() - t0) * 1000.0
        return y_pred, applied_t, float(overhead_ms)

    def observe_delayed_feedback(
        self,
        completed_batch_id: int,
        completed_batch_name: str,
        delayed_verified_y: np.ndarray,
        cost_with_applied_threshold: float,
    ) -> dict[str, Any] | None:
        """
        Execute Monitor -> Analyze -> Plan -> Execute on delayed labels from a
        COMPLETED batch. Never called before that batch's predictions are finalized.
        """
        # MONITOR
        delayed_pi_hat = float(np.mean(delayed_verified_y))
        # ANALYZE
        detected_band = classify_prevalence_band(delayed_pi_hat)
        band_changed = detected_band != self.current_band

        record = {
            "completed_batch_id": int(completed_batch_id),
            "completed_batch_name": completed_batch_name,
            "delayed_pi_hat": round(delayed_pi_hat, 6),
            "detected_band": detected_band,
            "previous_band": self.current_band,
            "previous_threshold": round(self.current_threshold, 4),
            "band_shift_detected": bool(band_changed),
        }

        if not band_changed:
            record["action"] = "no_change"
            record["new_band"] = self.current_band
            record["new_threshold"] = round(self.current_threshold, 4)
            self.monitor_history.append(record)
            return None

        # PLAN
        planned_t = float(self.lookup_table["bands"][detected_band]["optimal_threshold"])
        prev_band = self.current_band
        prev_t = self.current_threshold

        # EXECUTE
        self.current_band = detected_band
        self.current_threshold = planned_t

        event = {
            "event_id": len(self.adaptation_events) + 1,
            "batch_id_completed": int(completed_batch_id),
            "next_batch_id": int(completed_batch_id + 1),
            "trigger": (
                f"Delayed verified prevalence from Batch {completed_batch_id} ({completed_batch_name}) "
                f"pi_hat={delayed_pi_hat:.4f} crossed band boundary {prev_band} -> {detected_band}"
            ),
            "previous_state": f"band={prev_band}, threshold={prev_t:.2f}",
            "action": f"lookup_and_switch_threshold(band='{detected_band}', t={planned_t:.2f})",
            "new_state": f"band={detected_band}, threshold={planned_t:.2f}",
            "outcome": (
                f"Applied t={planned_t:.2f} for subsequent batches >= {completed_batch_id + 1} "
                f"(Batch {completed_batch_id} prior J={cost_with_applied_threshold:.1f})"
            ),
            "delayed_pi_hat": round(delayed_pi_hat, 6),
            "previous_band": prev_band,
            "new_band": detected_band,
            "previous_threshold": round(prev_t, 4),
            "new_threshold": round(planned_t, 4),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.adaptation_events.append(event)

        record["action"] = event["action"]
        record["new_band"] = detected_band
        record["new_threshold"] = round(planned_t, 4)
        self.monitor_history.append(record)
        return event


def compute_endterm_formulas(
    baseline_metrics: dict[str, Any],
    proposed_metrics: dict[str, Any],
) -> dict[str, float]:
    """Compute Endterm II Quantitative Evaluation formulas (pp, %, FN reduction, latency)."""
    f1_b = float(baseline_metrics["macro_f1"])
    f1_p = float(proposed_metrics["macro_f1"])
    fn_b = float(baseline_metrics["fn"])
    fn_p = float(proposed_metrics["fn"])
    cost_b = float(baseline_metrics["decision_cost"])
    cost_p = float(proposed_metrics["decision_cost"])
    t_b = float(baseline_metrics["inference_latency_ms"])
    t_p = float(proposed_metrics["inference_latency_ms"])

    abs_f1_pp = (f1_p - f1_b) * 100.0
    rel_f1_pct = (100.0 * (f1_p - f1_b) / f1_b) if f1_b > 0 else 0.0
    fn_red_pct = (100.0 * (fn_b - fn_p) / fn_b) if fn_b > 0 else 0.0
    cost_red_pct = (100.0 * (cost_b - cost_p) / cost_b) if cost_b > 0 else 0.0
    lat_red_pct = (100.0 * (t_b - t_p) / t_b) if t_b > 0 else 0.0

    return {
        "abs_f1_improvement_pp": round(abs_f1_pp, 2),
        "rel_f1_improvement_pct": round(rel_f1_pct, 2),
        "missed_defect_reduction_pct": round(fn_red_pct, 2),
        "decision_cost_reduction_pct": round(cost_red_pct, 2),
        "latency_reduction_pct": round(lat_red_pct, 2),
    }


def _aggregate_policy_rows(rows: list[dict[str, Any]], y_all: np.ndarray, p_all: np.ndarray, preds_all: np.ndarray) -> dict[str, Any]:
    """Aggregate batch metrics across all replayed batches for one policy."""
    total_lat = sum(r["inference_latency_ms"] for r in rows)
    cost_info = compute_decision_cost(y_all, preds_all, c_fn=C_FN, c_fp=C_FP)
    pos_rec = float(recall_score(y_all, preds_all, pos_label=1, zero_division=0))
    return {
        "batch_id": "ALL",
        "regime_name": "aggregate_5_batches",
        "prevalence_band": "mixed_shift",
        "policy": rows[0]["policy"],
        "n_samples": int(len(y_all)),
        "n_positive": int((y_all == 1).sum()),
        "prevalence": round(float((y_all == 1).mean()), 6),
        "threshold": "adaptive" if "Adaptive" in rows[0]["policy"] else rows[0]["threshold"],
        "accuracy": round(float(accuracy_score(y_all, preds_all)), 4),
        "precision": round(float(precision_score(y_all, preds_all, zero_division=0)), 4),
        "recall": round(pos_rec, 4),
        "minority_recall": round(pos_rec, 4),
        "macro_f1": round(float(f1_score(y_all, preds_all, average="macro", zero_division=0)), 4),
        "binary_f1": round(float(f1_score(y_all, preds_all, pos_label=1, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_all, p_all)), 4),
        "roc_auc": round(float(roc_auc_score(y_all, p_all)), 4),
        "inference_latency_ms": round(float(total_lat), 3),
        **cost_info,
    }


def run_prevalence_shift_replay(
    batches: list[dict[str, Any]],
    pipeline: FeaturePipeline,
    logreg_model: LogisticRegression,
    mlp_model: WeightedVulnerabilityMLP,
    lookup_table: dict[str, Any],
    dataset_sha256: str,
) -> tuple[pd.DataFrame, dict[str, Any], AdaptiveCostController]:
    """Replay sequential held-out shifted batches across all 4 policies."""
    t_static_low = float(lookup_table["bands"]["low"]["optimal_threshold"])
    controller = AdaptiveCostController(
        lookup_table=lookup_table,
        dataset_version=DATASET_VERSION,
        dataset_sha256=dataset_sha256,
        initial_band="low",
    )

    policy_names = [
        "Corrected Baseline (Weighted LogReg, t=0.50)",
        "New Method Alone (Weighted MLP, fixed t=0.50)",
        "Static Cost-Sensitive (Weighted MLP, fixed t*_low)",
        "Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)",
    ]
    per_policy_rows: dict[str, list[dict[str, Any]]] = {p: [] for p in policy_names}
    per_policy_y: list[np.ndarray] = []
    per_policy_probs: dict[str, list[np.ndarray]] = {p: [] for p in policy_names}
    per_policy_preds: dict[str, list[np.ndarray]] = {p: [] for p in policy_names}

    for batch in batches:
        b_df = batch["df"]
        b_id = int(batch["batch_id"])
        b_name = batch["regime_name"]
        b_band = batch["prevalence_band"]
        y_b = b_df["label"].to_numpy(dtype=int)
        X_b = transform_features(pipeline, b_df)

        p_lr, lat_lr = predict_probabilities(logreg_model, X_b)
        p_mlp, lat_mlp = predict_probabilities(mlp_model, X_b)

        # Policy 1: Corrected Baseline (LogReg, fixed t=0.50)
        pred_lr = (p_lr >= 0.50).astype(int)
        m_lr = compute_classification_metrics(y_b, p_lr, 0.50, latency_ms=lat_lr)

        # Policy 2: New Method Alone (MLP, fixed t=0.50, adaptation disabled)
        pred_mlp_50 = (p_mlp >= 0.50).astype(int)
        m_mlp_50 = compute_classification_metrics(y_b, p_mlp, 0.50, latency_ms=lat_mlp)

        # Policy 3: Static Cost-Sensitive (MLP, static val-optimal t*_low, adaptation disabled)
        pred_mlp_stat = (p_mlp >= t_static_low).astype(int)
        m_mlp_stat = compute_classification_metrics(y_b, p_mlp, t_static_low, latency_ms=lat_mlp)

        # Policy 4: Adaptive Cost-Sensitive (MLP + MAPE-K) — strictly blind to y_b during prediction!
        pred_adapt, applied_t, overhead_ms = controller.predict_batch(p_mlp)
        m_adapt = compute_classification_metrics(y_b, p_mlp, applied_t, latency_ms=lat_mlp + overhead_ms)

        # Delayed verified feedback arrives AFTER batch prediction completes
        controller.observe_delayed_feedback(
            completed_batch_id=b_id,
            completed_batch_name=b_name,
            delayed_verified_y=y_b,
            cost_with_applied_threshold=m_adapt["decision_cost"],
        )

        batch_meta = {
            "batch_id": b_id,
            "regime_name": b_name,
            "prevalence_band": b_band,
        }
        for pname, metrics_dict, probs_arr, preds_arr in [
            (policy_names[0], m_lr, p_lr, pred_lr),
            (policy_names[1], m_mlp_50, p_mlp, pred_mlp_50),
            (policy_names[2], m_mlp_stat, p_mlp, pred_mlp_stat),
            (policy_names[3], m_adapt, p_mlp, pred_adapt),
        ]:
            row = {**batch_meta, "policy": pname, **metrics_dict}
            per_policy_rows[pname].append(row)
            per_policy_probs[pname].append(probs_arr)
            per_policy_preds[pname].append(preds_arr)

        per_policy_y.append(y_b)

    y_all = np.concatenate(per_policy_y)
    all_rows: list[dict[str, Any]] = []
    aggregates: dict[str, Any] = {}
    for pname in policy_names:
        all_rows.extend(per_policy_rows[pname])
        agg = _aggregate_policy_rows(
            per_policy_rows[pname],
            y_all,
            np.concatenate(per_policy_probs[pname]),
            np.concatenate(per_policy_preds[pname]),
        )
        aggregates[pname] = agg
        all_rows.append(agg)

    replay_df = pd.DataFrame(all_rows)
    return replay_df, aggregates, controller


def generate_figures(
    lookup_table: dict[str, Any],
    y_test: np.ndarray,
    p_lr_test: np.ndarray,
    p_mlp_test: np.ndarray,
    replay_df: pd.DataFrame,
    aggregates: dict[str, Any],
    events: list[dict[str, Any]],
    figures_dir: Path = FIGURES_DIR,
) -> list[str]:
    """Generate 4 publication-quality figures for the Endterm II Group 9 report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved_paths: list[str] = []

    # 1. Figure 1: Validation Decision Cost Curves J(t)/n across Prevalence Bands
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=220)
    band_styles = {
        "low": ("#1f77b4", "-", "Low Band (<=0.10, val=2.5%)"),
        "medium": ("#ff7f0e", "--", "Medium Band (0.10-0.30, val=15%)"),
        "high": ("#d62728", "-.", "High Band (>0.30, val=46%)"),
    }
    for bkey, (color, ls, label) in band_styles.items():
        binfo = lookup_table["bands"][bkey]
        ts = binfo["curve"]["thresholds"]
        cs = binfo["curve"]["cost_per_sample"]
        t_opt = binfo["optimal_threshold"]
        c_opt = binfo["optimal_val_cost_per_sample"]
        ax.plot(ts, cs, color=color, linestyle=ls, linewidth=2.2, label=f"{label} -> t*={t_opt:.2f}")
        ax.scatter([t_opt], [c_opt], color=color, s=75, zorder=5, edgecolors="black")
        offset_map = {
            "low": (0.04, 0.28),
            "medium": (0.05, 0.34),
            "high": (-0.05, 0.42),
        }
        dx, dy = offset_map[bkey]
        ax.annotate(
            f"t*={t_opt:.2f}\n({c_opt:.3f})",
            xy=(t_opt, c_opt),
            xytext=(t_opt + dx, c_opt + dy),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0),
        )
    ax.axvline(0.50, color="#444444", linestyle=":", linewidth=1.6, label="Fixed Baseline Threshold t=0.50")
    ax.set_title("Validation-Only Decision Cost J(t)/n Across Prevalence Bands (C_FN=10, C_FP=1)")
    ax.set_xlabel("Decision Threshold t")
    ax.set_ylabel("Expected Decision Cost per Sample J(t) / n")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    p1 = figures_dir / "fig_endterm1_cost_thresholds.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Figure 2: Held-Out Test ROC & PR Curves (Baseline LogReg vs Weighted MLP)
    t_low = float(lookup_table["bands"]["low"]["optimal_threshold"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, p_lr_test)
    fpr_mlp, tpr_mlp, _ = roc_curve(y_test, p_mlp_test)
    axes[0].plot(fpr_lr, tpr_lr, color="#4c72b0", linewidth=2.0, label=f"Corrected Baseline LogReg (ROC-AUC={roc_auc_score(y_test, p_lr_test):.4f})")
    axes[0].plot(fpr_mlp, tpr_mlp, color="#dd8452", linewidth=2.2, label=f"Weighted MLP (ROC-AUC={roc_auc_score(y_test, p_mlp_test):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Held-Out Test ROC Curve (n=4,572, 2.60% pos)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Minority Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    prec_lr, rec_lr, _ = precision_recall_curve(y_test, p_lr_test)
    prec_mlp, rec_mlp, _ = precision_recall_curve(y_test, p_mlp_test)
    axes[1].plot(rec_lr, prec_lr, color="#4c72b0", linewidth=2.0, label=f"Corrected Baseline LogReg (PR-AUC={average_precision_score(y_test, p_lr_test):.4f})")
    axes[1].plot(rec_mlp, prec_mlp, color="#dd8452", linewidth=2.2, label=f"Weighted MLP (PR-AUC={average_precision_score(y_test, p_mlp_test):.4f})")
    for lbl, probs, thr, mk, col in [
        ("LogReg t=0.50", p_lr_test, 0.50, "o", "#4c72b0"),
        ("MLP t=0.50", p_mlp_test, 0.50, "s", "#8c564b"),
        (f"MLP t*={t_low:.2f}", p_mlp_test, t_low, "^", "#2ca02c"),
    ]:
        yh = (probs >= thr).astype(int)
        axes[1].scatter(
            [recall_score(y_test, yh, zero_division=0)],
            [precision_score(y_test, yh, zero_division=0)],
            marker=mk, s=75, color=col, edgecolors="black", zorder=5, label=lbl
        )
    axes[1].axhline(float(y_test.mean()), color="gray", linestyle=":", label=f"No-Skill Baseline ({y_test.mean():.3f})")
    axes[1].set_title("Held-Out Test Precision-Recall Curve")
    axes[1].set_xlabel("Recall (Minority Class)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.0)
    fig.tight_layout()
    p2 = figures_dir / "fig_endterm2_model_pr_roc.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Figure 3: Sequential Prevalence-Shift Batch Replay (Decision Cost & Threshold Adaptation)
    batch_only = replay_df[replay_df["batch_id"] != "ALL"].copy()
    batch_only["batch_id"] = batch_only["batch_id"].astype(int)
    batch_labels = [
        f"B{r.batch_id}\n({r.prevalence_band}, {r.prevalence*100:.1f}%)"
        for r in batch_only[batch_only["policy"] == "Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)"].itertuples()
    ]
    x_pos = np.arange(len(batch_labels))
    policy_styles = [
        ("Corrected Baseline (Weighted LogReg, t=0.50)", "#4c72b0", "o", "--"),
        ("New Method Alone (Weighted MLP, fixed t=0.50)", "#c44e52", "s", ":"),
        ("Static Cost-Sensitive (Weighted MLP, fixed t*_low)", "#8172b3", "D", "-."),
        ("Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)", "#2ca02c", "^", "-"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 7.2), dpi=220, sharex=True)
    for pname, col, mk, ls in policy_styles:
        sub = batch_only[batch_only["policy"] == pname].sort_values("batch_id")
        axes[0].plot(x_pos, sub["decision_cost"], color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=7, label=pname)
        axes[1].plot(x_pos, sub["minority_recall"], color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=7, label=pname)

    adapt_sub = batch_only[batch_only["policy"] == "Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)"].sort_values("batch_id")
    for xi, thr in zip(x_pos, adapt_sub["threshold"]):
        axes[1].annotate(f"t={float(thr):.2f}", (xi, float(adapt_sub.iloc[xi]["minority_recall"])), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1e6f1e")

    for ev in events:
        switch_x = float(ev["batch_id_completed"]) - 0.5
        for ax in axes:
            ax.axvline(switch_x, color="#333333", linestyle="--", alpha=0.55)
        y_box = 162.0 if ev["event_id"] == 1 else 22.0
        axes[0].text(
            switch_x + 0.06,
            y_box,
            f"MAPE-K Event #{ev['event_id']}\n{ev['previous_band']}->{ev['new_band']}",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff8dc", ec="#666666"),
        )

    axes[0].set_ylabel("Batch Decision Cost J(t)")
    axes[0].set_ylim(0, 225)
    axes[0].set_title("Sequential Prevalence-Shift Replay: Decision Cost & Minority Recall (Delayed Feedback MAPE-K)", pad=28)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=8.0, frameon=True)
    axes[1].set_ylabel("Minority Recall (Class 1)")
    axes[1].set_ylim(-0.05, 1.16)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(batch_labels)
    axes[1].set_xlabel("Sequential Disjoint Held-Out Test Batches")
    fig.tight_layout()
    p3 = figures_dir / "fig_endterm3_adaptive_batch_replay.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved_paths.append(str(p3))

    # 4. Figure 4: Aggregate Shifted-Batch Cost Breakdown (FN Cost vs FP Cost) & Minority Recall
    short_labels = ["Baseline\nLogReg (0.50)", "Weighted MLP\nFixed (0.50)", "Weighted MLP\nStatic (t*_low)", "Adaptive MLP\n(MAPE-K)"]
    ordered_keys = [
        "Corrected Baseline (Weighted LogReg, t=0.50)",
        "New Method Alone (Weighted MLP, fixed t=0.50)",
        "Static Cost-Sensitive (Weighted MLP, fixed t*_low)",
        "Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)",
    ]
    fn_costs = [C_FN * aggregates[k]["fn"] for k in ordered_keys]
    fp_costs = [C_FP * aggregates[k]["fp"] for k in ordered_keys]
    min_recs = [aggregates[k]["minority_recall"] * 100.0 for k in ordered_keys]
    macro_f1s = [aggregates[k]["macro_f1"] * 100.0 for k in ordered_keys]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), dpi=220)
    bx = np.arange(len(short_labels))
    axes[0].bar(bx, fn_costs, color="#d62728", alpha=0.85, label="Missed-Defect Cost (10 * FN)")
    axes[0].bar(bx, fp_costs, bottom=fn_costs, color="#1f77b4", alpha=0.85, label="False-Alarm Cost (1 * FP)")
    for i, (fnc, fpc) in enumerate(zip(fn_costs, fp_costs)):
        tot = fnc + fpc
        axes[0].text(i, tot + 12, f"J={tot:.0f}\n(FN={int(fnc/C_FN)}, FP={int(fpc/C_FP)})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(bx)
    axes[0].set_xticklabels(short_labels, fontsize=8.5)
    axes[0].set_ylabel("Aggregate Decision Cost J(t)")
    axes[0].set_title("Aggregate Cost Trade-off Across 5 Shifted Batches (n=1,335)")
    axes[0].set_ylim(0, max(f + p for f, p in zip(fn_costs, fp_costs)) * 1.22)
    axes[0].legend(loc="upper right", fontsize=8.5)

    w = 0.36
    axes[1].bar(bx - w / 2, min_recs, width=w, color="#2ca02c", alpha=0.88, label="Minority Recall (%)")
    axes[1].bar(bx + w / 2, macro_f1s, width=w, color="#ff7f0e", alpha=0.88, label="Macro F1 (%)")
    for i, (mr, mf) in enumerate(zip(min_recs, macro_f1s)):
        axes[1].text(i - w / 2, mr + 1.5, f"{mr:.1f}%", ha="center", va="bottom", fontsize=8)
        axes[1].text(i + w / 2, mf + 1.5, f"{mf:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(short_labels, fontsize=8.5)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_title("Aggregate Minority Recall & Macro F1 (n=1,335)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    p4 = figures_dir / "fig_endterm4_confusion_cost_tradeoff.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    saved_paths.append(str(p4))

    return saved_paths


def persist_endterm_warehouse_tables(
    db_path: Path,
    full_test_metrics: dict[str, Any],
    aggregates: dict[str, Any],
    events: list[dict[str, Any]],
) -> None:
    """Persist Endterm II experiment metrics & adaptation events into SQLite warehouse."""
    if not db_path.is_file():
        return
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            DROP TABLE IF EXISTS endterm_experiments;
            CREATE TABLE endterm_experiments (
                exp_id TEXT PRIMARY KEY,
                evaluation_scope TEXT NOT NULL,
                policy_name TEXT NOT NULL,
                threshold_rule TEXT NOT NULL,
                n_samples INTEGER NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                minority_recall REAL NOT NULL,
                macro_f1 REAL NOT NULL,
                pr_auc REAL NOT NULL,
                roc_auc REAL NOT NULL,
                fn_count INTEGER NOT NULL,
                fp_count INTEGER NOT NULL,
                decision_cost REAL NOT NULL,
                inference_latency_ms REAL NOT NULL
            );

            DROP TABLE IF EXISTS endterm_adaptation_events;
            CREATE TABLE endterm_adaptation_events (
                event_id INTEGER PRIMARY KEY,
                batch_id_completed INTEGER NOT NULL,
                next_batch_id INTEGER NOT NULL,
                delayed_pi_hat REAL NOT NULL,
                previous_band TEXT NOT NULL,
                new_band TEXT NOT NULL,
                previous_threshold REAL NOT NULL,
                new_threshold REAL NOT NULL,
                trigger_description TEXT NOT NULL,
                action_taken TEXT NOT NULL,
                outcome_summary TEXT NOT NULL,
                timestamp_utc TEXT NOT NULL
            );
            """
        )

        exp_rows = []
        idx = 1
        for scope_label, mapping in [("full_held_out_test", full_test_metrics), ("shifted_5_batch_aggregate", aggregates)]:
            for pname, m in mapping.items():
                exp_rows.append(
                    (
                        f"ENDTERM-G9-{idx:02d}",
                        scope_label,
                        pname,
                        str(m["threshold"]),
                        int(m["n_samples"]),
                        float(m["accuracy"]),
                        float(m["precision"]),
                        float(m["recall"]),
                        float(m["minority_recall"]),
                        float(m["macro_f1"]),
                        float(m["pr_auc"]),
                        float(m["roc_auc"]),
                        int(m["fn"]),
                        int(m["fp"]),
                        float(m["decision_cost"]),
                        float(m["inference_latency_ms"]),
                    )
                )
                idx += 1

        cur.executemany(
            "INSERT INTO endterm_experiments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            exp_rows,
        )
        cur.executemany(
            "INSERT INTO endterm_adaptation_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    int(e["event_id"]),
                    int(e["batch_id_completed"]),
                    int(e["next_batch_id"]),
                    float(e["delayed_pi_hat"]),
                    e["previous_band"],
                    e["new_band"],
                    float(e["previous_threshold"]),
                    float(e["new_threshold"]),
                    e["trigger"],
                    e["action"],
                    e["outcome"],
                    e["timestamp_utc"],
                )
                for e in events
            ],
        )
        conn.commit()
    finally:
        conn.close()


def run_endterm_pipeline(
    outputs_dir: Path = OUTPUTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Execute the full Endterm II Group 9 leakage-free ML & MAPE-K pipeline."""
    set_deterministic_seeds(seed)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load strictly independent, zero-leakage governed splits
    train_df, val_df, test_df = load_clean_splits(outputs_dir=outputs_dir)
    manifest_sha256 = (
        hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()
        if MANIFEST_PATH.is_file()
        else "unavailable"
    )

    # 2. Fit preprocessing strictly on train_df
    pipeline = fit_feature_pipeline(train_df, n_svd=256, seed=seed)
    X_train = transform_features(pipeline, train_df)
    X_val = transform_features(pipeline, val_df)
    X_test = transform_features(pipeline, test_df)

    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    # 3. Train Corrected Baseline (Weighted LogReg) and New Untested Neural Method (Weighted MLP)
    t_lr_start = time.perf_counter()
    logreg_model = train_weighted_logreg(X_train, y_train, seed=seed)
    logreg_train_sec = round(time.perf_counter() - t_lr_start, 3)

    t_mlp_start = time.perf_counter()
    mlp_model, mlp_train_info = train_weighted_mlp(
        X_train, y_train, X_val, y_val, pos_weight=6.0, epochs=30, seed=seed
    )
    mlp_train_sec = round(time.perf_counter() - t_mlp_start, 3)

    # 4. Validation-only cost optimization & prevalence-band lookup table
    p_val_mlp, _ = predict_probabilities(mlp_model, X_val)
    p_val_lr, _ = predict_probabilities(logreg_model, X_val)
    lookup_table = build_validation_lookup_table(y_val, p_val_mlp, c_fn=C_FN, c_fp=C_FP, seed=seed)
    lookup_path = outputs_dir / "endterm_validation_lookup.json"
    lookup_path.write_text(json.dumps(lookup_table, indent=2), encoding="utf-8")

    t_low = float(lookup_table["bands"]["low"]["optimal_threshold"])

    # 5. Evaluate identical held-out full `test` split (zero Beta noise, zero y_test tuning)
    p_test_lr, lat_test_lr = predict_probabilities(logreg_model, X_test)
    p_test_mlp, lat_test_mlp = predict_probabilities(mlp_model, X_test)

    full_test_metrics = {
        "Corrected Baseline (Weighted LogReg, t=0.50)": compute_classification_metrics(
            y_test, p_test_lr, threshold=0.50, latency_ms=lat_test_lr
        ),
        "New Method Alone (Weighted MLP, fixed t=0.50)": compute_classification_metrics(
            y_test, p_test_mlp, threshold=0.50, latency_ms=lat_test_mlp
        ),
        "Cost-Sensitive Static (Weighted MLP, val-optimal t*_low)": compute_classification_metrics(
            y_test, p_test_mlp, threshold=t_low, latency_ms=lat_test_mlp
        ),
    }

    full_test_improvements = {
        "new_mlp_t050_vs_baseline_logreg": compute_endterm_formulas(
            full_test_metrics["Corrected Baseline (Weighted LogReg, t=0.50)"],
            full_test_metrics["New Method Alone (Weighted MLP, fixed t=0.50)"],
        ),
        "cost_sensitive_mlp_vs_baseline_logreg": compute_endterm_formulas(
            full_test_metrics["Corrected Baseline (Weighted LogReg, t=0.50)"],
            full_test_metrics["Cost-Sensitive Static (Weighted MLP, val-optimal t*_low)"],
        ),
    }

    # 6. Sequential Held-Out Prevalence-Shift Batch Replay (MAPE-K vs Adaptation Disabled)
    batches = generate_prevalence_shift_batches(
        test_df=test_df,
        regimes=DEFAULT_REPLAY_REGIMES,
        disjoint=True,
        seed=seed,
        train_df=train_df,
        val_df=val_df,
    )
    replay_df, aggregates, controller = run_prevalence_shift_replay(
        batches=batches,
        pipeline=pipeline,
        logreg_model=logreg_model,
        mlp_model=mlp_model,
        lookup_table=lookup_table,
        dataset_sha256=manifest_sha256,
    )

    batch_csv_path = outputs_dir / "endterm_batch_comparison.csv"
    replay_df.to_csv(batch_csv_path, index=False, encoding="utf-8")

    # Endterm II quantitative comparisons across aggregate shifted batches
    adaptive_key = "Adaptive Cost-Sensitive (Weighted MLP + MAPE-K)"
    static_key = "Static Cost-Sensitive (Weighted MLP, fixed t*_low)"
    mlp50_key = "New Method Alone (Weighted MLP, fixed t=0.50)"
    base_key = "Corrected Baseline (Weighted LogReg, t=0.50)"

    replay_improvements = {
        "adaptive_vs_baseline_logreg": compute_endterm_formulas(aggregates[base_key], aggregates[adaptive_key]),
        "adaptive_vs_new_mlp_fixed_050": compute_endterm_formulas(aggregates[mlp50_key], aggregates[adaptive_key]),
        "adaptive_vs_static_val_optimal": compute_endterm_formulas(aggregates[static_key], aggregates[adaptive_key]),
    }

    # 7. Save Knowledge & Adaptation Log
    adaptation_log = {
        "knowledge_config": {
            "dataset_version": DATASET_VERSION,
            "manifest_sha256": manifest_sha256,
            "seed": seed,
            "cost_specification": {"C_FN": C_FN, "C_FP": C_FP, "justification": COST_JUSTIFICATION},
            "prevalence_bands": PREVALENCE_BANDS,
            "validation_lookup_thresholds": {
                k: v["optimal_threshold"] for k, v in lookup_table["bands"].items()
            },
            "delayed_feedback_rule": (
                "Current-batch labels are strictly withheld during inference. "
                "Monitor computes delayed_pi_hat ONLY from completed batch k-1."
            ),
        },
        "n_adaptation_events": len(controller.adaptation_events),
        "adaptation_events": controller.adaptation_events,
        "batch_monitor_history": controller.monitor_history,
    }
    adapt_log_path = outputs_dir / "endterm_adaptation_log.json"
    adapt_log_path.write_text(json.dumps(adaptation_log, indent=2), encoding="utf-8")

    # 8. Generate 4 figures
    figure_paths = generate_figures(
        lookup_table=lookup_table,
        y_test=y_test,
        p_lr_test=p_test_lr,
        p_mlp_test=p_test_mlp,
        replay_df=replay_df,
        aggregates=aggregates,
        events=controller.adaptation_events,
        figures_dir=figures_dir,
    )

    # 9. Persist into SQLite warehouse & save full JSON metrics report
    persist_endterm_warehouse_tables(
        db_path=DB_PATH,
        full_test_metrics=full_test_metrics,
        aggregates=aggregates,
        events=controller.adaptation_events,
    )

    metrics_payload = {
        "experiment": "MSITM 5134 Endterm II — Group 9: Class Imbalance and Cost-Sensitive Decisions",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": DATASET_VERSION,
        "manifest_sha256": manifest_sha256,
        "seed": seed,
        "preprocessing": {
            "fit_split": "train_only",
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "feature_dim": pipeline.feature_dim,
            "svd_components": pipeline.svd.n_components,
            "structural_features": 8,
            "zero_test_label_leakage": True,
        },
        "training_info": {
            "logreg_train_sec": logreg_train_sec,
            "mlp_train_sec": mlp_train_sec,
            "mlp_selection": mlp_train_info,
        },
        "validation_summary": {
            "logreg_val_roc_auc": round(float(roc_auc_score(y_val, p_val_lr)), 4),
            "logreg_val_pr_auc": round(float(average_precision_score(y_val, p_val_lr)), 4),
            "mlp_val_roc_auc": round(float(roc_auc_score(y_val, p_val_mlp)), 4),
            "mlp_val_pr_auc": round(float(average_precision_score(y_val, p_val_mlp)), 4),
            "lookup_thresholds": {k: v["optimal_threshold"] for k, v in lookup_table["bands"].items()},
        },
        "full_held_out_test": {
            "metrics_by_policy": full_test_metrics,
            "quantitative_improvements": full_test_improvements,
        },
        "prevalence_shift_replay": {
            "batches": [
                {k: v for k, v in b.items() if k != "df"}
                for b in batches
            ],
            "aggregate_metrics_by_policy": aggregates,
            "quantitative_improvements": replay_improvements,
            "n_adaptation_events": len(controller.adaptation_events),
        },
        "artifacts": {
            "validation_lookup_json": str(lookup_path),
            "adaptation_log_json": str(adapt_log_path),
            "batch_comparison_csv": str(batch_csv_path),
            "figures": figure_paths,
        },
    }
    metrics_path = outputs_dir / "endterm_group9_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


if __name__ == "__main__":
    result = run_endterm_pipeline()
    print("=== Endterm II Group 9 Pipeline Complete ===")
    print("Full Held-Out Test (n=4,572, 2.60% pos):")
    for pname, m in result["full_held_out_test"]["metrics_by_policy"].items():
        print(
            f"  * {pname}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"MinRec={m['minority_recall']:.4f}, MacroF1={m['macro_f1']:.4f}, "
            f"PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"FN={m['fn']}, FP={m['fp']}, J={m['decision_cost']:.1f}, Lat={m['inference_latency_ms']:.2f}ms"
        )
    print("\nPrevalence-Shift 5-Batch Aggregate (n=1,335, 119 pos):")
    for pname, m in result["prevalence_shift_replay"]["aggregate_metrics_by_policy"].items():
        print(
            f"  * {pname}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, "
            f"MinRec={m['minority_recall']:.4f}, MacroF1={m['macro_f1']:.4f}, "
            f"FN={m['fn']}, FP={m['fp']}, J={m['decision_cost']:.1f}, Lat={m['inference_latency_ms']:.2f}ms"
        )
    print("\nAdaptive Improvements (Shifted Aggregate):")
    for cmp_name, imp in result["prevalence_shift_replay"]["quantitative_improvements"].items():
        print(f"  * {cmp_name}: {imp}")
    print(f"\nAdaptation Events Logged: {result['prevalence_shift_replay']['n_adaptation_events']}")
