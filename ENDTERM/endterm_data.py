"""
MSITM 5134 — Management of Organizational Data (Endterm II, Group 9)
Class Imbalance and Cost-Sensitive Decisions for Java Vulnerability Detection

Data Engineering, 6-Rule Data Quality Gate, Zero-Leakage Partitioning,
3NF SQLite Data Warehouse Builder, and Held-Out Prevalence-Shift Batch Generator.

Upstream Dataset:
    Shestov et al. (IEEE Access, 2025), "Finetuning Large Language Models for
    Vulnerability Detection", DOI: 10.1109/ACCESS.2025.3546700
    Public Repository: https://github.com/rmusab/vul-llm-finetune
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def _resolve_workspace_path(relative_path: Path) -> Path:
    """Search BASE_DIR and its parent directories for an existing relative path."""
    for root in (BASE_DIR, *BASE_DIR.parents):
        candidate = root / relative_path
        if candidate.exists():
            return candidate
    return BASE_DIR.parent.parent / relative_path


DEFAULT_WITH_P3_DIR = _resolve_workspace_path(Path("lab3") / "data" / "with_p3")
DEFAULT_WITHOUT_P3_DIR = _resolve_workspace_path(Path("lab3") / "data" / "without_p3")
DEFAULT_CWE_REF_PATH = _resolve_workspace_path(Path("lab4") / "data" / "cwe_reference.csv")
WORKSPACE_ROOT = DEFAULT_WITH_P3_DIR.parents[2]

OUTPUTS_DIR = BASE_DIR / "outputs"
SPLITS_DIR = OUTPUTS_DIR / "splits"
DB_PATH = OUTPUTS_DIR / "endterm_group9_warehouse.db"
MANIFEST_PATH = OUTPUTS_DIR / "dataset_manifest.json"

PUBLIC_DATASET_URL = "https://github.com/rmusab/vul-llm-finetune"
DATASET_VERSION = "vul-llm-finetune-v1.0-endterm-group9"
PAPER_REFERENCE = (
    "Shestov, A., Levichev, R., Mussabayev, R., Maslov, E., Zadorozhny, P., "
    "Cheshkov, A., Mussabayev, R., Toleu, A., Tolegen, G., & Krassovitskiy, A. "
    "(2025). Finetuning Large Language Models for Vulnerability Detection. "
    "IEEE Access, 13, 1-14. https://doi.org/10.1109/ACCESS.2025.3546700"
)
LICENSE_NOTE = (
    "Public academic benchmark from https://github.com/rmusab/vul-llm-finetune "
    "(derived from open-source Java repositories / CVEfixes commit histories and "
    "MITRE CWE taxonomy). Used strictly for academic research and reproducibility "
    "in MSITM 5134; see upstream repository for full license terms."
)

SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
STATUS_TO_PARTITION = {
    "VULNERABLE": "P1",
    "FIXED": "P2",
    "NOT_VULNERABLE": "P3",
}
CWE_PATTERN = re.compile(r"^CWE-\d+$")


def compute_file_sha256(path: Path) -> str:
    """Return the hex SHA-256 checksum of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_code_hash(code_text: str) -> str:
    """Compute whitespace-normalized SHA-256 fingerprint of a Java function."""
    normalized = " ".join(str(code_text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _normalize_split_tag(raw_split: str) -> str:
    tag = str(raw_split or "").strip().lower()
    if tag in {"valid", "validation", "val"}:
        return "val"
    if tag in {"train", "training"}:
        return "train"
    if tag in {"test", "testing"}:
        return "test"
    return tag


def _normalize_cwe(raw_cwe: Any) -> str:
    val = str(raw_cwe or "").strip().upper()
    if CWE_PATTERN.match(val):
        return val
    return "CWE-UNMAPPED"


def _load_jsonl_regime(regime_dir: Path, variant_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load train/valid/test JSONL files for a dataset regime and record checksums."""
    records: list[dict[str, Any]] = []
    file_checksums: dict[str, Any] = {}

    for raw_split_name in ("train", "valid", "test"):
        fp = regime_dir / f"{raw_split_name}.jsonl"
        if not fp.is_file():
            raise FileNotFoundError(f"Expected JSONL split file not found: {fp}")
        file_checksums[fp.name] = {
            "path": str(fp),
            "sha256": compute_file_sha256(fp),
            "size_bytes": fp.stat().st_size,
        }
        split_norm = _normalize_split_tag(raw_split_name)
        with fp.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                row = json.loads(line)
                code_raw = str(row.get("code") or "")
                code_clean = code_raw.strip()
                tokens = row.get("code_tokens")
                token_count = len(tokens) if isinstance(tokens, list) else len(code_clean.split())
                idx_val = row.get("idx", line_no)
                status_val = str(row.get("status") or "").strip().upper()
                records.append(
                    {
                        "sample_id": f"{variant_id}_{split_norm}_{idx_val}",
                        "idx": int(idx_val),
                        "variant_id": variant_id,
                        "raw_split": raw_split_name,
                        "split": split_norm,
                        "code": code_raw,
                        "code_clean": code_clean,
                        "norm_body_hash": normalize_code_hash(code_clean),
                        "body_hash": str(row.get("body_hash") or "").strip(),
                        "code_length": len(code_clean),
                        "loc": code_clean.count("\n") + 1 if code_clean else 0,
                        "token_count": int(token_count),
                        "label_raw": row.get("target"),
                        "status": status_val,
                        "partition_code": STATUS_TO_PARTITION.get(status_val, "P3"),
                        "cwe_raw": str(row.get("cwe") or "").strip(),
                        "cwe_id": _normalize_cwe(row.get("cwe")),
                        "commit_id": str(row.get("commit") or "").strip(),
                        "function_name": str(row.get("function_name") or "").strip(),
                        "language": "Java",
                    }
                )

    return pd.DataFrame(records), file_checksums


def run_six_rule_dq_gate(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """
    Execute the 6-rule Data Quality Gate on raw vulnerability records:
      DQ-01: Invalid, missing, or label-conflicting vulnerability target
      DQ-02: Empty or truncated Java method body (< 10 chars)
      DQ-03: Whitespace-normalized SHA-256 deduplication across ALL splits
      DQ-04: Zero cross-split commit_id leakage enforcement
      DQ-05: Canonical split ('train'|'val'|'test') and language ('Java') tags
      DQ-06: CWE normalization and CWE-UNMAPPED fallback mapping
    """
    df = raw_df.copy()

    # DQ-05 & DQ-06 profiling counts before filtering
    non_canonical_split_count = int((df["raw_split"] != df["split"]).sum())
    unmapped_cwe_count = int((df["cwe_id"] == "CWE-UNMAPPED").sum())

    # DQ-01a: valid binary target in {0, 1} and consistent status/target when known
    valid_label_mask = df["label_raw"].isin([0, 1, 0.0, 1.0, "0", "1"])
    non_empty_commit_mask = df["commit_id"].str.len() >= 4

    # DQ-02: minimum code body length
    valid_code_mask = df["code_clean"].str.len() >= 10

    # Parse clean labels provisionally for valid rows to detect conflicting hashes
    provisional_valid = valid_label_mask & valid_code_mask & non_empty_commit_mask
    conflict_hashes: set[str] = set()
    if provisional_valid.any():
        prov_df = df.loc[provisional_valid, ["norm_body_hash", "label_raw"]].copy()
        prov_df["label_int"] = prov_df["label_raw"].astype(float).astype(int)
        label_counts = prov_df.groupby("norm_body_hash")["label_int"].nunique()
        conflict_hashes = set(label_counts[label_counts > 1].index)

    conflict_mask = df["norm_body_hash"].isin(conflict_hashes)
    quarantine_mask = (~provisional_valid) | conflict_mask

    quarantined_df = df.loc[quarantine_mask].copy()
    reasons: list[str] = []
    for row in quarantined_df.itertuples():
        if row.label_raw not in (0, 1, 0.0, 1.0, "0", "1"):
            reasons.append("DQ-01: invalid or missing binary label")
        elif len(str(row.code_clean)) < 10:
            reasons.append("DQ-02: code body shorter than 10 characters")
        elif len(str(row.commit_id)) < 4:
            reasons.append("DQ-04: missing or invalid commit_id")
        else:
            reasons.append("DQ-01: conflicting binary labels for identical normalized code")
    quarantined_df["quarantine_reason"] = reasons

    clean_df = df.loc[~quarantine_mask].copy()
    clean_df["label"] = clean_df["label_raw"].astype(float).astype(int)

    # DQ-03: Cross-split whitespace-normalized SHA-256 deduplication.
    # Priority keeps test > val > train so held-out test functions are never dropped
    # and no duplicate body can remain in train or val.
    before_dedup = len(clean_df)
    clean_df["_split_prio"] = clean_df["split"].map(SPLIT_PRIORITY).fillna(99)
    clean_df = (
        clean_df.sort_values(by=["_split_prio", "idx"], ascending=[True, True])
        .drop_duplicates(subset=["norm_body_hash"], keep="first")
        .drop(columns=["_split_prio"])
        .copy()
    )
    duplicates_removed = int(before_dedup - len(clean_df))

    # DQ-04: Enforce zero commit_id overlap across splits
    commit_split_counts = clean_df.groupby("commit_id")["split"].nunique()
    cross_split_commits = set(commit_split_counts[commit_split_counts > 1].index)
    commit_leakage_removed = 0
    if cross_split_commits:
        commit_prio_map = (
            clean_df.assign(_sp=clean_df["split"].map(SPLIT_PRIORITY))
            .groupby("commit_id")["_sp"]
            .min()
            .to_dict()
        )
        keep_mask = clean_df.apply(
            lambda r: SPLIT_PRIORITY[r["split"]] == commit_prio_map[r["commit_id"]],
            axis=1,
        )
        commit_leakage_removed = int((~keep_mask).sum())
        clean_df = clean_df.loc[keep_mask].copy()

    # Deterministic ordering within each split
    clean_df["_split_prio"] = clean_df["split"].map(SPLIT_PRIORITY)
    clean_df = (
        clean_df.sort_values(by=["_split_prio", "idx"], ascending=[True, True])
        .drop(columns=["_split_prio"])
        .reset_index(drop=True)
    )

    invalid_or_conflict_count = int((~valid_label_mask | conflict_mask).sum())
    short_code_count = int((valid_label_mask & ~valid_code_mask).sum())

    dq_rules = [
        {
            "rule_code": "DQ-01",
            "rule_description": "Missing, invalid, or label-conflicting binary vulnerability target",
            "affected_rows": invalid_or_conflict_count,
            "remediation_action": "Quarantined to isolated quarantined_samples table",
        },
        {
            "rule_code": "DQ-02",
            "rule_description": "Empty or truncated Java method body (< 10 characters)",
            "affected_rows": short_code_count,
            "remediation_action": "Quarantined to isolated quarantined_samples table",
        },
        {
            "rule_code": "DQ-03",
            "rule_description": "Exact and whitespace-normalized duplicate code bodies across all splits",
            "affected_rows": duplicates_removed,
            "remediation_action": "Deduplicated via whitespace-normalized SHA-256 (priority: test > val > train)",
        },
        {
            "rule_code": "DQ-04",
            "rule_description": "Cross-split commit_id leakage across train / val / test",
            "affected_rows": commit_leakage_removed,
            "remediation_action": "Verified and enforced zero commit_id overlap across splits",
        },
        {
            "rule_code": "DQ-05",
            "rule_description": "Non-canonical split tags (valid -> val) and language standardization",
            "affected_rows": non_canonical_split_count,
            "remediation_action": "Standardized to {train, val, test} and Java",
        },
        {
            "rule_code": "DQ-06",
            "rule_description": "Unmapped/missing CWE identifiers (NVD-CWE-noinfo / NVD-CWE-Other)",
            "affected_rows": unmapped_cwe_count,
            "remediation_action": "Mapped to canonical CWE-UNMAPPED and linked to cwe_catalog",
        },
    ]
    return clean_df, quarantined_df, dq_rules


def verify_zero_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Verify zero sample_id, norm_body_hash, and commit_id overlap across
    train, val, and test partitions, and uniqueness of hashes within each split.
    """
    splits = {"train": train_df, "val": val_df, "test": test_df}
    within_split_checks: dict[str, Any] = {}
    for name, sdf in splits.items():
        n_rows = len(sdf)
        n_hashes = int(sdf["norm_body_hash"].nunique())
        n_ids = int(sdf["sample_id"].nunique())
        assert n_rows == n_hashes, f"Duplicate norm_body_hash found within {name}: {n_rows} vs {n_hashes}"
        assert n_rows == n_ids, f"Duplicate sample_id found within {name}: {n_rows} vs {n_ids}"
        within_split_checks[name] = {
            "rows": n_rows,
            "unique_hashes": n_hashes,
            "unique_commits": int(sdf["commit_id"].nunique()),
        }

    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    pairwise_audit: list[dict[str, Any]] = []
    for left, right in pairs:
        ldf, rdf = splits[left], splits[right]
        sample_overlap = len(set(ldf["sample_id"]) & set(rdf["sample_id"]))
        hash_overlap = len(set(ldf["norm_body_hash"]) & set(rdf["norm_body_hash"]))
        commit_overlap = len(set(ldf["commit_id"]) & set(rdf["commit_id"]))
        assert sample_overlap == 0, f"sample_id overlap between {left} and {right}: {sample_overlap}"
        assert hash_overlap == 0, f"norm_body_hash overlap between {left} and {right}: {hash_overlap}"
        assert commit_overlap == 0, f"commit_id overlap between {left} and {right}: {commit_overlap}"
        pairwise_audit.append(
            {
                "split_pair": f"{left} <-> {right}",
                "sample_overlap": sample_overlap,
                "hash_overlap": hash_overlap,
                "commit_overlap": commit_overlap,
                "status": "ZERO_LEAKAGE_PASS",
            }
        )

    return {
        "all_zero_leakage_passed": True,
        "within_split": within_split_checks,
        "pairwise": pairwise_audit,
    }


def _derive_cwe_severity(cwe_id: str, category: str) -> str:
    high_risk = {
        "CWE-78", "CWE-79", "CWE-89", "CWE-94", "CWE-119", "CWE-125",
        "CWE-287", "CWE-502", "CWE-611", "CWE-787", "CWE-918",
    }
    if cwe_id == "CWE-UNMAPPED":
        return "LOW"
    if cwe_id in high_risk or "Injection" in category or "Memory" in category or "Deserialization" in category:
        return "CRITICAL"
    return "HIGH"


def build_sqlite_warehouse(
    db_path: Path,
    clean_df: pd.DataFrame,
    quarantined_df: pd.DataFrame,
    dq_rules: list[dict[str, Any]],
    leakage_audit: dict[str, Any],
    cwe_ref_path: Path,
    variant_stats: list[dict[str, Any]],
) -> None:
    """Populate the 3NF SQLite warehouse following Group 5 schema + leakage audit."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    cwe_ref_df = pd.read_csv(cwe_ref_path)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE dataset_variants (
                variant_id TEXT PRIMARY KEY,
                variant_name TEXT NOT NULL,
                source_repo TEXT NOT NULL,
                sha256_checksum TEXT NOT NULL,
                total_raw_rows INTEGER NOT NULL,
                total_clean_rows INTEGER NOT NULL,
                positive_rows INTEGER NOT NULL,
                prevalence REAL NOT NULL
            );

            CREATE TABLE projects (
                project_id TEXT PRIMARY KEY,
                project_name TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'Java',
                security_tier TEXT NOT NULL
            );

            CREATE TABLE cwe_catalog (
                cwe_id TEXT PRIMARY KEY,
                cwe_name TEXT NOT NULL,
                abstraction TEXT NOT NULL,
                status TEXT NOT NULL,
                category TEXT NOT NULL,
                severity_level TEXT NOT NULL,
                description TEXT NOT NULL
            );

            CREATE TABLE vuln_commits (
                commit_id TEXT PRIMARY KEY,
                project_id TEXT NOT NULL REFERENCES projects(project_id),
                commit_partition TEXT NOT NULL,
                assigned_split TEXT NOT NULL CHECK (assigned_split IN ('train', 'val', 'test'))
            );

            CREATE TABLE java_functions (
                function_hash TEXT PRIMARY KEY,
                commit_id TEXT NOT NULL REFERENCES vuln_commits(commit_id),
                function_name TEXT NOT NULL,
                loc INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                code_length INTEGER NOT NULL,
                code_text TEXT NOT NULL
            );

            CREATE TABLE vulnerability_samples (
                sample_id TEXT PRIMARY KEY,
                idx INTEGER NOT NULL,
                function_hash TEXT NOT NULL REFERENCES java_functions(function_hash),
                variant_id TEXT NOT NULL REFERENCES dataset_variants(variant_id),
                split_name TEXT NOT NULL CHECK (split_name IN ('train', 'val', 'test')),
                cwe_id TEXT NOT NULL REFERENCES cwe_catalog(cwe_id),
                cwe_raw TEXT NOT NULL,
                partition_code TEXT NOT NULL CHECK (partition_code IN ('P1', 'P2', 'P3')),
                status TEXT NOT NULL,
                label INTEGER NOT NULL CHECK (label IN (0, 1)),
                dq_status TEXT NOT NULL CHECK (dq_status IN ('CLEAN', 'QUARANTINED'))
            );

            CREATE TABLE dq_audit_log (
                issue_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_code TEXT NOT NULL,
                rule_description TEXT NOT NULL,
                affected_rows INTEGER NOT NULL,
                remediation_action TEXT NOT NULL
            );

            CREATE TABLE quarantined_samples (
                sample_id TEXT PRIMARY KEY,
                split_name TEXT NOT NULL,
                function_hash TEXT NOT NULL,
                commit_id TEXT NOT NULL,
                code_text TEXT NOT NULL,
                label TEXT,
                quarantine_reason TEXT NOT NULL
            );

            CREATE TABLE split_leakage_audit (
                audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                split_pair TEXT NOT NULL,
                sample_overlap INTEGER NOT NULL,
                hash_overlap INTEGER NOT NULL,
                commit_overlap INTEGER NOT NULL,
                status TEXT NOT NULL
            );

            CREATE TABLE model_experiments (
                exp_id TEXT PRIMARY KEY,
                group_number INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                method_role TEXT NOT NULL,
                dataset_regime TEXT NOT NULL,
                policy_type TEXT NOT NULL,
                threshold REAL NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                minority_recall REAL NOT NULL,
                macro_f1 REAL NOT NULL,
                pr_auc REAL NOT NULL,
                decision_cost REAL NOT NULL,
                train_time_sec REAL NOT NULL
            );

            CREATE VIEW vw_clean_training_corpus AS
            SELECT
                s.sample_id,
                s.idx,
                s.variant_id,
                s.split_name,
                s.cwe_id,
                cwe.cwe_name,
                cwe.severity_level,
                s.partition_code,
                s.label,
                f.function_hash,
                f.function_name,
                f.loc,
                f.token_count,
                f.code_length,
                c.commit_id,
                c.project_id
            FROM vulnerability_samples s
            JOIN java_functions f ON s.function_hash = f.function_hash
            JOIN vuln_commits c ON f.commit_id = c.commit_id
            JOIN cwe_catalog cwe ON s.cwe_id = cwe.cwe_id
            WHERE s.dq_status = 'CLEAN';
            """
        )

        cur.executemany(
            "INSERT INTO dataset_variants VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    v["variant_id"],
                    v["variant_name"],
                    PUBLIC_DATASET_URL,
                    v["sha256_checksum"],
                    v["total_raw_rows"],
                    v["total_clean_rows"],
                    v["positive_rows"],
                    v["prevalence"],
                )
                for v in variant_stats
            ],
        )

        # Upstream JSONL does not ship owner/repo slugs, only commit SHA hashes
        project_id = "rmusab/vul-llm-finetune-java"
        cur.execute(
            "INSERT INTO projects VALUES (?, ?, 'Java', 'Tier-1 Audited OSS Commits')",
            (project_id, "vul-llm-finetune Java Corpus (Shestov et al. 2025)"),
        )

        # Populate CWE catalog from reference CSV + any extra CWE IDs seen in corpus
        cwe_rows: list[tuple[str, str, str, str, str, str, str]] = []
        known_cwes: set[str] = set()
        for row in cwe_ref_df.itertuples():
            cid = str(row.cwe_id).strip().upper()
            known_cwes.add(cid)
            cat = str(getattr(row, "category", "Unspecified"))
            cwe_rows.append(
                (
                    cid,
                    str(getattr(row, "name", cid)),
                    str(getattr(row, "abstraction", "Base")),
                    str(getattr(row, "status", "Stable")),
                    cat,
                    _derive_cwe_severity(cid, cat),
                    str(getattr(row, "description", "")),
                )
            )
        for cid in sorted(set(clean_df["cwe_id"].unique()) - known_cwes):
            if cid == "CWE-UNMAPPED":
                cwe_rows.append(
                    (
                        "CWE-UNMAPPED",
                        "Unmapped / Non-Vulnerable or Unspecified CWE",
                        "Category",
                        "Unmapped",
                        "General",
                        "LOW",
                        "Fallback identifier for NVD-CWE-noinfo, NVD-CWE-Other, or unmapped records.",
                    )
                )
            else:
                cwe_rows.append(
                    (
                        cid,
                        f"MITRE {cid}",
                        "Unknown",
                        "External",
                        "Security Weakness",
                        _derive_cwe_severity(cid, "Security Weakness"),
                        f"Present in vul-llm-finetune Java dataset; outside core Lab 4 subset ({cid}).",
                    )
                )
        cur.executemany(
            "INSERT OR IGNORE INTO cwe_catalog VALUES (?, ?, ?, ?, ?, ?, ?)",
            cwe_rows,
        )

        # Populate commits (each commit belongs to exactly one split by DQ-04)
        commit_groups = (
            clean_df.groupby("commit_id", as_index=False)
            .agg(partition_code=("partition_code", "min"), split=("split", "first"))
        )
        cur.executemany(
            "INSERT INTO vuln_commits VALUES (?, ?, ?, ?)",
            [
                (r.commit_id, project_id, r.partition_code, r.split)
                for r in commit_groups.itertuples()
            ],
        )

        # Populate unique Java functions
        cur.executemany(
            "INSERT INTO java_functions VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r.norm_body_hash,
                    r.commit_id,
                    r.function_name,
                    int(r.loc),
                    int(r.token_count),
                    int(r.code_length),
                    r.code_clean,
                )
                for r in clean_df.itertuples()
            ],
        )

        # Populate governed clean samples
        cur.executemany(
            "INSERT INTO vulnerability_samples VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'CLEAN')",
            [
                (
                    r.sample_id,
                    int(r.idx),
                    r.norm_body_hash,
                    r.variant_id,
                    r.split,
                    r.cwe_id,
                    r.cwe_raw,
                    r.partition_code,
                    r.status,
                    int(r.label),
                )
                for r in clean_df.itertuples()
            ],
        )

        # Populate quarantined samples
        cur.executemany(
            "INSERT INTO quarantined_samples VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r.sample_id,
                    r.split,
                    r.norm_body_hash,
                    r.commit_id,
                    r.code_clean,
                    str(r.label_raw),
                    r.quarantine_reason,
                )
                for r in quarantined_df.itertuples()
            ],
        )

        # Populate DQ audit log & leakage audit
        cur.executemany(
            "INSERT INTO dq_audit_log (rule_code, rule_description, affected_rows, remediation_action) VALUES (?, ?, ?, ?)",
            [
                (d["rule_code"], d["rule_description"], int(d["affected_rows"]), d["remediation_action"])
                for d in dq_rules
            ],
        )
        cur.executemany(
            "INSERT INTO split_leakage_audit (split_pair, sample_overlap, hash_overlap, commit_overlap, status) VALUES (?, ?, ?, ?, ?)",
            [
                (
                    p["split_pair"],
                    int(p["sample_overlap"]),
                    int(p["hash_overlap"]),
                    int(p["commit_overlap"]),
                    p["status"],
                )
                for p in leakage_audit["pairwise"]
            ],
        )
        conn.commit()
    finally:
        conn.close()


def generate_prevalence_shift_batches(
    test_df: pd.DataFrame,
    regimes: list[dict[str, Any]] | None = None,
    disjoint: bool = True,
    seed: int = 42,
    train_df: pd.DataFrame | None = None,
    val_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """
    Generate held-out test batches with shifted positive-class proportions
    drawn STRICTLY from test_df for Group 9's prevalence-shift experiment.

    Each entry in `regimes` may specify either:
      - {"name": str, "band": str, "n_pos": int, "n_neg": int}
      - {"name": str, "band": str, "target_prevalence": float, "n_samples": int}

    Default regimes (when None) partition test_df into 3 disjoint batches using
    all 119 test positives:
      1. realistic_imbalanced (~2.70%):  39 pos + 1,405 neg = 1,444
      2. medium_shift         (~15.00%): 39 pos +   221 neg =   260
      3. balanced_shift       (~48.24%): 41 pos +    44 neg =    85
    """
    if test_df.empty:
        raise ValueError("test_df cannot be empty")
    if "split" in test_df.columns and not (test_df["split"] == "test").all():
        raise ValueError("generate_prevalence_shift_batches requires held-out test records only")

    if regimes is None:
        regimes = [
            {"name": "realistic_imbalanced", "band": "low", "n_pos": 39, "n_neg": 1405},
            {"name": "medium_shift", "band": "medium", "n_pos": 39, "n_neg": 221},
            {"name": "balanced_shift", "band": "high", "n_pos": 41, "n_neg": 44},
        ]

    rng = np.random.default_rng(seed)
    pos_pool = test_df.loc[test_df["label"] == 1].copy()
    neg_pool = test_df.loc[test_df["label"] == 0].copy()

    pos_indices = pos_pool.index.to_numpy().copy()
    neg_indices = neg_pool.index.to_numpy().copy()
    rng.shuffle(pos_indices)
    rng.shuffle(neg_indices)

    pos_cursor = 0
    neg_cursor = 0
    batches: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    test_sample_ids = set(test_df["sample_id"])
    forbidden_ids: set[str] = set()
    if train_df is not None:
        forbidden_ids.update(train_df["sample_id"])
    if val_df is not None:
        forbidden_ids.update(val_df["sample_id"])

    for batch_idx, spec in enumerate(regimes, start=1):
        if "n_pos" in spec and "n_neg" in spec:
            n_pos = int(spec["n_pos"])
            n_neg = int(spec["n_neg"])
        elif "target_prevalence" in spec and "n_samples" in spec:
            n_total = int(spec["n_samples"])
            n_pos = max(1, int(round(float(spec["target_prevalence"]) * n_total)))
            n_neg = n_total - n_pos
        else:
            raise ValueError(f"Invalid regime spec: {spec}")

        if disjoint:
            if pos_cursor + n_pos > len(pos_indices):
                raise ValueError(
                    f"Requested {n_pos} disjoint positives for batch '{spec['name']}', "
                    f"but only {len(pos_indices) - pos_cursor} remain in test_df."
                )
            if neg_cursor + n_neg > len(neg_indices):
                raise ValueError(
                    f"Requested {n_neg} disjoint negatives for batch '{spec['name']}', "
                    f"but only {len(neg_indices) - neg_cursor} remain in test_df."
                )
            chosen_pos = pos_indices[pos_cursor : pos_cursor + n_pos]
            chosen_neg = neg_indices[neg_cursor : neg_cursor + n_neg]
            pos_cursor += n_pos
            neg_cursor += n_neg
        else:
            if n_pos > len(pos_indices) or n_neg > len(neg_indices):
                raise ValueError("Requested batch counts exceed test_df class counts")
            chosen_pos = rng.choice(pos_indices, size=n_pos, replace=False)
            chosen_neg = rng.choice(neg_indices, size=n_neg, replace=False)

        combined_idx = np.concatenate([chosen_pos, chosen_neg])
        rng.shuffle(combined_idx)
        batch_df = test_df.loc[combined_idx].reset_index(drop=True)

        batch_sids = set(batch_df["sample_id"])
        assert batch_sids.issubset(test_sample_ids), "Batch contains non-test sample_id"
        if forbidden_ids:
            assert batch_sids.isdisjoint(forbidden_ids), "Batch leaks train/val sample_id"
        if disjoint:
            assert batch_sids.isdisjoint(seen_sample_ids), "Overlap detected across disjoint test batches"
            seen_sample_ids.update(batch_sids)

        actual_pos = int((batch_df["label"] == 1).sum())
        actual_neg = int((batch_df["label"] == 0).sum())
        actual_prev = actual_pos / len(batch_df)

        batches.append(
            {
                "batch_id": batch_idx,
                "regime_name": str(spec["name"]),
                "prevalence_band": str(spec.get("band", "custom")),
                "n_samples": int(len(batch_df)),
                "n_pos": actual_pos,
                "n_neg": actual_neg,
                "actual_prevalence": round(actual_prev, 6),
                "disjoint_from_prior_batches": bool(disjoint),
                "df": batch_df,
            }
        )

    return batches


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    n_total = int(len(df))
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    part_counts = df["partition_code"].value_counts().to_dict()
    return {
        "n_samples": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "positive_prevalence": round(n_pos / n_total, 6) if n_total else 0.0,
        "unique_norm_hashes": int(df["norm_body_hash"].nunique()),
        "unique_commits": int(df["commit_id"].nunique()),
        "partition_counts": {k: int(v) for k, v in sorted(part_counts.items())},
    }


def _build_data_dictionary() -> list[dict[str, str]]:
    return [
        {"field": "sample_id", "type": "string", "description": "Unique canonical sample identifier (<variant>_<split>_<idx>)."},
        {"field": "idx", "type": "int64", "description": "Original integer sample index from vul-llm-finetune JSONL."},
        {"field": "variant_id", "type": "string", "description": "Dataset regime tag ('X1_with_P3' primary imbalanced or 'X1_without_P3' balanced P1+P2)."},
        {"field": "split", "type": "string", "description": "Canonical partition ('train', 'val', or 'test'), commit-isolated and deduplicated."},
        {"field": "label", "type": "int32", "description": "Binary target: 1 = vulnerable Java method (P1), 0 = fixed/non-vulnerable (P2/P3)."},
        {"field": "status", "type": "string", "description": "Upstream annotation status ('VULNERABLE', 'FIXED', 'NOT_VULNERABLE')."},
        {"field": "partition_code", "type": "string", "description": "Shestov et al. (2025) partition: P1 (vulnerable), P2 (fixed pair), P3 (other safe repo methods)."},
        {"field": "cwe_id", "type": "string", "description": "Normalized MITRE CWE identifier (or 'CWE-UNMAPPED' for NVD-CWE-noinfo/Other)."},
        {"field": "cwe_raw", "type": "string", "description": "Original CWE string from raw JSONL before normalization."},
        {"field": "commit_id", "type": "string", "description": "Git commit SHA hash used as the zero-leakage group split boundary."},
        {"field": "function_name", "type": "string", "description": "Java method name parsed from commit diff."},
        {"field": "norm_body_hash", "type": "string", "description": "Whitespace-normalized SHA-256 hash of code_clean for cross-split deduplication."},
        {"field": "body_hash", "type": "string", "description": "Upstream SHA-1 body_hash metadata from JSONL."},
        {"field": "code_clean", "type": "string", "description": "Stripped Java method source body (>= 10 characters)."},
        {"field": "code_length", "type": "int32", "description": "Character length of code_clean."},
        {"field": "loc", "type": "int32", "description": "Line count of code_clean."},
        {"field": "token_count", "type": "int32", "description": "Token count from upstream code_tokens list."},
        {"field": "language", "type": "string", "description": "Programming language tag, standardized to 'Java'."},
    ]


def run_data_pipeline(
    with_p3_dir: Path = DEFAULT_WITH_P3_DIR,
    without_p3_dir: Path = DEFAULT_WITHOUT_P3_DIR,
    cwe_ref_path: Path = DEFAULT_CWE_REF_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Run the full Endterm II Group 9 data pipeline, DB load, and manifest generation."""
    splits_dir = outputs_dir / "splits"
    db_path = outputs_dir / "endterm_group9_warehouse.db"
    manifest_path = outputs_dir / "dataset_manifest.json"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load primary imbalanced regime (X1_with_P3) and secondary reference (X1_without_P3)
    raw_wp3_df, wp3_checksums = _load_jsonl_regime(with_p3_dir, "X1_with_P3")
    raw_wop3_df, wop3_checksums = _load_jsonl_regime(without_p3_dir, "X1_without_P3")

    # 2. Run 6-rule Data Quality Gate on primary regime (X1_with_P3)
    clean_df, quarantined_df, dq_rules = run_six_rule_dq_gate(raw_wp3_df)

    # Also compute clean stats for X1_without_P3 metadata tracking
    clean_wop3_df, _, _ = run_six_rule_dq_gate(raw_wop3_df)

    train_df = clean_df.loc[clean_df["split"] == "train"].reset_index(drop=True)
    val_df = clean_df.loc[clean_df["split"] == "val"].reset_index(drop=True)
    test_df = clean_df.loc[clean_df["split"] == "test"].reset_index(drop=True)

    # 3. Assert zero leakage across train / val / test
    leakage_audit = verify_zero_leakage(train_df, val_df, test_df)

    # 4. Save clean split CSVs (preserving clean UTF-8 Java source bodies)
    export_cols = [
        "sample_id", "idx", "variant_id", "split", "label", "status",
        "partition_code", "cwe_id", "cwe_raw", "commit_id", "function_name",
        "norm_body_hash", "body_hash", "code_clean", "code_length", "loc",
        "token_count", "language",
    ]
    train_csv = splits_dir / "train_clean.csv"
    val_csv = splits_dir / "val_clean.csv"
    test_csv = splits_dir / "test_clean.csv"
    train_df[export_cols].to_csv(train_csv, index=False, encoding="utf-8")
    val_df[export_cols].to_csv(val_csv, index=False, encoding="utf-8")
    test_df[export_cols].to_csv(test_csv, index=False, encoding="utf-8")

    # 5. Build 3NF SQLite warehouse
    wp3_combined_sha = hashlib.sha256(
        "|".join(v["sha256"] for v in wp3_checksums.values()).encode("utf-8")
    ).hexdigest()
    wop3_combined_sha = hashlib.sha256(
        "|".join(v["sha256"] for v in wop3_checksums.values()).encode("utf-8")
    ).hexdigest()
    variant_stats = [
        {
            "variant_id": "X1_with_P3",
            "variant_name": "Imbalanced Full Benchmark (P1+P2+P3, Primary Group 9 Corpus)",
            "sha256_checksum": wp3_combined_sha,
            "total_raw_rows": int(len(raw_wp3_df)),
            "total_clean_rows": int(len(clean_df)),
            "positive_rows": int((clean_df["label"] == 1).sum()),
            "prevalence": round(float((clean_df["label"] == 1).mean()), 6),
        },
        {
            "variant_id": "X1_without_P3",
            "variant_name": "Balanced Commit-Pair Benchmark (P1+P2 Reference Metadata)",
            "sha256_checksum": wop3_combined_sha,
            "total_raw_rows": int(len(raw_wop3_df)),
            "total_clean_rows": int(len(clean_wop3_df)),
            "positive_rows": int((clean_wop3_df["label"] == 1).sum()),
            "prevalence": round(float((clean_wop3_df["label"] == 1).mean()), 6),
        },
    ]
    build_sqlite_warehouse(
        db_path=db_path,
        clean_df=clean_df,
        quarantined_df=quarantined_df,
        dq_rules=dq_rules,
        leakage_audit=leakage_audit,
        cwe_ref_path=cwe_ref_path,
        variant_stats=variant_stats,
    )

    # 6. Verify default prevalence-shift held-out test batches
    shift_batches = generate_prevalence_shift_batches(
        test_df=test_df,
        disjoint=True,
        seed=42,
        train_df=train_df,
        val_df=val_df,
    )
    batch_manifest_summary = [
        {k: v for k, v in b.items() if k != "df"}
        for b in shift_batches
    ]

    # 7. Write dataset_manifest.json
    manifest: dict[str, Any] = {
        "dataset_name": "Shestov et al. (2025) Java Vulnerability Detection — Endterm II Group 9 Governed Corpus",
        "project": "MSITM 5134 Endterm II — Group 9: Class Imbalance and Cost-Sensitive Decisions",
        "version": DATASET_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "public_dataset_url": PUBLIC_DATASET_URL,
        "reference_citation": PAPER_REFERENCE,
        "license_note": LICENSE_NOTE,
        "primary_regime": "X1_with_P3",
        "source_checksums": {
            "X1_with_P3": wp3_checksums,
            "X1_without_P3": wop3_checksums,
            "cwe_reference.csv": {
                "path": str(cwe_ref_path),
                "sha256": compute_file_sha256(cwe_ref_path),
                "size_bytes": cwe_ref_path.stat().st_size,
            },
        },
        "regimes": variant_stats,
        "preprocessing_and_dq_gate": {
            "raw_rows_primary": int(len(raw_wp3_df)),
            "quarantined_rows": int(len(quarantined_df)),
            "duplicates_removed_cross_split": int(dq_rules[2]["affected_rows"]),
            "clean_rows_primary": int(len(clean_df)),
            "deduplication_priority": "test > val > train (whitespace-normalized SHA-256)",
            "rules": dq_rules,
        },
        "splits": {
            "train": _split_summary(train_df),
            "val": _split_summary(val_df),
            "test": _split_summary(test_df),
        },
        "zero_leakage_assertions": leakage_audit,
        "prevalence_shift_test_batches_default": batch_manifest_summary,
        "data_dictionary": _build_data_dictionary(),
        "artifacts": {
            "sqlite_warehouse": {
                "path": str(db_path),
                "sha256": compute_file_sha256(db_path),
                "size_bytes": db_path.stat().st_size,
            },
            "train_clean_csv": {
                "path": str(train_csv),
                "sha256": compute_file_sha256(train_csv),
                "size_bytes": train_csv.stat().st_size,
            },
            "val_clean_csv": {
                "path": str(val_csv),
                "sha256": compute_file_sha256(val_csv),
                "size_bytes": val_csv.stat().st_size,
            },
            "test_clean_csv": {
                "path": str(test_csv),
                "sha256": compute_file_sha256(test_csv),
                "size_bytes": test_csv.stat().st_size,
            },
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_clean_splits(
    outputs_dir: Path = OUTPUTS_DIR,
    rebuild_if_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load the strictly independent governed train, val, and test DataFrames.
    Automatically runs the pipeline if split CSVs do not yet exist, and asserts
    zero cross-split hash/commit leakage before returning.
    """
    splits_dir = outputs_dir / "splits"
    train_csv = splits_dir / "train_clean.csv"
    val_csv = splits_dir / "val_clean.csv"
    test_csv = splits_dir / "test_clean.csv"

    if not (train_csv.is_file() and val_csv.is_file() and test_csv.is_file()):
        if not rebuild_if_missing:
            raise FileNotFoundError(f"Clean split files not found in {splits_dir}")
        run_data_pipeline(outputs_dir=outputs_dir)

    train_df = pd.read_csv(train_csv, keep_default_na=False)
    val_df = pd.read_csv(val_csv, keep_default_na=False)
    test_df = pd.read_csv(test_csv, keep_default_na=False)

    for sdf in (train_df, val_df, test_df):
        sdf["label"] = sdf["label"].astype(int)
        sdf["idx"] = sdf["idx"].astype(int)

    verify_zero_leakage(train_df, val_df, test_df)
    return train_df, val_df, test_df


if __name__ == "__main__":
    summary = run_data_pipeline()
    print("=== Endterm II Group 9 Data Pipeline Complete ===")
    print(f"Manifest written: {MANIFEST_PATH}")
    print(f"SQLite warehouse: {DB_PATH}")
    for sp_name, sp_info in summary["splits"].items():
        print(
            f"  {sp_name:5s}: n={sp_info['n_samples']:,}, "
            f"pos={sp_info['n_positive']:,} ({sp_info['positive_prevalence']*100:.2f}%), "
            f"commits={sp_info['unique_commits']:,}"
        )
    print("Zero-leakage assertions passed:", summary["zero_leakage_assertions"]["all_zero_leakage_passed"])
    print("Default held-out prevalence-shift batches:")
    for b in summary["prevalence_shift_test_batches_default"]:
        print(
            f"  Batch {b['batch_id']} ({b['regime_name']}, band={b['prevalence_band']}): "
            f"n={b['n_samples']}, pos={b['n_pos']} ({b['actual_prevalence']*100:.2f}%)"
        )
