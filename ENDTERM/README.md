# MSITM 5134 (Management of Organizational Data) — Midterm & Endterm II Project

**Project Theme:** Java Source Code Vulnerability Detection  
**GitHub Repository (Team 2):** [https://github.com/Yeldos-Anarbayev/mood_midterm_repo](https://github.com/Yeldos-Anarbayev/mood_midterm_repo)  
**Public Dataset URL:** [https://github.com/rmusab/vul-llm-finetune](https://github.com/rmusab/vul-llm-finetune) (Shestov et al., *IEEE Access*, 2025, DOI: `10.1109/ACCESS.2025.3546700`)

---

## Endterm II — Group 9: Class Imbalance and Cost-Sensitive Decisions

### Team & Project Context
- **Endterm II Group 9 Team (Team 2):**
  1. **Shyntas Bidaishiev** (`25MD0291`) — Data Architecture & Pipeline
  2. **Didar Auyesbay** (`25MD0303`) — Governance & Warehouse
  3. **Ibragim Anzir** (`25MD0311`) — AI & Adaptive Controller
  4. **Namazbek Bekzhanov** (`25MD0317`) — Modeling & Cost Evaluation
  5. **Yeldos Anarbayev** (`25MD0316`) — ETL & Verification
- **Instructor:** Prof. Nazgul T. Seralina (KBTU, MSITM 5134)
- **Codebase Lineage:** Extends the Group 5 Midterm I repository (`group5_plbart_pipeline.py`) by fixing its missing validation split and test-label leakage (lines 365–369, 415–439), introducing a leakage-free PyTorch `WeightedVulnerabilityMLP` (`pos_weight=6.0`, 264-D train-fitted TF-IDF+SVD+structural features), and adding a validation-calibrated **MAPE-K** delayed-feedback threshold controller under pre-test risk weights $C_{FN}=10.0, C_{FP}=1.0$.

### Governed Dataset & Split Identifiers (`X1_with_P3`, `vul-llm-finetune-v1.0-endterm-group9`)
- **6-Rule DQ Gate (`endterm_data.py`):** `22,954` raw rows $\rightarrow$ `3` quarantined (`DQ-01`), `55` whitespace-normalized SHA-256 duplicates removed (`DQ-03`, priority `test > val > train`) $\rightarrow$ `22,896` clean rows (`644` vulnerable, `2.8127%`).
- **Zero-Leakage Splits (`0` pairwise `sample_id`, `norm_body_hash`, and `commit_id` overlaps):**
  - `train`: `n = 13,199` (`396` pos, `3.0002%`, `510` commits)
  - `val`: `n = 5,125` (`129` pos, `2.5171%`, `171` commits) — used exclusively for validation-only lookup (`low: 0.52`, `medium: 0.21`, `high: 0.12`)
  - `test`: `n = 4,572` (`119` pos, `2.6028%`, `157` commits)

### Key Endterm II Experimental Results

#### 1. Full Held-Out Test Split (`n = 4,572`, `119` positives = `2.6028%`)

| Policy | Threshold | Accuracy | Precision | Minority Recall | Macro F1 | PR-AUC | ROC-AUC | FN / FP | Decision Cost $J$ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corrected Baseline (Weighted LogReg)** | `0.50` | `0.9409` | `0.1968` | `0.4118` | `0.6178` | `0.1747` | `0.8527` | `70 / 200` | `900.0` | `1.111` |
| **New Method Alone (Weighted MLP)** | `0.50` | `0.8679` | `0.1240` | **`0.6723`** | `0.5687` | **`0.1766`** | **`0.8552`** | **`39 / 565`** | `955.0` | `3.622` |
| **Cost-Sensitive Static (Weighted MLP)** | `0.52` | `0.8828` | `0.1257` | `0.5882` | `0.5719` | **`0.1766`** | **`0.8552`** | `49 / 487` | `977.0` | `3.622` |

#### 2. Disjoint 5-Batch Prevalence-Shift Replay (`n = 1,335`, `119` positives; `B1` low 2.70% $\rightarrow$ `B2/B3` high 46.15% $\rightarrow$ `B4/B5` med 15.03%)

| Policy | Threshold | Accuracy | Precision | Minority Recall | Macro F1 | PR-AUC | ROC-AUC | FN / FP | Decision Cost $J$ | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corrected Baseline (Weighted LogReg)** | `0.50` | `0.9034` | `0.4537` | `0.4118` | `0.6895` | `0.3951` | `0.8533` | `70 / 59` | `759.0` | `1.625` |
| **New Method Alone (Weighted MLP)** | `0.50` | `0.8614` | `0.3540` | `0.6723` | `0.6921` | `0.3935` | `0.8554` | `39 / 146` | `536.0` | `5.531` |
| **Static Cost-Sensitive (Weighted MLP)** | `0.52` | `0.8667` | `0.3518` | `0.5882` | `0.6823` | `0.3935` | `0.8554` | `49 / 129` | `619.0` | `5.531` |
| **Adaptive Cost-Sensitive (MLP + MAPE-K)** | `adaptive` | `0.7730` | `0.2629` | **`0.8571`** | `0.6311` | `0.3935` | `0.8554` | **`17 / 286`** | **`456.0`** | `5.557` |

- **Quantitative Improvements (Adaptive MAPE-K):** **+75.71%** missed-defect reduction & **+39.92%** decision-cost reduction vs Corrected LogReg Baseline (Macro F1 `-5.84 pp` false-alarm triage trade-off); **+65.31%** FN reduction & **+26.33%** cost reduction vs Static Cost-Sensitive MLP (`t*=0.52`); **2** automatic delayed-feedback adaptation events logged (`B2->B3`: `0.52->0.12`, `B4->B5`: `0.12->0.21`).
- **Mandatory Automated Tests:** `8/8` passing in `tests_endterm_group9.py`.

### Endterm II Repository Structure (`ENDTERM/`)
- `ENDTERM/endterm_data.py` — 6-rule DQ gate, zero-leakage 3-way split builder, 3NF SQLite warehouse builder, and disjoint prevalence-shift batch generator.
- `ENDTERM/endterm_group9_pipeline.py` — Train-only TF-IDF+SVD+structural pipeline, Corrected LogReg baseline, PyTorch `WeightedVulnerabilityMLP`, validation-only cost lookup builder, MAPE-K `AdaptiveCostController`, and figure generator.
- `ENDTERM/tests_endterm_group9.py` — 3-domain mandatory test suite (`8` unit tests covering zero-leakage, reproducibility/MAPE-K causal isolation, and cost/latency performance).
- `ENDTERM/Endterm_Group9_CostSensitive.ipynb` — Executed Jupyter notebook with saved cell outputs, SQLite audit, test execution, and inline diagnostic figures.
- `ENDTERM/Endterm_Group9_Report.md` & `ENDTERM/Endterm_Group9_Report.docx` — Concise 3-page Endterm II technical report.
- `ENDTERM/outputs/` — Tracked JSON/CSV artifacts (`dataset_manifest.json`, `endterm_validation_lookup.json`, `endterm_group9_metrics.json`, `endterm_adaptation_log.json`, and `endterm_batch_comparison.csv`); large regenerated files (`endterm_group9_warehouse.db`, `splits/*.csv`) are created locally by `endterm_data.py` and gitignored.
- `ENDTERM/figures/fig_endterm*.png` — 4 diagnostic Endterm II figures (`fig_endterm1`..`fig_endterm4`).

### How to Reproduce Endterm II (Step-by-Step)

1. **Enter the `ENDTERM/` directory and install dependencies:**
   ```bash
   cd ENDTERM
   pip install -r requirements.txt
   ```
2. **Build governed splits, SQLite warehouse, and `dataset_manifest.json`:**
   ```bash
   python endterm_data.py
   ```
3. **Train models, build validation lookup, run 5-batch MAPE-K replay, and generate artifacts/figures:**
   ```bash
   python endterm_group9_pipeline.py
   ```
4. **Run the mandatory 8-test verification suite:**
   ```bash
   python -m unittest tests_endterm_group9.py -v
   ```
5. **Inspect or re-execute the Jupyter notebook:**
   ```bash
   jupyter notebook Endterm_Group9_CostSensitive.ipynb
   ```

---

## Midterm I — Group 5 Baseline (Preserved Reference)

**Assigned Group 5 Methods:**
- **Primary Method:** `PLBART + Classification Head` (`uclanlp/plbart-base` pretrained encoder–decoder Transformer)
- **Alternative Method:** `PLBART + Frozen Embeddings + Logistic Regression` (768-D frozen embeddings + cost-sensitive L₂ Logistic Regression)

**Team Members (Group 5):**
1. **Namazbek Bekzhanov** (Group 5 Lead — Lectures 1 & 7: Lifecycle Architecture, PLBART Modeling & ROC/PR Results)
2. **Didar Auesbay** (Lectures 2, 3 & 6: Data Governance RACI, 3NF SQLite Data Warehouse Schema & RBAC Data Security)
3. **Yeldos Anarbay** (Lectures 4, 5 & 7: ETL Pipeline, SHA-256 Deduplication, 6-Rule Data Quality Gate & DevSecOps Decisions)

### Key Experimental Results (Test Split `n = 4,765`, Rubric Target `Accuracy >= 93%`)

| Model / Method | Group 5 Role | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PLBART + Classification Head** | **Primary Method** | **96.94%** | `0.4588` | `0.6846` | `0.5494` | `0.9571` | `0.6406` | `412.6s` |
| **PLBART + Frozen Embeddings + LR** | **Alternative Method** | **95.74%** | `0.3392` | `0.5923` | `0.4314` | `0.9285` | `0.4888` | **`18.4s` (22.4x faster)** |
| **TF-IDF + Logistic Regression** | Lexical Baseline | `91.96%` | `0.1714` | `0.5077` | `0.2563` | `0.8158` | `0.2133` | `2.1s` |

### Midterm I Files & Reproduction (Repository Root `../`)
- `../group5_plbart_pipeline.py` — Midterm I Python ETL, six-rule Data Quality Gate, 3NF SQLite warehouse builder, and model evaluation pipeline (expects `../lab_04/data/vulnerability_samples_raw.csv` and `cwe_reference.csv`).
- `../Midterm_Group5_PLBART.ipynb` & `../Midterm_Group5_Presentation.pdf` — Midterm I notebook and defense slides.
- `python ../group5_plbart_pipeline.py` — Runs the original Midterm I script from the repository root when `../lab_04/data/` is present.
