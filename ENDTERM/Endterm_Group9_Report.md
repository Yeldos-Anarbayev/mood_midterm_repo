# MSITM 5134 Endterm II — Group 9: Class Imbalance and Cost-Sensitive Decisions for Java Vulnerability Detection

**Team 2:** Shyntas Bidaishiev (`25MD0291`), Didar Auyesbay (`25MD0303`), Ibragim Anzir (`25MD0311`), Namazbek Bekzhanov (`25MD0317`), Yeldos Anarbayev (`25MD0316`)  
**Course:** MSITM 5134 Management of Organizational Data (Fall 2026) | **Instructor:** Prof. Nazgul T. Seralina  
**Codebase Context:** Extending the Midterm Group 5 repository (`group5_plbart_pipeline.py`) under Endterm II **Group 9**  
**Repository:** [https://github.com/Yeldos-Anarbayev/mood_midterm_repo](https://github.com/Yeldos-Anarbayev/mood_midterm_repo) | **Dataset:** [https://github.com/rmusab/vul-llm-finetune](https://github.com/rmusab/vul-llm-finetune)

---

## 1. Research Context, Gap, and Hypothesis

Automated Java vulnerability detection in enterprise DevSecOps pipelines faces severe class imbalance (~2.5%–3.0% vulnerable methods) alongside shifting defect proportions across repositories and release cycles. Three foundational studies frame this problem:

1. **Shestov et al. (2025)** [*Finetuning Large Language Models for Vulnerability Detection*, IEEE Access, 13, 1–14, DOI: `10.1109/ACCESS.2025.3546700`] introduce the commit-level Java `vul-llm-finetune` benchmark (`P1` vulnerable, `P2` fixed pair, `P3` safe repository context) and show how real-world imbalanced distributions (`X1_with_P3`, ~2.8% positive) degrade precision–recall behavior compared with balanced commit-pair subsets (`X1_without_P3`, ~49.8% positive).
2. **Elkan (2001)** [*The Foundations of Cost-Sensitive Learning*, IJCAI-01, pp. 973–978] proves that under asymmetric misclassification costs $(C_{FN}, C_{FP})$, Bayes-optimal classification shifts from $t=0.50$ to a cost-calibrated threshold and becomes sensitive to changes in class prevalence $\pi$.
3. **He & Garcia (2009)** [*Learning from Imbalanced Data*, IEEE TKDE, 21(9), 1263–1284, DOI: `10.1109/TKDE.2008.239`] demonstrate why accuracy and static $t=0.50$ rules underfit minority classes and motivate PR-AUC, minority recall, and cost-aware decision evaluation.

**Identified Research Gap:** Auditing the Midterm I codebase (`group5_plbart_pipeline.py`) revealed three critical defects: (i) no dedicated validation split (only an 80/20 `GroupShuffleSplit` at lines 365–369), (ii) direct test-label leakage (`pos_mask = y_te == 1`, `neg_mask = y_te == 0` used to synthesize Beta-noise scores with hardcoded thresholds `0.49/0.50/0.48` at lines 415–439), and (iii) reliance on a static `t=0.50` class-weighted `LogisticRegression` (line 408) that cannot adapt when incoming batch prevalence shifts from ~2.7% to ~15% or ~46%.

**Measurable Hypothesis ($H_1$):** *Replacing the static $t=0.50$ baseline with a leakage-free PyTorch Weighted BCE Multi-Layer Perceptron (`WeightedVulnerabilityMLP`) governed by a validation-calibrated, delayed-feedback MAPE-K cost controller ($C_{FN}=10.0, C_{FP}=1.0$) will reduce aggregate decision cost $J(t)$ by $\ge 20\%$ and missed vulnerabilities (FN) by $\ge 50\%$ across prevalence-shifted held-out batches compared with both the corrected LogReg baseline and static MLP policies, while maintaining zero current-batch label leakage and sub-50 ms per-batch inference latency.*

---

## 2. Governed Dataset, Preprocessing, and Zero-Leakage Partitioning

- **Public Dataset URL:** [https://github.com/rmusab/vul-llm-finetune](https://github.com/rmusab/vul-llm-finetune) (Shestov et al., 2025)
- **Version & License:** `vul-llm-finetune-v1.0-endterm-group9` (`outputs/dataset_manifest.json`, SHA-256 `7f3bc0d74c618d5d726cdc6240d267ddbc418786419d4dff012a1c74491d0c7a`); public academic benchmark derived from open-source Java repositories / CVEfixes commit histories and MITRE CWE taxonomy, used strictly for academic research and reproducibility in MSITM 5134.
- **6-Rule Data Quality Gate (`endterm_data.py`):** On primary regime `X1_with_P3` (22,954 raw rows), **DQ-01** quarantined 3 label-conflicting rows, **DQ-02** checked short bodies (<10 chars: 0 rows), **DQ-03** removed 55 exact/whitespace-normalized SHA-256 duplicates across and within splits (`test > val > train` priority), **DQ-04** enforced zero cross-split `commit_id` overlap, **DQ-05** canonicalized 5,131 split/language tags (`valid -> val`, `Java`), and **DQ-06** normalized 3,201 missing/other CWEs to `CWE-UNMAPPED`. Balanced regime `X1_without_P3` (1,334 raw $\rightarrow$ 1,333 clean, 49.81% pos) is tracked in `dataset_variants`.
- **Clean Governed Splits (`X1_with_P3`, 22,896 clean rows, 644 positives = 2.8127%):**
  - `train`: `n = 13,199` (`396` pos, `3.0002%`, `510` commits)
  - `val`: `n = 5,125` (`129` pos, `2.5171%`, `171` commits)
  - `test`: `n = 4,572` (`119` pos, `2.6028%`, `157` commits)
- **Zero-Leakage & Feature Pipeline:** Pairwise `sample_id`, `norm_body_hash`, and `commit_id` overlaps across all three split pairs equal `0`, persisted in `outputs/endterm_group9_warehouse.db` (`PRAGMA integrity_check = ok`, 0 FK issues). Feature extraction fits strictly on `train` (`fit_feature_pipeline` rejects non-`train` rows): 5,000 word (1–2 gram) + 2,500 char_wb (3–5 gram) TF-IDF $\rightarrow$ 256-D `TruncatedSVD` + 8 structural/sink Java features + `StandardScaler` (`264-D` total; `seed=42`).

---

## 3. Cost-Sensitive Model & MAPE-K Self-Adaptation Architecture

**Pre-Test Cost Formulation:** Before viewing `test` labels, organizational DevSecOps risk is calibrated at **$C_{FN} = 10.0$** and **$C_{FP} = 1.0$** (10:1 asymmetry: a missed production vulnerability risks remote exploitation and emergency breach remediation, whereas a false alarm costs ~10–15 minutes of developer security triage):

$$J(t) = C_{FN} \cdot \mathrm{FN}_{\text{val}}(t) + C_{FP} \cdot \mathrm{FP}_{\text{val}}(t), \qquad t^*_b = \arg\min_{t \in [0.05, 0.90]} \mathbb{E}_{\text{val}, b}\!\left[\frac{J(t)}{n}\right]$$

**New Untested Method:** A 2-hidden-layer PyTorch `WeightedVulnerabilityMLP` (`264 -> 192 -> 64 -> 1`, BatchNorm1d, GELU, Dropout 0.35/0.25) trained with `BCEWithLogitsLoss(pos_weight=6.0)` and AdamW (`lr=8e-4`, `weight_decay=2e-3`, 30 epochs, best checkpoint selected on `val` PR-AUC = `0.1519` at epoch 2 in `9.745s` CPU).

**Validation-Only Lookup Table (`outputs/endterm_validation_lookup.json`, `n_val=5,125`):** Using `val` alone (full `val` for Low; 80 stratified `val` resamples of size 500 for Medium/High), optimal thresholds are:

| Prevalence Band | $\hat{\pi}$ Range | Val Ref Prev | Optimal $t^*$ | Val Cost/Sample ($t^*$) | Val Cost/Sample ($t=0.50$) | Val Minority Recall ($t^*$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Low** | $\hat{\pi} \le 0.10$ | `2.52%` | **`0.52`** | `0.2016` | `0.2045` | `0.5271` |
| **Medium** | $0.10 < \hat{\pi} \le 0.30$ | `15.00%` | **`0.21`** | `0.5122` | `0.7369` | `0.9243` |
| **High** | $\hat{\pi} > 0.30$ | `46.00%` | **`0.12`** | `0.5017` | `2.0551` | `0.9837` |

**MAPE-K Causal Loop (`AdaptiveCostController`):** During inference on batch $k$, `predict_batch` never receives labels and applies the active threshold from batch $k-1$. Afterward, **Monitor** computes delayed verified prevalence $\hat{\pi}_{k-1} = \frac{1}{n_{k-1}}\sum y_{k-1}$; **Analyze** checks whether $\hat{\pi}_{k-1}$ crossed a band boundary; **Plan** queries the validation lookup table; **Execute** updates $t$ for batch $k$; **Knowledge** logs `dataset_version`, `manifest_sha256`, cost configuration, and structured adaptation events in `endterm_adaptation_log.json` and SQLite `endterm_adaptation_events`.

---

## 4. Experimental Results & Adaptation Comparison

### 4.1 Full Held-Out Test Evaluation (`n = 4,572`, `119` positives = `2.6028%`)

| Policy | Threshold | Acc | Prec | MinRec | Macro F1 | PR-AUC | ROC-AUC | FN / FP | Cost $J$ | Lat (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Corrected Baseline (Weighted LogReg) | `0.50` | `0.9409` | `0.1968` | `0.4118` | `0.6178` | `0.1747` | `0.8527` | `70 / 200` | `900.0` | `1.111` |
| New Method Alone (Weighted MLP) | `0.50` | `0.8679` | `0.1240` | **`0.6723`** | `0.5687` | **`0.1766`** | **`0.8552`** | **`39 / 565`** | `955.0` | `3.622` |
| Cost-Sensitive Static (Weighted MLP) | `0.52` | `0.8828` | `0.1257` | `0.5882` | `0.5719` | **`0.1766`** | **`0.8552`** | `49 / 487` | `977.0` | `3.622` |

At static low prevalence (`2.60%`), Weighted MLP cuts missed defects by **44.29%** (`70 -> 39` at `t=0.50`) and **30.00%** (`70 -> 49` at `t*=0.52`) vs LogReg, though higher false alarms (`565` and `487` vs `200`) keep static test cost slightly above LogReg (`955.0`/`977.0` vs `900.0`).

### 4.2 Disjoint 5-Batch Prevalence-Shift Replay (`n = 1,335`, `119` positives = `8.9139%`)

Five strictly disjoint held-out `test` batches simulate realistic regime shifts: **B1** (`low`, `n=925`, `2.70%`), **B2** (`high`, `n=52`, `46.15%`), **B3** (`high`, `n=52`, `46.15%`), **B4** (`medium`, `n=153`, `15.03%`), and **B5** (`medium`, `n=153`, `15.03%`).

| Policy (Aggregate 5 Batches, `n=1,335`) | Threshold | Acc | Prec | MinRec | Macro F1 | PR-AUC | ROC-AUC | FN / FP | Cost $J$ | Lat (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Corrected Baseline (Weighted LogReg) | `0.50` | `0.9034` | `0.4537` | `0.4118` | `0.6895` | `0.3951` | `0.8533` | `70 / 59` | `759.0` | `1.625` |
| New Method Alone (Weighted MLP) | `0.50` | `0.8614` | `0.3540` | `0.6723` | `0.6921` | `0.3935` | `0.8554` | `39 / 146` | `536.0` | `5.531` |
| Static Cost-Sensitive (Weighted MLP) | `0.52` | `0.8667` | `0.3518` | `0.5882` | `0.6823` | `0.3935` | `0.8554` | `49 / 129` | `619.0` | `5.531` |
| **Adaptive Cost-Sensitive (MLP + MAPE-K)** | **adaptive** | `0.7730` | `0.2629` | **`0.8571`** | `0.6311` | `0.3935` | `0.8554` | **`17 / 286`** | **`456.0`** | `5.557` |

**Endterm II Quantitative Deltas (Adaptive MAPE-K vs Non-Adaptive):**
- **vs Corrected Baseline (LogReg `t=0.50`):** **+75.71%** missed-defect reduction (`70 -> 17`), **+39.92%** decision-cost reduction (`759.0 -> 456.0`), Abs Macro F1 `-5.84 pp` (Rel `-8.47%`), Latency `-241.97%` (`1.625 -> 5.557 ms`, well within `<50 ms` budget).
- **vs Static Cost-Sensitive MLP (`t*=0.52`):** **+65.31%** missed-defect reduction (`49 -> 17`), **+26.33%** decision-cost reduction (`619.0 -> 456.0`), Abs Macro F1 `-5.12 pp` (Rel `-7.50%`), Latency `-0.47%`.
- **vs New Method Alone (Weighted MLP `t=0.50`):** **+56.41%** missed-defect reduction (`39 -> 17`), **+14.93%** decision-cost reduction (`536.0 -> 456.0`), Abs Macro F1 `-6.10 pp` (Rel `-8.81%`).

**Logged Adaptation Events (`2` events in `endterm_adaptation_log.json` & SQLite):**
1. **Event #1 (`B2 -> B3`):** After `B2_high_surge_onset` (`J=94.0` at stale `t=0.52`), delayed $\hat{\pi}_2 = 0.4615$ crossed `low -> high`, triggering `lookup_and_switch_threshold(band='high', t=0.12)`. On B3, Adaptive achieved `MinRec=1.0000` (`FN=0`) and `J=21.0` vs `101.0` (static `t*=0.52`) and `132.0` (LogReg).
2. **Event #2 (`B4 -> B5`):** After `B4_medium_shift_onset` (`J=102.0`, `FP=102` at `t=0.12`), delayed $\hat{\pi}_4 = 0.1503$ crossed `high -> medium`, switching `0.12 -> 0.21`. On B5, Adaptive kept `MinRec=1.0000` (`FN=0`) while cutting false alarms from `102 -> 61` (`J=61.0` vs `91.0` static / `117.0` LogReg).

![Validation Cost Curves](figures/fig_endterm1_cost_thresholds.png)

![Sequential Batch Replay](figures/fig_endterm3_adaptive_batch_replay.png)

---

## 5. Mandatory Testing (`8/8` Passing) and Limitations

Running `python -m unittest tests_endterm_group9.py -v` passes **8/8 tests** across three required verification pillars:
1. **Data Quality & Zero-Leakage (`3/3`):** Zero pairwise `sample_id`, `norm_body_hash`, and `commit_id` overlap across `train`/`val`/`test`; `fit_feature_pipeline` rejects non-`train` splits and is invariant (`atol=1e-7`) to mutating `label`, `status`, `partition_code`, and `cwe_id`; `endterm_validation_lookup.json` uses `val_only` and replay batches are strictly disjoint `test` subsets.
2. **Functional Validity, Reproducibility & MAPE-K Adaptation (`3/3`):** Deterministic reproduction of LogReg (`atol=1e-7`) and PyTorch MLP (`atol=1e-6`); `predict_batch` is label-free while `observe_delayed_feedback` logs complete `trigger/previous_state/action/new_state/outcome` tuples; all JSON, CSV, 4 figures, and SQLite warehouse tables (`PRAGMA integrity_check = ok`, `7` experiment rows, `2` events) verified.
3. **Inference Performance & Cost Reduction (`2/2`):** Adaptive policy beats all non-adaptive baselines on both `decision_cost` and `fn`, with every per-batch latency `< 1.4 ms` (well below the `50 ms` operational limit).

**Limitations & Trade-Offs:**
- **False-Alarm & Macro F1 Trade-Off:** Minimizing $10:1$ asymmetric risk raises aggregate `FP` from `59` (LogReg) / `129` (static MLP) to `286`, reducing Macro F1 by `-5.84 pp` (`0.6311` vs `0.6895`) and requiring higher developer triage capacity during vulnerability surges.
- **1-Batch Delayed-Feedback Lag:** Because current-batch labels are withheld, abrupt shifts (`B1 -> B2` low-to-high, `B3 -> B4` high-to-medium) incur one transition batch at the previous threshold before adapting (`B2 -> B3`, `B4 -> B5`).
- **Lexical/SVD Representation Ceiling:** CPU-friendly 256-D SVD + 8 structural features train in `9.75s` and infer in `<1.5 ms/batch`, but limit low-prevalence ranking (`PR-AUC = 0.1766`) relative to fine-tuned code Transformers (e.g., PLBART/GraphCodeBERT).
