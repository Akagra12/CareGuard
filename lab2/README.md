# CSET343 – AI in Healthcare
## Lab Experiment 2: Data Cleaning and Enrichment

- **Course:** B.Tech (CSE) – Semester VII (Specialization Elective)
- **Dataset:** Heart Failure Clinical Records (299 patient records, 13 attributes)
- **Source:** Kaggle / UCI Machine Learning Repository

---

### 1. What We Did (Objective)
We performed clinical data auditing, statistical cleaning, domain integrity verification, feature engineering, categorical encoding, and feature scaling on cardiac patient records to prepare them for machine learning modeling.

---

### 2. How We Processed It (Step-by-Step)
1. **Data Ingestion & Audit:** Loaded the dataset using pandas, inspected data types, and verified that the Kaggle benchmark contains 0 missing values via a Seaborn heatmap.
2. **Imputation Demonstration:** Demonstrated median/mode imputation on an isolated synthetic test copy (`df_demo`) without modifying authentic patient data.
3. **Outlier Treatment:** Applied the statistical Interquartile Range (IQR) method ($Q_1 - 1.5 \times \text{IQR}$ to $Q_3 + 1.5 \times \text{IQR}$) to filter extreme biomarker distortions.
4. **Consistency Checks:** Audited clinical validity (checked age, ejection fraction, creatinine, sodium $> 0$) and confirmed binary variables $\in \{0, 1\}$ (0 invalid values found).
5. **Feature Engineering:**
   - Stratified age into `age_group` categories (`<40`, `40-60`, `>60`).
   - Created an assignment-defined normalized `risk_score` from $\text{ejection\_fraction} \times \text{serum\_creatinine}$.
6. **Encoding & Normalization:** One-hot encoded `age_group` and normalized continuous features to the $[0, 1]$ range using `MinMaxScaler` (preserving target `DEATH_EVENT`).
7. **Validation:** Compared Before vs After summary statistics (Mean, Median, Std Dev) and visualized stabilized post-cleaning distributions via KDE histograms and boxplots.

---

### 3. What We Achieved (Final Results)
- **Data Integrity:** 100% verified dataset with zero missing values and zero physical anomalies.
- **Variance Stabilization:** Successfully filtered multivariate outlier distortions in skewed enzyme markers (`creatinine_phosphokinase` and `serum_creatinine`).
- **Standardized Deliverables:**
  - `lab2.ipynb`: Fully executed Jupyter notebook with all 14 tasks, plots, and interpretations.
  - `lab2.pdf`: University laboratory record report.
  - `datasets/heart_failure_cleaned.csv`: Cleaned clinical dataset.
  - `datasets/heart_failure_cleaned_encoded.csv`: Normalized and one-hot encoded dataset ready for ML algorithms.

