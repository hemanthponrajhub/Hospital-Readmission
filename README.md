# Predicting 30-Day Hospital Readmission in Diabetes Patients

## Problem statement

Which diabetes patients return to the hospital within 30 days, and are the reasons the same for every group of patients?

## Data

[Diabetes 130-US Hospitals for Years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), UCI Machine Learning Repository. 101,766 hospital visits, 50 columns.

The data is not stored in this repository. Download it here: https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

Unzip it and you will get `diabetic_data.csv` and `IDS_mapping.csv`.

## Method

1. **Cleaning:** kept each patient's first visit, and removed patients who died or went to hospice (69,970 patients, 8.97% returned within 30 days).
2. **Preprocessing:** grouped ICD-9 diagnosis codes into 10 disease groups, and discharge types into 6 groups.
3. **EDA:** return rates by past hospital stays and discharge type, and a heatmap by diagnosis.
4. **Feature engineering and selection:** 2 new features (`total_prior_visits`, `a1c_tested`), an 80/20 stratified split, then Mann-Whitney U and chi-square tests on the training data (p < 0.05), giving 37 features.
5. **Clustering:** standard scaling, PCA (37 to 23 components, 80% of the variance), and K-Means with 3 clusters on the 23 components.
6. **Outliers and patterns:** Isolation Forest outlier flags, and Apriori association rules.
7. **Models:** logistic regression (baseline) and gradient boosting (`HistGradientBoostingClassifier`), tuned with 3-fold cross-validation, using class weighting for the uneven classes.
8. **Evaluation:** 5 setups (one model, + cluster label, + outlier flag, + both, one model per cluster) scored on the same test patients, with a bootstrap check and permutation importance for each cluster.

Every step that learns from the data is fit on the training data only.

## Results

**Validation (3-fold cross-validation, training data):**

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.534 | 0.137 | 0.218 | 0.640 | 0.157 |
| Gradient boosting (tuned) | 0.518 | 0.138 | 0.218 | 0.644 | 0.163 |

**Test (13,994 held-out patients):**

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.532 | 0.137 | 0.218 | 0.641 | 0.165 |
| Gradient boosting, one model | 0.535 | 0.142 | 0.224 | 0.647 | 0.176 |
| + cluster label | 0.525 | 0.139 | 0.220 | 0.644 | 0.175 |
| + outlier flag | 0.541 | 0.142 | 0.225 | 0.646 | 0.177 |
| + both | 0.532 | 0.140 | 0.222 | 0.645 | 0.178 |
| One model per cluster | 0.493 | 0.133 | 0.209 | 0.622 | 0.159 |

**Main findings:**

- Cluster labels and outlier flags did not improve prediction, so one model is enough.
- The top risk factors differ by cluster: past hospital stays matter most for frequent visitors, and discharge place (rehab, skilled nursing) for the other groups.

## How to run

1. Download the data from the link above.
2. Next to the notebook, make a folder called `data`, and inside it a folder called `raw`.
3. Put `diabetic_data.csv` and `IDS_mapping.csv` inside `data/raw/`.
4. Install the packages and open the notebook:

```bash
pip install -r requirements.txt
jupyter notebook hospital_readmission.ipynb
```

5. Run all cells from top to bottom. The full run takes about 1 to 2 minutes.

## Files

- `hospital_readmission.ipynb`: the full project, with outputs
- `requirements.txt`: Python packages

## Reference

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670.

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999-2008 [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
