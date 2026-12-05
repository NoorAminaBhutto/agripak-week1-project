# Week 2 Results — Model Comparison

## Method
- Used the **same Week 1 stratified 80/20 split** (`random_state=42`): 40,000 training rows and 10,000 held-out test rows.
- Performed **Stratified 5-Fold Cross-Validation** on the training set only (`shuffle=True`, `random_state=42`).
- Preprocessing (median imputation + scaling for numeric features; most-frequent imputation + one-hot encoding for categorical features) is inside each scikit-learn Pipeline. Therefore it is fitted separately within each CV training fold and does not leak validation-fold information.
- Positive class is `1` (`low_yield_risk`), so precision, recall and F1 measure detection of fields at low-yield risk.
- CV standard deviation is the sample standard deviation across the five fold scores (`ddof=1`).

## Model comparison
All values are shown as mean ± standard deviation for CV; test values are scores on the untouched Week 1 test set.

| Model | CV Accuracy | Test Accuracy | CV Precision | Test Precision | CV Recall | Test Recall | CV F1 | Test F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9208 ± 0.0028 | 0.9187 | 0.8935 ± 0.0037 | 0.8884 | 0.8785 ± 0.0082 | 0.8780 | 0.8859 ± 0.0044 | 0.8832 |
| Decision Tree | 0.8859 ± 0.0029 | 0.8852 | 0.8490 ± 0.0043 | 0.8451 | 0.8199 ± 0.0123 | 0.8229 | 0.8341 ± 0.0054 | 0.8338 |
| Random Forest | 0.9147 ± 0.0032 | 0.9155 | 0.8902 ± 0.0038 | 0.8908 | 0.8629 ± 0.0106 | 0.8646 | 0.8763 ± 0.0053 | 0.8775 |
| Gradient Boosting | 0.9193 ± 0.0027 | 0.9183 | 0.8886 ± 0.0070 | 0.8872 | 0.8799 ± 0.0078 | 0.8783 | 0.8842 ± 0.0038 | 0.8827 |
| Support Vector Machine (LinearSVC) | 0.9210 ± 0.0030 | 0.9194 | 0.8948 ± 0.0039 | 0.8909 | 0.8774 ± 0.0084 | 0.8771 | 0.8860 ± 0.0046 | 0.8840 |

## Selected project model: Gradient Boosting
**Selection rule:** prioritize mean CV recall for class 1, then use mean CV F1 and accuracy as tie-breakers.

Gradient Boosting was selected because it achieved the highest mean cross-validation recall (**0.8799**) and the highest test recall (**0.8783**) among the five candidates. Recall is the primary metric because a false negative means a genuinely at-risk field is not flagged, potentially preventing the farm from investigating or taking action. Precision and F1 are also considered so that the model is not judged by recall alone.

## CV vs test comparison
CV and test results are close for all five models; there is no large disagreement suggesting a major train/test performance mismatch in this comparison. For example, Gradient Boosting CV F1 is 0.8842 and test F1 is 0.8827. Logistic Regression CV F1 is 0.8859 and test F1 is 0.8832. The small differences are expected because cross-validation averages five training/validation folds, while the test score comes from one fixed held-out sample.

## Reproducibility
Run from the repository root:
```bash
pip install -r requirements.txt
python src/run_week2_comparison.py
```

Outputs:
- `results/model_comparison.csv` — CV means, CV standard deviations, and test scores for every model.
- `results/selection_summary.json` — selected model and selection rationale.
- `models/selected_model.pkl` — fitted selected model pipeline.

## Interpretation note
This comparison validates models on the supplied dataset and its fixed split. It does not prove performance on new farms, regions, or future growing seasons. The selected model and metric priority should be reviewed with AgriPak's domain lead, especially the real operational costs of missed low-yield fields versus false alarms.
