# Zepto Analytics Pipeline

This folder implements Module 2 from the supplied assignment. The Titanic data is loaded once in the pipeline, the raw `titanic.csv` is kept as the offline fallback, and the cleaned data is reused for EDA and modeling. The assignment requires the raw load to use `sns.load_dataset('titanic')`; the current execution environment could not reach Seaborn's online repository, so this execution used the committed fallback to complete and verify the artifacts.

## 1. Profiling and cleaning

Raw shape: **(891, 15)**.

Missing values before cleaning:
- `age`: **19.8653%** → median imputation because it is between 5% and 30%.
- `embarked`: **0.2245%** → affected rows dropped because it is below 5%.
- `deck`: **77.2166%** → `"Missing"` category because missingness is above 30% and dropping the column would discard a potentially useful cabin-location signal.

The raw offline fallback is `titanic.csv`; the cleaned continuation is `outputs/titanic_cleaned.csv`.

## 2. Univariate results

IQR outliers:
- `age`: **65** observations.
- `fare`: **114** observations.

Fare statistics:
- mean = **32.0967**
- median = **14.4542**
- mode = **8.0500**
- conclusion: **right-skewed**. The mean is above the median and the mode, which is consistent with a long right tail.

## 3. Bivariate results

### Survival by sex
   sex  survival_rate
female       0.740385
  male       0.188908

### Survival by class
 pclass  survival_rate
      1       0.626168
      2       0.472826
      3       0.242363

### Survival by sex and class
   sex  pclass  survival_rate
female       1       0.967391
female       2       0.921053
female       3       0.500000
  male       1       0.368852
  male       2       0.157407
  male       3       0.135447

The correlation matrix uses exactly the required six columns: `survived`, `pclass`, `age`, `sibsp`, `parch`, `fare`. The boolean flags `adult_male` and `alone` are deliberately excluded because they are derived/redundant.

Two strongest absolute off-diagonal correlations:
1. **pclass vs fare: -0.5482**. This is the strongest numeric relationship in the required matrix.
2. **sibsp vs parch: 0.4145**. This is the second strongest relationship.

## 4. Multivariate data story

1. **Survival by sex and class:** the chart shows that sex and passenger class work together: female passengers generally have much higher survival rates, while third class is consistently disadvantaged. This supports the idea that both social position and sex were important survival factors.
2. **Fare by survival and sex:** survivors tend to have a different fare distribution, especially among women. Higher fares are partly a proxy for passenger class, so fare provides additional evidence for the class-related survival pattern.
3. **Age by class and survival:** age distributions differ by class and survival outcome. Children and younger passengers show different survival behavior from older passengers, so age adds information beyond sex and class.
4. **Age versus fare:** the scatter shows how fare and age interact with survival and sex. The plot also makes clear that fare is strongly concentrated by class, while survival remains separated by sex.

## 5. Standardization sanity check

Before standardization:
           mean        std
age   29.315152  12.984932
fare  32.096681  49.697504

After z-score standardization:
              mean  std
age   2.797412e-16  1.0
fare  1.358743e-16  1.0

Both transformed columns have means approximately 0 and standard deviations approximately 1. This is only an EDA check; the modeling pipeline performs its own train-only scaling.

## 6. Classification

The split was stratified with `random_state=42`, so the train and test sets retain approximately the same survived/not-survived proportions. This is important because the target is imbalanced.

Class balance in the cleaned data:
- not survived (0): **61.75%**
- survived (1): **38.25%**

All three models use the identical split and a `ColumnTransformer` pipeline. Imputation, one-hot encoding, and `StandardScaler` are fitted only on the training data and then applied to the test data.

### Classification comparison

                     accuracy  precision  recall     f1    auc
model                                                         
Logistic Regression    0.8090     0.7833  0.6912 0.7344 0.8610
Decision Tree          0.7640     0.7600  0.5588 0.6441 0.8374
Random Forest          0.8034     0.7619  0.7059 0.7328 0.8237

The confusion matrices and ROC curves are in `outputs/figures/10_model_evaluation.png`. The Decision Tree is rendered with feature and class labels in `outputs/figures/11_decision_tree.png`.

## 7. Imbalance comparison

              variant  precision  recall     f1
             Baseline     0.7833  0.6912 0.7344
class_weight=balanced     0.7183  0.7500 0.7338
     SMOTE train-only     0.7353  0.7353 0.7353

**Conclusion:** `SMOTE train-only` gives the best F1 score in this test. The comparison shows the precision/recall trade-off clearly; balancing methods can improve recall but may reduce precision, so F1 is used as the compact selection measure.

## 8. Random Forest tuning

Best GridSearchCV parameters:
`{'max_depth': None, 'max_features': 'sqrt', 'n_estimators': 200}`

Best cross-validation F1: **0.7396**

Out-of-bag score from `RandomForestClassifier(oob_score=True, ...)`: **0.8073**

## 9. Regression side-task

The linear regression predicts `fare` from `survived`, `pclass`, `age`, `sibsp`, `parch`, `sex`, and `embarked`.

- MAE: **21.0986**
- RMSE: **41.7021**
- R²: **0.3482**
- Adjusted R²: **0.3091**

The residual plot is in `outputs/figures/12_regression_residuals.png`. **Heteroscedasticity conclusion:** the residual spread is not perfectly constant, with larger absolute residuals appearing at higher predicted fares, so there is evidence of some heteroscedasticity.

## 10. Final recommendation

The best classifier by F1 in this executed run is **Logistic Regression**, with accuracy **0.8090**, precision **0.7833**, recall **0.6912**, F1 **0.7344**, and AUC **0.8610**. I would deploy this model because it gives the strongest overall balance of precision and recall on the held-out test set while maintaining useful ranking performance through its AUC. The other two models remain valuable baselines and are included in the comparison rather than being hidden. The saved artifact is the **complete fitted preprocessing + estimator pipeline**, not a bare model.

## 11. Saved artifact verification

`outputs/best_pipeline.joblib` was saved and reloaded with `joblib.load`. The reload test passed on raw, unpreprocessed test rows; see `outputs/reload_check.txt`.

## Files

- `01_eda.py` — ordered EDA script.
- `02_modeling.py` — ordered modeling script.
- `run_all.py` — runs the complete pipeline.
- `01_eda.ipynb` and `02_modeling.ipynb` — student-friendly notebook versions generated from the scripts.
- `titanic.csv` — required committed raw offline fallback.
- `requirements.txt` — dependencies.
- `outputs/` — metrics, tables, logs, saved pipeline, and chart images.

## Run

```bash
pip install -r requirements.txt
python run_all.py
```

The project was executed before delivery and the generated outputs are included.
