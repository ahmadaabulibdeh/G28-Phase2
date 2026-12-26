### 1. Ahmad — Preprocessing & Classification Track

- **Req 1 (Phase 1 Audit):** Write a Change Log documenting at least 6 decisions (with 4 empirically tested), and audit features for data leakage and booking-time availability.
- **Reqs 2 & 15 (`preprocessing.py`):** Build a scikit-learn `Pipeline` and `ColumnTransformer` (fitted strictly inside training folds to prevent leakage), compare scaling options, and keep the Phase 3 feature representation separate and unmodified.
- **Req 3 (Baselines):** Build `DummyClassifier` and `DummyRegressor` baselines, quantify class imbalance, and define a standardized subsample (≤ 10,000 rows) for computationally expensive models.
- **Reqs 5 & 9 (Classification Models):** Train and tune (using `GridSearchCV` with `return_train_score=True`) all 7 model families: KNN, Logistic Regression, `LinearSVC`, Kernel SVC (RBF + a second kernel), Decision Tree, Random Forest, and Ensembles (Bagging + AdaBoost/Gradient Boosting).
- **Req 6 (Classification Evidence):** Manually trace 3 real bookings (including a misclassified case: KNN voting, Logistic Regression logit/sigmoid calculation, and Decision Tree decision path), and generate and interpret figures `F01`–`F12` (including confusion matrices and ROC/PR curves).

### 2. Aseel — Regression Track, Error Analysis & Comparisons

- **Reqs 7 & 9 (Regression Models):** Train and tune (using `GridSearchCV` with `scoring="neg_mean_absolute_error"` and `return_train_score=True`) all 10 model families: KNN, OLS, Ridge, Lasso, ElasticNet, `LinearSVR`, Kernel SVR (RBF + a second kernel), Decision Tree, Random Forest, and Ensembles (Bagging + AdaBoost/Gradient Boosting).
- **Req 8 (Regression Evidence):** Manually trace 3 real bookings (including a high-error case), mathematically verify the KNN and Linear Regression predictions, transparently interpret any negative ADR values without hiding or clipping them, and generate figures `F13`–`F20`.
- **Req 11 (Model Comparison & Ablation):** Build full leaderboards for both classification and regression, run feature/preprocessing ablation experiments across 3 model families per track, and perform random-seed sensitivity analysis (3 seeds for the top 2 models per track).
- **Req 12 (Error Diagnostics & Robustness):** Analyze errors by ADR tier, select the optimal classification threshold, compare performance on hotel `H1` vs. `H2`, build an isolated data-leakage counterexample on development data only, analyze feature importance (permutation importance and decision-tree rules), and generate figures `F27`–`F31`.

### 3. Ibrahim (Nothing)
