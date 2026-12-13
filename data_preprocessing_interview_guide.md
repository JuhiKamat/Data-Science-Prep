# Data Science Interview Study Guide: Data Preprocessing & Prep

---

## 1. Missing Values

**First question interviewers want you to ask: WHY is it missing?**
- **MCAR (Missing Completely At Random):** missingness unrelated to any data, observed or not (e.g., a sensor randomly drops readings)
- **MAR (Missing At Random):** missingness related to *other observed* variables (e.g., older survey respondents skip income questions more often)
- **MNAR (Missing Not At Random):** missingness related to the *missing value itself* (e.g., people with very high incomes refuse to report income)

This distinction matters because MNAR is dangerous — imputing it naively can introduce bias, since the fact that it's missing is itself informative.

**Common handling strategies:**
| Method | When to use |
|---|---|
| Drop rows | Missingness is small (<5%) and MCAR |
| Drop column | Feature has very high missingness (e.g., >50%) and low importance |
| Mean/median imputation | Simple, fast; median preferred if skewed/outlier-prone |
| Mode imputation | Categorical features |
| Forward/backward fill | Time series data |
| Model-based imputation (KNN, regression, MICE) | When missingness pattern matters and you want to preserve relationships between features |
| Add a "missing" indicator flag | When missingness itself might be predictive (common in MNAR cases) |

**Interview point:** always mention that imputing with mean/median **shrinks variance** and can distort relationships between features — it's a reasonable default, not a perfect solution. A common follow-up is "how do you know if your imputation strategy worked?" → compare distributions before/after, check model performance with/without the imputed feature, or hold out validation.

---

## 2. Outliers

**Detection methods:**
- **Z-score:** flag |z| > 3 (assumes roughly normal data)
- **IQR method:** flag values outside [Q1 − 1.5×IQR, Q3 + 1.5×IQR] — more robust, doesn't assume normality
- **Visual:** boxplots, scatterplots
- **Model-based:** isolation forest, DBSCAN, local outlier factor (for multivariate outliers that univariate methods miss)

**The interview-critical point: don't default to "just remove them."**
Ask first: is this outlier a **data error** (sensor glitch, typo, impossible value) or a **legitimate extreme value** (a real $10M transaction in fraud data)? Removing legitimate extreme values can throw away exactly the signal you care about — this comes up a lot in fraud/anomaly detection contexts, where outliers *are* the target.

**Handling options once confirmed as noise:**
- Remove
- Cap/winsorize (clip to a percentile boundary, e.g., 1st/99th percentile)
- Transform (log transform compresses the effect of large values)
- Use robust models/metrics less sensitive to outliers (median, tree-based models, robust regression)

---

## 3. Encoding (Categorical Variables)

| Method | Description | When to use / caution |
|---|---|---|
| **One-hot encoding** | Binary column per category | Nominal (no order) categories with low-medium cardinality; watch out for the "dummy variable trap" (multicollinearity) — drop one column |
| **Label/ordinal encoding** | Integer per category | Only for **ordinal** data with real order (e.g., low/medium/high) — using it on nominal data implies false ordering, which can mislead linear models |
| **Target encoding (mean encoding)** | Replace category with mean of target for that category | Powerful for high-cardinality features, but **leaks target info** — must be done carefully with cross-validation/out-of-fold to avoid leakage |
| **Frequency/count encoding** | Replace category with its frequency in the data | Good for high-cardinality features when frequency itself is informative |
| **Hashing** | Hash categories into fixed number of buckets | Very high cardinality (e.g., millions of IDs), memory-constrained settings |

**Interview point:** be ready to say *why* one-hot encoding causes problems with high-cardinality features (curse of dimensionality, sparse matrices, tree models handling it inefficiently) and pivot to target/frequency encoding as the fix — and immediately flag the leakage risk with target encoding, since that's the "gotcha" interviewers are listening for.

---

## 4. Scaling / Normalization / Standardization

These three terms get used loosely — interviewers often want to see if you know the precise distinction.

**Standardization (Z-score scaling):**

x' = (x − μ) / σ

- Centers data to mean 0, std 1
- Doesn't bound values to a fixed range
- Preferred when data is roughly normal, or for algorithms assuming normally distributed features (linear regression, logistic regression, LDA)

**Normalization (Min-Max scaling):**

x' = (x − min) / (max − min)

- Rescales to a fixed range, usually [0, 1]
- Sensitive to outliers (a single extreme value compresses everything else)
- Common in neural networks and image data (pixel values), or algorithms needing bounded inputs

**Why scaling matters — the core interview answer:**
Distance-based and gradient-based algorithms are affected by feature scale:
- **Needs scaling:** KNN, K-means, SVM, PCA, gradient descent–based models (linear/logistic regression, neural nets) — unscaled features with larger ranges dominate distance calculations or gradient updates
- **Doesn't need scaling:** tree-based models (decision trees, random forest, gradient boosted trees) — splits are based on ordering within a feature, not magnitude across features

**Critical leakage point:** always **fit the scaler on the training set only**, then apply (transform) that same fit to the test set. Fitting on the full dataset before splitting leaks information about the test set's distribution into training — a very common and specific data leakage example interviewers ask about directly.

---

## 5. Train/Test Split

**Basics:**
- Standard: 70/30, 80/20 splits are typical, but depends on dataset size
- Always split **before** any preprocessing that learns from data (scaling, imputation, encoding, feature selection) to avoid leakage
- Use a validation set (or cross-validation) separate from the final test set if you're tuning hyperparameters — the test set should be touched only once, at the very end

**Cross-validation:**
- **K-fold CV:** split data into k folds, train on k−1, validate on the remaining fold, rotate — gives a more robust performance estimate than a single split, especially on smaller datasets
- **Stratified K-fold:** preserves class proportions in each fold — important for imbalanced classification problems
- **Time series split:** never shuffle time series data — must respect chronological order (train on past, validate on future) or you leak future information into training

**Interview point:** be ready to explain why you can't randomly shuffle time series data for CV — this is a very common "gotcha" follow-up question.

---

## 6. Data Leakage

**Definition:** when information from outside the training dataset (often from the target, or from the future) inadvertently makes its way into the model's features, causing performance to look great in testing but fail in production.

**The two main flavors:**
1. **Train/test contamination:** preprocessing (scaling, imputation, encoding, feature selection) fit on the full dataset before splitting, so test set statistics leak into training
2. **Target leakage:** a feature that wouldn't be available at prediction time, or that's directly derived from the target, sneaks into training (classic example: predicting "will a customer churn" using a feature like "number of support tickets about cancellation" — this is essentially a proxy for the outcome itself)

**Interview-ready example to have on hand:** predicting hospital readmission and accidentally including "discharge date" or a feature computed *after* the event you're trying to predict — the model looks amazing in testing because it's essentially cheating, then falls apart in production because that data doesn't exist yet at prediction time.

**How to catch it:**
- Suspiciously high accuracy/AUC (near-perfect performance is a huge red flag, not a win)
- Check feature importance — if one feature dominates unrealistically, investigate it
- Ask: "would this feature actually be available at the moment I need to make this prediction in production?"
- Always split data first, then fit any preprocessing exclusively on the training fold

---

## 7. Class Imbalance

**The core problem:** a model can achieve high accuracy by just predicting the majority class every time (e.g., 99% accuracy on 1% fraud data by never predicting fraud) — accuracy becomes a meaningless metric here.

**Better metrics for imbalanced problems:**
- Precision, Recall, F1-score
- ROC-AUC (though can be optimistic on very imbalanced data)
- **Precision-Recall AUC** — often more informative than ROC-AUC when the positive class is rare
- Confusion matrix — always look at it directly, not just a single summary metric

**Handling strategies:**
| Approach | Notes |
|---|---|
| **Resampling — oversampling** | Duplicate/synthesize minority class examples (e.g., SMOTE generates synthetic samples rather than exact duplicates) |
| **Resampling — undersampling** | Remove majority class examples; risk of losing useful information if dataset is small |
| **Class weights** | Penalize misclassifying the minority class more heavily in the loss function — often preferred since it doesn't distort the dataset itself |
| **Threshold tuning** | Adjust the classification decision threshold (default 0.5) based on the precision/recall tradeoff that matters for the business problem |
| **Anomaly detection framing** | For extreme imbalance (e.g., <0.1% positive), sometimes better to treat as an anomaly detection problem rather than standard classification |

**Critical leakage tie-in:** if you're going to oversample/SMOTE, do it **after** the train/test split, and only on the training data — oversampling before splitting leaks duplicated/synthetic minority samples into both sets, inflating test performance artificially. This is a favorite "connect the dots" interview question tying class imbalance back to data leakage.

---

## How This Cluster Connects

This whole set is really about one theme: **build your pipeline so that nothing your model "shouldn't know yet" sneaks in.** Missing value handling, encoding, and scaling all need to be fit only on training data. Class imbalance fixes need to happen after the split. Leakage is the unifying failure mode behind almost every mistake in this list — interviewers often frame preprocessing questions specifically to see if you spontaneously mention leakage risk without being prompted.

---

## Quick-Fire Prep Checklist

- [ ] Can you name the three types of missingness (MCAR/MAR/MNAR) and why the distinction matters?
- [ ] Can you explain when to use one-hot vs. target encoding, and the leakage risk with target encoding?
- [ ] Can you precisely distinguish standardization from normalization (formulas, not just "they're similar")?
- [ ] Can you name which model types need scaling and which don't, and explain why?
- [ ] Can you give a concrete example of data leakage beyond "fit scaler on full dataset"?
- [ ] Can you explain why accuracy is a bad metric for imbalanced classification, and what to use instead?
- [ ] Can you explain why SMOTE/oversampling must happen after the train/test split?

---

*Tip: for this cluster, interviewers often present a messy dataset scenario ("here's a churn dataset with missing values, categorical features, and 2% positive class — walk me through your prep pipeline"). Practice narrating an end-to-end pipeline out loud, in order: split → handle missing values (fit on train) → encode → scale (fit on train) → handle imbalance (on train only) → train → evaluate on untouched test set.*
