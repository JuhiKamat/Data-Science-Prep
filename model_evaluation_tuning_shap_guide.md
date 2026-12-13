# Data Science Interview Study Guide: Model Evaluation, Bias-Variance, Tuning & Interpretability

*(This is the "meta" layer that sits on top of every algorithm you've studied — it's about how you validate, tune, and explain any model, not any one specific algorithm.)*

---

## 1. Bias vs. Variance — The Foundational Framework

**Bias:** error from overly simplistic assumptions in the model — the model consistently misses real patterns in the data, regardless of which training set it sees.

**Variance:** error from excessive sensitivity to the specific training data — the model changes drastically depending on which particular training set it happened to see, even if the underlying true relationship is the same.

**The formal decomposition (good to have ready if pushed mathematically):**

Total Expected Error = Bias² + Variance + Irreducible Error

- **Irreducible error:** noise inherent in the data itself, that no model can ever eliminate, regardless of how good it is

**Intuition via the classic dartboard analogy:**
- High bias, low variance: darts land consistently in the same spot, but that spot is far from the bullseye (consistently wrong)
- Low bias, high variance: darts scatter widely around the bullseye, but their average position is roughly correct (right on average, but unreliable individually)
- High bias, high variance: darts scatter widely AND are far from the bullseye (worst case)
- Low bias, low variance: darts cluster tightly right around the bullseye (the goal)

**Mapping this to models you've studied (a strong thing to be able to do live):**
- Linear regression, Naive Bayes: typically high bias, low variance (simple, stable assumptions)
- Unconstrained decision tree, KNN with k=1: typically low bias, high variance (flexible, unstable)
- Ridge/Lasso: deliberately trade a bit of bias for less variance
- Random Forest: reduces variance (vs. a single tree) via averaging
- Boosting: reduces bias (vs. a single weak learner) via sequential correction

---

## 2. Underfitting vs. Overfitting

**Underfitting (high bias):** the model is too simple to capture the real pattern — performs poorly on **both** training and test/validation data.
- Causes: model too simple (e.g., linear model on non-linear data), too much regularization, too few features, not trained long enough
- Fixes: increase model complexity, add features/polynomial terms, reduce regularization strength, train longer

**Overfitting (high variance):** the model captures noise in the training data as if it were signal — performs very well on training data but poorly on test/validation data.
- Causes: model too complex relative to the amount of data, too little regularization, training for too long, too many irrelevant features, noisy/small dataset
- Fixes: regularization (Ridge/Lasso/dropout), more training data, simpler model, cross-validation for tuning, early stopping, pruning (for trees), feature selection

**How to diagnose which one you have — the single most practical skill here:**

| | Training error | Validation/test error | Gap between them |
|---|---|---|---|
| Underfitting | High | High | Small |
| Good fit | Low-moderate | Low-moderate | Small |
| Overfitting | Low | High | Large |

**Learning curves** (training set size on x-axis, error on y-axis, two lines for train and validation error) are the standard diagnostic tool:
- If both curves plateau at a high error, close together → underfitting → more data won't help much; you need a more complex model
- If there's a large, persistent gap between a low training error and a high validation error → overfitting → more data (if available) or more regularization will likely help
- This "would more data even help?" question is a genuinely common interview follow-up, and the learning curve shape is exactly how you'd answer it with evidence rather than guessing

---

## 3. Cross-Validation

**Why a single train/test split isn't always enough:** performance on one specific split can be somewhat lucky or unlucky, especially with a smaller dataset — you get one noisy estimate of how the model generalizes.

**K-Fold Cross-Validation:**
1. Split the data into k equal folds
2. Train on k−1 folds, validate on the remaining fold
3. Rotate which fold is held out, repeating k times
4. Average the k validation scores to get a more robust estimate of generalization performance

**Common choice:** k=5 or k=10 — a well-known bias-variance tradeoff exists in choosing k itself:
- **Larger k** (e.g., k=10, or leave-one-out where k=n): each training fold is nearly the full dataset, so bias in the performance estimate is low, but the k validation scores end up highly correlated with each other (since training sets overlap heavily), so variance of the overall estimate is higher, and it's more computationally expensive
- **Smaller k** (e.g., k=3): faster, but each training fold is meaningfully smaller than the full dataset, which can bias the performance estimate (since the model is trained on less data than it would be in production) — worth naming this specific k-choice tradeoff if asked "why not just always use a huge k?"

**Variants (recap from your preprocessing guide, worth having alongside this):**
- **Stratified K-Fold:** preserves class proportions per fold — essential for imbalanced classification
- **Time Series Split:** respects chronological order, never trains on future data to predict the past
- **Leave-One-Out CV (LOOCV):** k = n, each fold is a single data point — very low bias but high variance and very expensive; rarely used except on very small datasets

**Interview point:** cross-validation gives you a more reliable **estimate** of generalization performance, and is also the standard tool for **hyperparameter tuning** — you don't want to tune hyperparameters based on a single train/test split, since you'd risk overfitting your hyperparameter choices to that one particular split (a subtler form of leakage worth mentioning).

---

## 4. Grid Search

**The idea:** define a specific grid of hyperparameter values to try (e.g., for SVM: C ∈ {0.1, 1, 10}, γ ∈ {0.01, 0.1, 1}), then **exhaustively** train and cross-validate a model for **every single combination**, and pick whichever combination scored best.

With the example above: 3 values of C × 3 values of γ = 9 total combinations, each evaluated via (say) 5-fold CV → 45 total model fits.

**Strength:** guaranteed to find the best combination *within the grid you defined* — thorough and reproducible.

**Weakness:** computationally expensive — the number of combinations grows **multiplicatively** with the number of hyperparameters and values per hyperparameter (the "curse of dimensionality" applied to hyperparameter tuning). With 5 hyperparameters and 5 values each, that's already 5⁵ = 3,125 combinations — often computationally infeasible, especially for slow-to-train models like XGBoost or deep neural networks.

---

## 5. Random Search

**The idea:** instead of trying every combination, randomly sample a fixed number of hyperparameter combinations from specified distributions/ranges, and evaluate only those.

**Why this often works better than grid search in practice — the key insight, worth explaining precisely:**

Not all hyperparameters matter equally for a given model/dataset — often, only one or two hyperparameters have a large effect on performance, while others matter much less. Grid search wastes a lot of its budget testing many fine-grained variations of the *unimportant* hyperparameters (since it varies every dimension equally, in a fixed grid pattern). Random search, by sampling randomly across the whole space, ends up testing many more *distinct values* of each individual hyperparameter for the same total number of trials — so it's much more likely to stumble onto a good value for whichever hyperparameter actually matters most, without wasting the same fixed budget on a rigid grid.

**A concrete framing to have ready:** "If I have a fixed budget of, say, 50 model fits, grid search might only let me test 2-3 distinct values per hyperparameter (since the grid is a rigid Cartesian product), while random search with 50 random samples could test up to 50 distinct values of the one hyperparameter that actually matters most — that's why random search tends to find good regions of the hyperparameter space faster in high-dimensional search spaces, even though it's not exhaustive."

**When grid search is still fine:** when you have very few hyperparameters (1-2) and a small number of sensible values for each — the combinatorial explosion isn't a real problem yet, so exhaustive search is affordable and gives you the guaranteed-best-within-grid property.

**Worth mentioning if pushed further:** more advanced methods exist beyond grid/random search — **Bayesian optimization** (e.g., via libraries like Optuna or Hyperopt) uses the results of previous trials to intelligently choose the next combination to try, rather than searching blindly or randomly, converging on good hyperparameters with fewer total trials than either grid or random search. Good to know this exists as the "next level up" answer if an interviewer asks "is there anything better than random search?"

---

## 6. Feature Importance

**Why it matters beyond just "which feature is best":** feature importance helps with model interpretability/explainability (especially important in regulated domains), feature selection (dropping unhelpful features to simplify the model), and sanity-checking that the model is learning something sensible (e.g., if an ID column somehow shows up as "important," that's a red flag for a leakage bug, not a real insight).

**Model-specific importance (recap, tying earlier guides together):**
- **Linear/logistic regression:** coefficient magnitude (after standardizing features, so magnitudes are comparable) indicates importance, along with the sign indicating direction of effect
- **Decision trees / Random Forest / Gradient Boosting:** importance based on total impurity reduction attributed to each feature across all splits that used it (Mean Decrease in Impurity) — as covered in your tree-based guides

**Limitations of built-in (impurity-based) feature importance — the key interview gotcha:**
- Biased toward **high-cardinality** features (features with many unique values get more opportunities to be selected for splits, inflating their apparent importance even if not genuinely more predictive)
- Doesn't account well for **correlated features** — importance can be arbitrarily split between two correlated features, making each look individually less important than the underlying concept they both represent actually is
- Model-specific — you can't directly compare feature importance values across different types of models (e.g., a Random Forest's importance score isn't on the same scale or meaning as a linear regression's coefficient)

**Permutation importance — a model-agnostic alternative:**
1. Train the model normally
2. Take one feature, and randomly shuffle its values across all rows (breaking its relationship with the target, while preserving its marginal distribution)
3. Measure how much model performance (e.g., accuracy, RMSE) drops
4. A large performance drop → the feature was important; little to no drop → the feature wasn't contributing much
5. Repeat for every feature

**Why this is often preferred:** it works for **any** model (not just trees), directly measures impact on actual predictive performance (not just an internal proxy like impurity reduction), and isn't inherently biased toward high-cardinality features the way impurity-based importance can be. The tradeoff: it's more computationally expensive, since it requires re-predicting on the full (or held-out) dataset once per feature.

---

## 7. SHAP (SHapley Additive exPlanations) — Basic Intuition

**The problem SHAP solves:** feature importance (impurity-based or permutation) tells you which features matter *overall*, across the whole dataset — but it doesn't tell you **why the model made this specific prediction for this specific individual data point.** SHAP is designed for that second, more granular question: local, per-prediction explainability.

**The core idea, borrowed from cooperative game theory (Shapley values):**

Imagine each feature as a "player" in a game where the "payout" is the model's prediction. The question SHAP answers: **how much did each feature individually contribute to pushing this specific prediction away from the average/baseline prediction?**

**The intuition without the heavy game-theory math:** to fairly credit each feature's contribution, SHAP conceptually considers every possible **order** in which features could be "added" to the model's reasoning, and for each order, measures how much the prediction changes when that feature gets added on top of the features already considered. It then averages this contribution across all possible orderings. This ensures the credit given to each feature accounts for its effect both alone and in combination with every other feature — not just in isolation, which is what makes it more principled than simpler attribution methods.

**A worked-example framing to have ready (no need to compute Shapley values by hand — just narrate the interpretation):**

Say a model predicts a specific loan applicant has a 75% probability of default, while the average predicted probability across all applicants is 20%. SHAP can break down that 55-percentage-point gap feature by feature:
- "Income below $30k" contributed +25 percentage points (pushed prediction toward default)
- "5 missed payments in the last year" contributed +20 percentage points
- "Long credit history" contributed −10 percentage points (pushed toward not-default, partially offsetting)
- Remaining smaller contributions from other features make up the rest

This gives a **per-individual, additive breakdown** — the SHAP values for one prediction literally sum up to the difference between that prediction and the baseline average prediction, which is what makes SHAP outputs both intuitive and mathematically consistent.

**Why SHAP is useful in interviews/practice, specifically:**
- **Local explainability:** explains one specific prediction (crucial in regulated domains — e.g., explaining to a specific loan applicant *why* they were denied, not just "income matters in general")
- **Global explainability too:** averaging SHAP values' magnitudes across all predictions gives you a global feature importance ranking as well — so SHAP unifies both local and global explanation in one framework, a genuinely nice property worth naming
- **Model-agnostic in principle** (works conceptually for any model), though specific fast implementations exist for tree-based models (TreeSHAP) that are much more computationally efficient than the general-purpose version

**The one-sentence summary if asked "what is SHAP, in plain English?":** "SHAP tells you, for one specific prediction, exactly how much each individual feature pushed that prediction up or down relative to the average prediction — giving a fair, additive breakdown of 'why did the model say this' for that particular case, not just which features matter in general."

---

## Quick-Fire Prep Checklist

- [ ] Can you state the bias-variance decomposition formula and explain the dartboard analogy?
- [ ] Can you map at least 4 algorithms you've studied onto the bias-variance spectrum?
- [ ] Can you diagnose overfitting vs. underfitting from a train/validation error gap, and describe what a learning curve would look like for each?
- [ ] Can you explain the k-choice tradeoff in k-fold CV (why not just always use a huge k)?
- [ ] Can you explain precisely *why* random search often beats grid search, not just that it does?
- [ ] Can you name a limitation of impurity-based feature importance, and explain how permutation importance fixes it?
- [ ] Can you explain what SHAP does in plain English, without needing to derive Shapley values mathematically?
- [ ] Can you explain the difference between local (SHAP, one prediction) and global (permutation importance, whole model) explainability?

---

*Tip: this cluster is the "glue" that interviewers use to test whether you can reason about models in general, not just recite facts about one algorithm — questions here often sound like "your model has 95% train accuracy and 70% test accuracy, walk me through what you'd check and do next." Practice giving a structured answer: name it as overfitting → check the train/val gap and learning curve to confirm → discuss regularization, more data, or simpler model as fixes → mention cross-validation as how you'd validate the fix actually worked, not just hope it did.*
