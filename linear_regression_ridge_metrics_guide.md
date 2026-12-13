# Data Science Interview Study Guide: Linear Regression, Metrics & Ridge

---

## 1. Linear Regression — The Model

**The equation:**

y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε

- β₀ = intercept
- β₁...βₙ = coefficients (how much y changes per unit change in that feature, holding others constant)
- ε = irreducible error/noise the model can't explain

**Goal:** find the coefficients that best fit the data — "best" is defined by the cost function (below).

---

## 2. Assumptions of Linear Regression

This is one of the most commonly asked interview questions in this cluster — be ready to name all of these and briefly say how you'd check each one.

| Assumption | What it means | How to check |
|---|---|---|
| **Linearity** | Relationship between X and y is actually linear | Scatterplots of each feature vs. y, residual plots |
| **Independence of errors** | Residuals aren't correlated with each other | Durbin-Watson test (especially relevant for time series data) |
| **Homoscedasticity** | Residuals have constant variance across all levels of X (no "funnel" shape) | Plot residuals vs. predicted values — look for a random scatter, not a cone shape |
| **Normality of residuals** | Errors are normally distributed (matters most for valid CIs/hypothesis tests on coefficients, less for point predictions) | Q-Q plot, Shapiro-Wilk test |
| **No multicollinearity** | Features aren't highly correlated with each other | VIF (Variance Inflation Factor), correlation matrix |

**Interview point:** violating linearity or homoscedasticity biases your *predictions/inference*, while violating normality mainly affects the validity of *confidence intervals and p-values on your coefficients*, not the point estimates themselves — a nuance worth stating if pushed further.

**What heteroscedasticity looks like and why it matters:** if residual variance grows as predicted values grow (a classic "cone" shape fanning out), your model is more uncertain at higher values than lower ones, but ordinary least squares treats all errors as equally trustworthy — this makes your standard errors (and therefore your p-values/CIs on coefficients) unreliable, even if the point predictions themselves are roughly fine.

---

## 3. Cost Function

**Ordinary Least Squares (OLS) — the standard cost function:**

J(β) = Σ(yᵢ − ŷᵢ)² = Σ(yᵢ − (β₀ + β₁x₁ + ... ))²

This is the **sum of squared residuals (SSR)**, often normalized to mean squared error by dividing by n.

**Why squared, not absolute error?**
- Squaring penalizes larger errors disproportionately more than small ones — a error of 10 contributes 100 to the cost, while two errors of 5 only contribute 50 total. This makes the model more sensitive to large misses.
- Squared error is differentiable everywhere (absolute value has a kink at 0), which matters for using calculus-based optimization like gradient descent or the closed-form normal equation
- Downside: this same sensitivity makes OLS more sensitive to outliers than an absolute-error-based approach would be

**Closed-form solution exists:** unlike many ML models, linear regression has an exact analytical solution (the "normal equation"): β = (XᵀX)⁻¹Xᵀy — no iterative optimization strictly required for small-to-medium datasets, though gradient descent is still commonly used/taught since XᵀX can be expensive or unstable to invert for large/high-dimensional data.

---

## 4. Gradient Descent (High Level)

**The idea:** iteratively adjust coefficients to reduce the cost function, moving in the direction that decreases error fastest.

**The update rule (conceptual):**

β_new = β_old − learning_rate × (∂J/∂β)

- The gradient (∂J/∂β) tells you the slope of the cost function at your current point — which direction increases cost
- You step in the *opposite* direction (downhill) to reduce cost
- **Learning rate** controls step size:
  - Too small → converges very slowly, many iterations needed
  - Too large → can overshoot the minimum, or even diverge (cost increases instead of decreasing)

**Why it matters even though linear regression has a closed-form solution:** gradient descent generalizes to models where no closed-form solution exists (logistic regression, neural networks) — understanding it here builds the foundation for those. Also relevant when the dataset is too large for the matrix inversion in the normal equation to be computationally practical.

**Variants worth naming if asked:**
- **Batch gradient descent:** uses the full dataset per update step — stable but slow on large data
- **Stochastic gradient descent (SGD):** uses one random sample per update — much faster per step, noisier convergence path
- **Mini-batch gradient descent:** a middle ground, uses small batches — the common default in practice

---

## 5. Multicollinearity

**Definition:** when two or more predictor features are highly correlated with each other.

**Why it's a problem:**
- Coefficient estimates become unstable and hard to interpret — small changes in the data can swing coefficients wildly, and their signs can even flip in counterintuitive ways
- Standard errors on coefficients inflate, making it hard to tell which correlated feature is actually driving the relationship with y
- **Important nuance for interviews:** multicollinearity doesn't hurt the model's overall *predictive accuracy* much (R² and predictions on new data can still be fine) — it mainly damages your ability to *interpret* individual coefficients. This distinction (prediction vs. interpretation) is a great thing to say if asked "does multicollinearity ruin my model?"

**Detection:**
- **Correlation matrix** between features — a quick first pass
- **VIF (Variance Inflation Factor):** VIFᵢ = 1 / (1 − R²ᵢ), where R²ᵢ comes from regressing feature i on all other features. VIF > 5 or 10 is commonly flagged as a warning sign

**Fixes:**
- Drop one of the correlated features
- Combine correlated features (e.g., PCA, or a composite index)
- Use regularization (Ridge specifically handles multicollinearity well — see below)

---

## 6. Regularization (brief intro, expanded with Ridge below)

**The core idea:** add a penalty term to the cost function that discourages coefficients from growing too large, which helps prevent overfitting and stabilizes coefficient estimates when features are correlated.

General form:

J(β) = SSR + λ × (penalty on coefficients)

λ (lambda) controls how much you penalize large coefficients — λ = 0 reduces to plain OLS; larger λ shrinks coefficients more aggressively (more bias, less variance).

---

## 7. Ridge Regression

**Cost function:**

J(β) = Σ(yᵢ − ŷᵢ)² + λ Σβⱼ²

This adds an **L2 penalty** — the sum of *squared* coefficients — to the normal OLS cost function.

**What it actually does:** shrinks coefficients toward zero (but never exactly to zero) proportional to their size — large coefficients get shrunk more than small ones, in relative terms. This is a direct fix for multicollinearity: when features are correlated, OLS can assign wildly large, unstable coefficients to them (sometimes with opposite signs that "cancel out"); Ridge's penalty discourages that instability and tends to spread the coefficient weight more evenly across correlated features.

**Bias-variance tradeoff, concretely:** Ridge intentionally introduces a small amount of **bias** (coefficients are shrunk away from their "true" OLS values) in exchange for a meaningful reduction in **variance** (the model is far less sensitive to small changes in the training data). This tradeoff is worth it when OLS is overfitting or when multicollinearity is making coefficients unstable — you accept a slightly worse fit on training data for a model that generalizes better.

**λ (lambda) — the key hyperparameter:**
- λ = 0 → Ridge reduces exactly to OLS
- λ → ∞ → all coefficients shrink toward 0 (model approaches just predicting the mean of y)
- Chosen via cross-validation, sweeping over a range of λ values and picking whichever minimizes validation error

**Feature scaling requirement — a common interview trap:** Ridge penalizes the *magnitude* of coefficients, so if features are on wildly different scales (e.g., age in years vs. income in dollars), the penalty unfairly punishes features that naturally require larger coefficients just because of their units. **You must standardize features before applying Ridge** — this is a very specific, concrete gotcha interviewers like to check for.

---

## Quick Comparison: OLS vs. Ridge

| | OLS | Ridge |
|---|---|---|
| Penalty | None | λΣβⱼ² (L2) |
| Coefficients can be exactly 0? | No | No (shrunk, but not exactly zero — this is what distinguishes it from Lasso, which *can* zero out coefficients) |
| Handles multicollinearity? | Poorly — unstable coefficients | Well — stabilizes and shrinks correlated coefficients |
| Requires feature scaling? | Not strictly necessary for the model itself (though often good practice) | **Yes, essential** — penalty is scale-sensitive |
| Risk | Overfitting, unstable coefficients with correlated features | Slight bias introduced, needs tuning λ |

*(Quick preview since you'll likely cover it next time: Lasso uses an L1 penalty — sum of absolute values of coefficients — which can shrink coefficients all the way to exactly zero, making it useful for feature selection. That's the key structural difference from Ridge worth flagging now.)*

---

## 8. Metrics

**RMSE (Root Mean Squared Error):**

RMSE = √[ Σ(yᵢ − ŷᵢ)² / n ]

- Same units as the target variable (unlike MSE, which is in squared units) — this is why RMSE is preferred over MSE for reporting/interpretation
- Penalizes large errors more heavily than small ones (squaring effect) — a model with a few very large errors will have a noticeably worse RMSE than one with many small, evenly spread errors, even if total error is similar
- Sensitive to outliers, for the same reason

**MAE (Mean Absolute Error):**

MAE = Σ|yᵢ − ŷᵢ| / n

- Also in the same units as the target
- Treats all errors proportionally to their size — a 10-unit error contributes exactly 10x more than a 1-unit error, not 100x like RMSE
- More robust to outliers than RMSE, since it doesn't square (and therefore amplify) large deviations

**RMSE vs. MAE — the interview framing:**
RMSE > MAE always (mathematically guaranteed) — the gap between them tells you something: if RMSE is much larger than MAE, that signals a few large errors (outliers) are dragging RMSE up disproportionately. If RMSE ≈ MAE, errors are fairly uniform in size. This comparison itself is a useful diagnostic, not just "pick one."

**Which to use when:** MAE if you want a metric robust to outliers and interpretable as "average error magnitude." RMSE if large errors are disproportionately costly in your business context (e.g., in demand forecasting, being off by 100 units once is worse than being off by 10 units ten separate times) and you want the metric to reflect that.

**R² (Coefficient of Determination):**

R² = 1 − (SS_residual / SS_total) = 1 − [Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳ)²]

- Interpreted as "the proportion of variance in y explained by the model" — R² = 0.75 means the model explains 75% of the variance in the target
- R² = 1 → perfect fit; R² = 0 → model does no better than just predicting the mean of y every time; R² can go **negative** if the model performs *worse* than that naive mean-prediction baseline (a common surprise — worth mentioning you know this can happen, e.g., on badly overfit models applied to new data)

**The interview trap with R²:** it **always increases (or stays the same) as you add more features**, even completely irrelevant ones — it never penalizes model complexity. This makes plain R² unreliable for comparing models with different numbers of features.

**Adjusted R²** fixes this:

Adjusted R² = 1 − [(1 − R²)(n − 1) / (n − k − 1)]

where n = number of observations, k = number of features. It includes a penalty for adding features that don't meaningfully improve the fit — if a new feature doesn't pull its weight, adjusted R² can actually decrease even as plain R² ticks up. This is the metric to reach for specifically when comparing models with different numbers of predictors.

---

## Quick-Fire Prep Checklist

- [ ] Can you name all five linear regression assumptions without hesitation?
- [ ] Can you explain why squared error is used in the cost function instead of absolute error?
- [ ] Can you describe gradient descent in plain English, including what the learning rate controls?
- [ ] Can you explain why multicollinearity hurts interpretation but not necessarily prediction?
- [ ] Can you state the Ridge cost function and explain what λ controls at both extremes?
- [ ] Can you explain why Ridge requires feature scaling but OLS technically doesn't?
- [ ] Can you explain the RMSE vs. MAE tradeoff, and when you'd pick one over the other?
- [ ] Can you explain why R² always increases with more features, and why adjusted R² fixes that?

---

*Tip: a strong closing move in this topic cluster is connecting regularization back to the bias-variance tradeoff explicitly — interviewers want to hear "Ridge trades a little bias for a lot less variance," not just "it prevents overfitting" as a vague phrase.*
