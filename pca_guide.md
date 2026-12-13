# Data Science Interview Study Guide: PCA (Principal Component Analysis)

*(This pairs naturally with clustering — often used before K-means/DBSCAN to fight the curse of dimensionality, or after clustering to visualize high-dimensional clusters in 2D.)*

---

## 1. The Core Idea

PCA is a **dimensionality reduction** technique — it takes data with many features and compresses it into fewer new features, while preserving as much of the original information (specifically, variance) as possible.

**The key insight it's built on:** in real datasets, features are often correlated with each other, which means there's redundant information — you don't always need every original feature to capture most of what's actually going on in the data. PCA finds a smaller set of new features that captures most of that same information more efficiently.

**What "new features" means, precisely:** PCA doesn't select a subset of your original features — it creates entirely new features, called **principal components**, which are **linear combinations** of all the original features. This is an important distinction from feature selection (like Lasso zeroing out coefficients) — PCA is a form of feature *extraction*, not feature *selection*.

---

## 2. What a Principal Component Actually Is

Picture a 2D scatterplot of two correlated features (say, height and weight) — the points form an elongated cloud, roughly along a diagonal direction, because taller people tend to weigh more.

- **The first principal component (PC1)** is the direction in the data along which the data varies the **most** — literally the axis you could draw through that elongated cloud that captures the most spread. If you projected every point onto this single line, you'd retain more of the original variation than projecting onto any other possible line.
- **The second principal component (PC2)** is the direction of the *next* most variance, **subject to being orthogonal (perpendicular) to PC1** — capturing whatever variation PC1 didn't already capture.
- This continues: each subsequent PC captures the next most variance, while remaining orthogonal to all previous components.

**Why orthogonality matters — a key structural fact:** because each PC is orthogonal to the others, the principal components are **uncorrelated with each other** by construction, even if the original features were highly correlated. This is actually one of PCA's practical benefits: it can be used specifically to eliminate multicollinearity before feeding features into a model like linear regression.

---

## 3. The Math, at the Level Interviews Actually Test

You won't usually be asked to derive PCA from scratch, but you should know the pipeline of *what's actually being computed*, since "walk me through what PCA does mathematically" is a common deeper question.

1. **Standardize the data** (critical first step — see section 5)
2. **Compute the covariance matrix** of the standardized features — this matrix captures how every pair of features varies together
3. **Compute the eigenvectors and eigenvalues of the covariance matrix**
   - Each **eigenvector** represents a direction (a candidate principal component axis)
   - Each corresponding **eigenvalue** represents how much variance is captured along that eigenvector's direction — a bigger eigenvalue means that direction captures more of the data's spread
4. **Sort eigenvectors by their eigenvalues, in descending order** — the eigenvector with the largest eigenvalue becomes PC1, the next becomes PC2, and so on
5. **Project the original data onto the top k eigenvectors** (the k with the largest eigenvalues) — this gives you your new, reduced-dimensionality dataset

**The one-sentence version to have ready:** "PCA computes the covariance matrix of the (standardized) data, finds its eigenvectors and eigenvalues, and uses the eigenvectors with the largest eigenvalues as the new axes — because those eigenvalues directly tell you how much variance each direction captures."

---

## 4. Explained Variance Ratio — Deciding How Many Components to Keep

Each principal component's eigenvalue can be converted into an **explained variance ratio**: what fraction of the data's total variance that specific component accounts for.

**Practical process for choosing the number of components to keep:**
1. Compute the explained variance ratio for every component
2. Plot a **scree plot** — components on the x-axis, explained variance (or cumulative explained variance) on the y-axis
3. Either look for an "elbow" in the scree plot (conceptually the same idea as the elbow method in K-means — a point where additional components stop adding much value), or set a target threshold for **cumulative** explained variance (a very common practical rule: keep enough components to explain 90-95% of total variance) and pick the smallest number of components that clears that threshold

**Worked example:** suppose you have 10 original features, and the explained variance ratios of the components (sorted) are: [0.40, 0.25, 0.15, 0.08, 0.05, 0.03, 0.02, 0.01, 0.005, 0.005]. Cumulative sum: 0.40, 0.65, 0.80, 0.88, 0.93, 0.96... To hit a 90% threshold, you'd need the first **5 components** (cumulative = 0.93) — reducing 10 original features down to 5 new components while retaining 93% of the original variance.

---

## 5. Why Standardization Is Absolutely Required Before PCA

This is one of the most concrete, checkable interview facts about PCA — same scaling logic you've seen with Ridge/Lasso/KNN/SVM/K-means, but especially critical here.

**Why it matters so specifically for PCA:** PCA is explicitly trying to find directions of *maximum variance*. If one feature is measured in a unit with a naturally larger numeric range (e.g., income in dollars, ranging into the tens of thousands, vs. age in years, ranging 0-100), that feature will have artificially inflated variance purely due to its units — and PCA will be drawn toward that feature's direction almost automatically, not because it's actually more informative, but purely because of scale. **Without standardizing first, PCA essentially just re-discovers whichever original feature happened to have the largest raw numeric range** — completely defeating the purpose of the technique.

**The fix:** standardize every feature (mean 0, standard deviation 1) before computing the covariance matrix — this ensures every feature contributes based on its actual pattern of variation, not its arbitrary original units.

---

## 6. Interpreting Principal Components — The Tricky Part

**The key tradeoff/limitation to be upfront about:** principal components are linear combinations of *all* the original features (e.g., PC1 might be "0.4×income + 0.3×age − 0.2×debt + ..."), so they **lose direct, clean interpretability**. You can't say "PC1 represents income" the way you could point to a single original feature — a genuinely important limitation, especially compared to Lasso, which keeps original, interpretable features (just fewer of them).

**How people still extract some interpretation in practice:** look at the **loadings** — the weight/coefficient each original feature contributes to a given principal component. If PC1 has large positive loadings from "income," "spending," and "credit limit," and small loadings from everything else, you might reasonably describe PC1 as something like "an overall financial capacity" dimension — though this is always somewhat subjective, informed interpretation rather than a guaranteed clean label.

---

## 7. Common Use Cases

- **Dimensionality reduction before modeling:** reduce hundreds of features down to a manageable number before feeding into a model — especially useful for models that struggle with high dimensionality (like KNN) or datasets prone to the curse of dimensionality
- **Fighting multicollinearity:** since principal components are uncorrelated by construction, you can run PCA before linear/logistic regression specifically to eliminate multicollinearity issues (an alternative approach to Ridge regression for this same underlying problem, though at the cost of interpretability, as noted above)
- **Visualization:** compress high-dimensional data down to 2 or 3 components specifically so it can be plotted and visually inspected — extremely common alongside clustering, to visualize whether K-means or DBSCAN clusters look sensible when projected down to 2D
- **Noise reduction:** since later components (with small eigenvalues) often capture noise rather than genuine signal, dropping them can sometimes improve downstream model performance by removing that noise
- **Speeding up training:** fewer features generally means faster training, especially valuable for computationally expensive models

---

## 8. Limitations and When PCA Is the Wrong Tool

- **Only captures linear relationships:** PCA finds *linear* combinations of features that maximize variance — if the true structure in your data is non-linear (e.g., data that lies along a curved manifold), PCA won't capture it well. (Kernel PCA, or non-linear techniques like t-SNE/UMAP, exist specifically for this — worth a one-line mention if pushed: "t-SNE and UMAP are generally better than PCA specifically for visualization of complex, non-linear structure, though they're not typically used as a preprocessing step before modeling the way PCA is, since they don't have as clean/consistent a mathematical mapping for new/unseen points.")
- **Sensitive to outliers:** since it's built on variance (a mean-based, squared-deviation quantity), a few extreme outliers can disproportionately influence which directions get identified as "high variance," skewing the components
- **Loses interpretability**, as discussed
- **Maximizing variance doesn't guarantee maximizing predictive usefulness:** PCA is unsupervised — it has no idea what your actual target variable is, and simply optimizes for variance. It's entirely possible that a low-variance direction in your data is actually the most predictive one for your target, and PCA could discard it. This is a genuinely important limitation to state if asked "is PCA always a good idea before modeling?" — the honest answer is "not necessarily, since it optimizes for variance, not predictive power for your specific target."

---

## 9. PCA vs. Feature Selection (Lasso) — A Useful Contrast

| | PCA | Lasso (as feature selection) |
|---|---|---|
| Type | Feature extraction (creates new features) | Feature selection (keeps a subset of original features) |
| Interpretability of result | Low — components are combinations of all features | High — remaining features are the original, meaningful ones |
| Considers the target variable? | No — purely unsupervised, based on variance only | Yes — supervised, selects features based on their relationship to the target |
| Use case | Compress/visualize data, remove multicollinearity, reduce dimensionality generally | Build a simpler, more interpretable predictive model |

**A clean way to state the choice if asked:** "If I need interpretability and care specifically about predictive performance on a target, I'd lean toward Lasso for feature selection. If I'm doing exploratory analysis, visualization, or specifically need to remove multicollinearity without caring about interpretability, I'd reach for PCA."

---

## 10. Worked Conceptual Example

**Scenario:** a dataset of 50 financial features per customer (income, savings, debt, credit score, spending across a dozen categories, etc.) — you want to visualize whether natural customer segments exist, before running K-means.

1. Standardize all 50 features
2. Run PCA, examine the scree plot — suppose the first 2 components already explain 70% of total variance (common in financial data, since many of these features are naturally correlated with each other — income, savings, and spending all tend to move together)
3. Plot customers on just these 2 components (PC1 on x-axis, PC2 on y-axis) — a 2D scatterplot you can actually look at, even though the original data had 50 dimensions
4. Visually inspect: do distinct groupings appear? If so, this gives you an early, cheap sanity check on whether K-means is likely to find meaningful structure, and roughly how many clusters (k) might make sense, before running the full clustering pipeline
5. **Caveat worth stating:** since only 70% of variance is captured in 2D, some real structure that exists in the other 30% (spread across the remaining 48 components) won't be visible in this plot — a good reminder that PCA visualization is a useful first look, not the full picture.

---

## Quick-Fire Prep Checklist

- [ ] Can you explain what a principal component is, using the "direction of maximum variance" framing?
- [ ] Can you walk through the PCA computation pipeline (standardize → covariance matrix → eigenvectors/eigenvalues → project)?
- [ ] Can you explain why eigenvalues specifically tell you how much variance each component captures?
- [ ] Can you explain why PCA requires standardization, using a concrete scale example?
- [ ] Can you explain how to choose the number of components to keep (scree plot, cumulative variance threshold)?
- [ ] Can you explain why PCA loses interpretability, and how loadings partially help with that?
- [ ] Can you explain why PCA doesn't guarantee retaining the most *predictive* information, just the highest-variance information?
- [ ] Can you contrast PCA (feature extraction) with Lasso (feature selection) and say when you'd use each?

---

*Tip: "explain PCA to me as if I'm not technical" is a genuinely common framing for this question, specifically to test whether you understand the core idea or just memorized the eigenvector math. Practice the height/weight elongated-cloud example — "PCA finds the direction your data naturally spreads out the most, and uses that as a new, single axis to summarize a lot of the original spread" — as a plain-English opener before diving into any math, since leading with intuition first is usually what interviewers are actually listening for.*
