# Data Science Interview Study Guide: K-Nearest Neighbors (KNN)

---

## 1. The Core Idea

KNN classifies (or predicts, for regression) a new data point based on the **k closest points** to it in the training data.

- **Classification:** look at the k nearest neighbors, take a **majority vote** of their class labels
- **Regression:** look at the k nearest neighbors, take the **average** (or weighted average) of their target values

There's no explicit training phase where the model "learns" parameters (no coefficients, no weights) — it just stores the training data and does all its work at prediction time. This is why KNN is called a **lazy learner** (or "instance-based learning"), in contrast to **eager learners** like linear/logistic regression or decision trees, which build an explicit model upfront during training.

---

## 2. Distance Metrics

KNN's whole mechanism depends on "closeness," so the choice of distance metric matters a lot.

**Euclidean distance** (most common default):

d(x, y) = √[ Σ(xᵢ − yᵢ)² ]

— straight-line distance, works well when features are continuous and on comparable scales.

**Manhattan distance:**

d(x, y) = Σ|xᵢ − yᵢ|

— sum of absolute differences ("city block" distance). Less sensitive to outliers in individual dimensions than Euclidean (no squaring), and can work better in high-dimensional spaces.

**Minkowski distance:** a generalization — Euclidean and Manhattan are both special cases (p=2 and p=1 respectively) of:

d(x, y) = [ Σ|xᵢ − yᵢ|ᵖ ]^(1/p)

**Hamming distance:** used for categorical/binary features — counts the number of positions where two vectors differ. Relevant if asked "how would you do KNN with categorical features?"

**Interview point:** be ready to say Euclidean is the default but not always right — if features are correlated or have very different scales/distributions, Euclidean distance can be misleading (see scaling section below).

---

## 3. Choosing K — the Most-Asked Interview Question in This Topic

**Small k (e.g., k=1):**
- Very flexible/complex decision boundary — follows the training data closely, including its noise
- **Low bias, high variance** — highly sensitive to individual noisy points; a single mislabeled training point can flip predictions for nearby test points
- Prone to **overfitting**

**Large k (e.g., k=n, the whole dataset):**
- Very smooth decision boundary — at the extreme, k=n just predicts the majority class for every single point regardless of input, ignoring local structure entirely
- **High bias, low variance** — more stable, but can miss real local patterns
- Prone to **underfitting**

**How to actually choose k in practice:**
- Cross-validation — try a range of k values, pick whichever minimizes validation error
- Rule of thumb sometimes cited: k ≈ √n as a starting point, but this is a rough heuristic, not a rule — CV is the real answer
- **Use an odd k for binary classification** to avoid tie votes (e.g., k=4 could split 2-2; k=5 avoids that) — a small, concrete detail interviewers like to check for

**The bias-variance framing to say out loud:** "k is essentially the model complexity knob for KNN — small k gives a flexible, low-bias/high-variance model; large k gives a smooth, high-bias/low-variance model. I'd pick k via cross-validation, looking at where validation error is minimized rather than picking a value arbitrarily."

---

## 4. Why Feature Scaling Is Essential for KNN

This is one of the most concrete, checkable interview points in this whole topic.

**Example:** predicting loan default using **age** (range: 20–70) and **income** (range: 20,000–200,000).

Without scaling, Euclidean distance between two points is dominated almost entirely by the income difference, since its raw numeric range is thousands of times larger than age's range — a 40-year age difference contributes almost nothing to the total distance compared to a $10,000 income difference, even if age is actually the more predictive feature. KNN would essentially become "nearest neighbor in income," ignoring age almost completely, purely as an artifact of units — not because income is actually more important.

**The fix:** standardize or normalize all features before computing distances, so every feature contributes proportionally, based on its actual variation, not its arbitrary units/scale.

This same logic connects directly back to why Ridge/Lasso/PCA also require scaling — anything relying on distance or on the *magnitude* of numbers (rather than tree-based splits, which only care about relative order) needs this.

---

## 5. Curse of Dimensionality

**The problem, explained:** as the number of features (dimensions) grows, the data becomes increasingly sparse in that high-dimensional space, and the notion of "nearest" neighbor starts to break down — in very high dimensions, the distance between the closest and farthest points in a dataset tends to converge, meaning almost all points end up looking roughly equidistant from any given query point. When "nearest" stops meaningfully distinguishing close from far, KNN's entire premise weakens.

**Practical consequence:** KNN tends to perform poorly on high-dimensional data (e.g., hundreds of features) unless you first apply dimensionality reduction (like PCA) or feature selection to cut down to the features that actually matter.

**Good interview line:** "KNN relies fundamentally on distance being meaningful — in high dimensions, that assumption breaks down, so I'd want to reduce dimensionality first, or fall back to a model less reliant on raw distance, like a tree-based method."

---

## 6. Computational Cost

- **Training:** essentially free — just storing the data (O(1) conceptually, though technically O(n) to store n points)
- **Prediction:** expensive — for every new point, you must compute the distance to *every* training point (O(n) per prediction, O(n×d) accounting for d dimensions), then find the k smallest
- This makes KNN slow at inference time on large datasets, which is the opposite tradeoff from most models (which are expensive to train but cheap to predict with)

**Speedups worth naming if asked:** KD-trees and Ball trees can speed up the nearest-neighbor search in lower dimensions (though they lose their advantage in very high dimensions — another curse-of-dimensionality consequence), and approximate nearest neighbor methods (e.g., LSH) are used at large scale in production systems.

---

## 7. Handling Ties and Weighted KNN

- **Tie votes** (e.g., k=4, 2-2 split in classification): resolved by reducing to the nearest single point, random tiebreak, or simply using an odd k to avoid the situation entirely
- **Weighted KNN:** instead of every neighbor getting an equal vote, weight each neighbor's contribution by inverse distance (closer neighbors count more) — this can help when the "right" k is ambiguous, since very close points naturally get more influence than borderline-included ones at the edge of the k-neighborhood

---

## 8. KNN Strengths & Weaknesses — Quick Summary

**Strengths:**
- Simple, intuitive, no training phase
- Naturally handles multi-class classification without modification
- Non-parametric — makes no assumption about the underlying data distribution (unlike linear/logistic regression, which assume a specific functional form)
- Can capture complex, non-linear decision boundaries

**Weaknesses:**
- Slow at prediction time, especially with large datasets
- Requires feature scaling
- Struggles in high dimensions (curse of dimensionality)
- Sensitive to irrelevant features and noisy data (since all features contribute to distance unless you've done feature selection)
- Sensitive to imbalanced classes — the majority class can dominate the vote in a neighborhood just by being more numerous overall, not because it's actually more likely for that specific point (worth connecting back to your class imbalance guide — e.g., stratified sampling or distance weighting can help here too)

---

## Quick-Fire Prep Checklist

- [ ] Can you explain why KNN is called a "lazy learner" and contrast it with an "eager learner"?
- [ ] Can you name at least two distance metrics and when you'd prefer one over the other?
- [ ] Can you explain the bias-variance tradeoff in terms of small vs. large k?
- [ ] Can you explain concretely (with a scale example) why KNN requires feature scaling?
- [ ] Can you explain the curse of dimensionality and why it specifically hurts KNN?
- [ ] Can you explain why KNN training is cheap but prediction is expensive — the reverse of most models?
- [ ] Can you explain how class imbalance can bias KNN's neighborhood vote?

---

*Tip: KNN is often used as a "compare and contrast" question — "how is KNN different from K-means?" (KNN is supervised classification/regression; K-means is unsupervised clustering — they share the letter K and a reliance on distance, but solve completely different problems). Practice that distinction explicitly, since the name similarity makes it a favorite trick question.*
