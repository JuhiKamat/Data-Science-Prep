# Data Science Interview Study Guide: Decision Trees

---

## 1. The Core Idea

A decision tree makes predictions by asking a series of yes/no (or threshold-based) questions about the features, splitting the data into progressively smaller, more "pure" groups, until it reaches a final prediction.

**Structure/vocabulary:**
- **Root node:** the very first split, using the whole dataset
- **Internal nodes:** subsequent decision points ("is age > 30?")
- **Leaf nodes:** terminal nodes with no further splits — these hold the final prediction (a class label for classification, or a numeric value for regression)
- **Depth:** number of levels from root to the deepest leaf

**Example intuition:** predicting loan default. Root split might be "income > $40k?" → if no, next split might be "credit score > 650?" → and so on, until you reach a leaf like "high risk, 80% default rate" or "low risk, 5% default rate."

Trees are considered **non-parametric** — they make no assumption about the underlying data distribution or the functional form of the relationship between features and target (unlike linear/logistic regression, which assume linearity). This lets them naturally capture non-linear relationships and interactions between features without you having to manually engineer them.

---

## 2. How a Split Is Chosen — The Actual Mechanics

At every node, the algorithm considers every feature and every possible split point for that feature, and picks whichever split makes the resulting child nodes **most "pure"** (i.e., as close to containing only one class as possible, for classification).

This requires a way to *measure* impurity. There are two standard measures for classification:

### Gini Impurity

Gini = 1 − Σ(pᵢ)²

where pᵢ is the proportion of class i in that node.

- Gini = 0 → perfectly pure node (only one class present)
- Gini is maximized when classes are perfectly mixed (e.g., 0.5 for a 50/50 binary split — this is the worst case, maximum impurity)

**Worked example:** a node with 10 samples, 6 of class A, 4 of class B.
p(A) = 0.6, p(B) = 0.4
Gini = 1 − (0.6² + 0.4²) = 1 − (0.36 + 0.16) = 1 − 0.52 = **0.48**

### Entropy / Information Gain

Entropy = −Σ pᵢ log₂(pᵢ)

- Entropy = 0 → perfectly pure node
- Entropy = 1 → maximum impurity for a binary split (50/50)

Same example: Entropy = −(0.6×log₂0.6 + 0.4×log₂0.4) = −(0.6×(−0.737) + 0.4×(−1.322)) = −(−0.442 − 0.529) = **0.971**

**Information Gain** = Entropy(parent) − weighted average Entropy(children). The algorithm picks whichever split **maximizes information gain** (equivalently, minimizes weighted child impurity).

**Gini vs. Entropy — the interview answer:**
They almost always lead to very similar trees in practice. The practical difference: Entropy involves a log calculation, making it slightly more computationally expensive than Gini (which is a simple polynomial), so **Gini is the more common default** (e.g., scikit-learn's default) purely for speed, not because it's meaningfully "better." Good to know this is a "mostly doesn't matter, pick Gini for speed" answer rather than something with a deep theoretical winner.

### For Regression Trees: Variance Reduction

Instead of Gini/Entropy (which need discrete classes), regression trees pick splits that minimize the **variance** (or equivalently, the sum of squared residuals) within each resulting child node — the goal is child nodes where the target values are as tightly clustered as possible, and the final prediction at a leaf is just the **mean** of the target values in that leaf.

---

## 3. The Full Splitting Algorithm (Put Together)

1. At the current node, for every feature, consider every possible split threshold
2. For each candidate split, compute the impurity (Gini/Entropy/variance) of the resulting two child nodes
3. Pick the single split (feature + threshold) that gives the greatest reduction in impurity (or the lowest weighted impurity across children)
4. Repeat this process recursively on each child node
5. Stop when a stopping condition is met (see below)

This is a **greedy algorithm** — at each step, it picks the locally best split without looking ahead to see if a different split now might lead to a better tree overall a few levels down. This is worth naming explicitly if asked "is a decision tree guaranteed to find the globally optimal tree?" → **No** — greedy splitting doesn't guarantee global optimality, but finding the truly optimal tree is computationally intractable (NP-hard) for any reasonably sized dataset, so greedy splitting is the practical standard approach.

---

## 4. Stopping Criteria / Hyperparameters (Controlling Overfitting)

A fully-grown tree (splitting until every leaf is 100% pure) will almost always **badly overfit** — it can memorize the training data completely, including its noise, since with enough splits you can isolate even a single training example. Controlling tree growth is the single most important practical skill for this topic.

| Hyperparameter | What it controls |
|---|---|
| **max_depth** | Maximum number of levels the tree can grow — most direct lever against overfitting |
| **min_samples_split** | Minimum number of samples required at a node before it's allowed to split further |
| **min_samples_leaf** | Minimum number of samples required in a leaf node — prevents tiny leaves that just memorize one or two points |
| **max_features** | Maximum number of features considered at each split (more relevant in Random Forest, but tunable in single trees too) |
| **min_impurity_decrease** | A split is only made if it decreases impurity by at least this much — stops splits that barely help |

**Pruning (an alternative/complementary approach to stopping early):**
- **Pre-pruning:** stop growing the tree early using the hyperparameters above (stop *before* it fully grows)
- **Post-pruning (cost-complexity pruning):** grow the full tree first, then trim back branches that don't improve validation performance enough, working from the leaves upward. This can sometimes find a better final tree than pre-pruning, since pre-pruning can stop a branch too early right before it *would have* led to a very informative split further down (a known weakness of purely greedy pre-pruning) — post-pruning avoids this by seeing the full picture before trimming.

**Interview point:** be ready to say "an unconstrained decision tree has essentially zero bias and very high variance — it will fit training data almost perfectly but generalize poorly. Every one of these hyperparameters is really a bias-variance dial: constraining the tree more (shallower depth, larger min_samples) increases bias but reduces variance."

---

## 5. Handling Different Feature Types

- **Continuous features:** the algorithm searches over possible threshold values (e.g., "age > 34.5?") — in practice, it sorts the feature's values and only needs to test thresholds between adjacent distinct values
- **Categorical features:** can split by testing subsets of categories (e.g., "city is in {Mumbai, Delhi}?") — though many practical implementations (like scikit-learn) require you to encode categoricals numerically first, since native categorical splitting is more implementation-dependent
- **No scaling needed:** since trees split based on the *relative ordering* of values within a feature, not their magnitude, feature scaling (standardization/normalization) has **zero effect** on how a tree splits — a specific, concrete fact interviewers like to check, especially right after covering KNN/Ridge/Lasso, which *do* need scaling. This contrast (tree-based vs. distance/gradient-based models) is one of the most repeated "which models need scaling" questions across the whole ML curriculum.

---

## 6. Handling Missing Values

Some tree implementations (like XGBoost) can handle missing values natively by learning a default direction to send missing values during training. Classic CART-style trees (like scikit-learn's default `DecisionTreeClassifier`) do **not** handle missing values natively — you still need to impute beforehand, same as any other model. Worth knowing this varies by implementation rather than assuming trees always "just handle" missing data.

---

## 7. Feature Importance

Decision trees can naturally rank which features mattered most, computed as the total **impurity reduction** contributed by each feature across all the splits that used it, weighted by how many samples passed through those splits.

**Caveat worth mentioning:** feature importance from a single tree can be unstable — a small change in the training data can shift which feature gets picked at a given split (especially among correlated features), so the exact importance ranking from one tree shouldn't be over-trusted. This instability is actually one of the motivations for Random Forest, which averages importance across many trees for a more stable estimate.

---

## 8. Decision Trees for Classification vs. Regression

| | Classification Tree | Regression Tree |
|---|---|---|
| Splitting criterion | Gini or Entropy | Variance reduction (MSE) |
| Leaf prediction | Majority class in that leaf | Mean of target values in that leaf |
| Output | Discrete class label | Continuous numeric value |

---

## 9. Strengths & Weaknesses

**Strengths:**
- Highly interpretable — you can literally draw the tree and trace the exact logic behind any prediction, which matters a lot in regulated domains (finance, healthcare) where "why did the model decide this?" needs a clear answer
- No feature scaling required
- Naturally handles non-linear relationships and feature interactions without manual feature engineering
- Handles both numerical and categorical data (implementation-dependent, as noted above)
- Fast to train and predict on reasonably sized data

**Weaknesses:**
- **High variance / prone to overfitting** — this is the single biggest weakness, and the direct motivation for ensemble methods (Random Forest, Gradient Boosting) that you'll study next
- **Instability:** a small change in the training data can produce a completely different tree structure (different splits chosen near the root cascade into very different trees) — this instability is exactly why averaging many trees (bagging) helps so much
- Can create biased trees if one class dominates the dataset (relevant to your class imbalance guide — a tree can just learn to always predict the majority class if not corrected)
- Greedy splitting means it's not guaranteed to find the globally optimal tree
- Can struggle to capture smooth linear relationships efficiently — approximates a straight-line relationship using a staircase of splits, which is less efficient than a model built to represent linearity directly

---

## 10. Decision Tree vs. Linear/Logistic Regression — A Common Comparison

| | Decision Tree | Linear/Logistic Regression |
|---|---|---|
| Assumes linear relationship? | No | Yes (in features, or log-odds for logistic) |
| Requires scaling? | No | Not essential for OLS, yes for Ridge/Lasso |
| Handles feature interactions automatically? | Yes | No — must manually add interaction terms |
| Interpretability | Very high (visual, rule-based) | High (coefficients), but less intuitive for non-technical audiences |
| Overfitting risk | High if unconstrained | Lower, especially with regularization |
| Handles non-linear data | Yes, naturally | No, unless you engineer polynomial/interaction features |

---

## Quick-Fire Prep Checklist

- [ ] Can you explain how a split is chosen at each node, step by step?
- [ ] Can you compute Gini impurity and Entropy by hand for a simple node?
- [ ] Can you explain why Gini is used more often than Entropy in practice (computational cost, not accuracy)?
- [ ] Can you name at least 4 hyperparameters that control overfitting, and explain the bias-variance effect of each?
- [ ] Can you explain the difference between pre-pruning and post-pruning, and why post-pruning can sometimes do better?
- [ ] Can you explain why trees don't need feature scaling, in terms of *how* splits are chosen?
- [ ] Can you explain why decision trees are considered high-variance models, and connect that to why Random Forest exists?

---

*Tip: "explain how a decision tree decides where to split" is a very common whiteboard-style question — practice walking through the Gini/Entropy calculation on a tiny made-up example (like the 6-and-4 example above) without hesitation, since being able to compute it live is a strong signal you understand the mechanism, not just the vocabulary.*
