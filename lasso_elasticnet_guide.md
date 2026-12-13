# Data Science Interview Study Guide: Lasso & ElasticNet

*(Builds directly on the Ridge guide — same cost function structure, different penalty term)*

---

## 1. Lasso Regression (L1 Regularization)

**Cost function:**

J(β) = Σ(yᵢ − ŷᵢ)² + λ Σ|βⱼ|

The only structural change from Ridge: the penalty is the **sum of absolute values** of coefficients (L1), instead of sum of squared coefficients (L2).

**The one fact that matters most in interviews:** Lasso can shrink coefficients **all the way to exactly zero**, effectively removing those features from the model entirely. Ridge shrinks coefficients close to zero but never exactly to zero. This single difference is the most commonly asked "what's the difference between Ridge and Lasso" answer — know it cold.

**Why L1 can zero out coefficients but L2 can't — the geometric intuition**

This is the deeper explanation interviewers love hearing, since it shows real understanding rather than memorized facts.

Picture the cost function as two parts: the OLS error term (which forms elliptical contours in coefficient space, centered at the OLS solution) and the penalty region (a constraint on how big the coefficients are allowed to be, in total).

- **Ridge's constraint region is a circle** (in 2D; a sphere/hypersphere in higher dimensions) — because it's based on squared values (β₁² + β₂² ≤ constant). A circle has no corners — when the elliptical error contours expand outward and touch this smooth, round boundary, they can touch it *anywhere* on the circle, and that point almost never lands exactly on an axis (where a coefficient would be exactly 0).
- **Lasso's constraint region is a diamond** (a square rotated 45°, in 2D) — because it's based on absolute values (|β₁| + |β₂| ≤ constant), which produces flat edges meeting at sharp corners. Diamonds have **corners that sit exactly on the axes**. Because of the geometry, the expanding error ellipse is disproportionately likely to first touch the diamond precisely at one of those corners — and a corner on an axis means one coefficient is exactly zero.

This geometric quirk (sharp corners on the constraint region vs. no corners) is *the* reason L1 induces sparsity and L2 doesn't. If you can sketch this on a whiteboard in an interview, it's a strong signal.

**Practical consequence: Lasso does automatic feature selection**

If you have 100 features and only 15 are actually useful, Lasso with a well-tuned λ can zero out the coefficients of the other 85 automatically — producing a simpler, more interpretable model. This is the headline practical use case to mention: **"I'd reach for Lasso specifically when I want the model itself to tell me which features matter."**

**When Lasso struggles:**
- With **highly correlated features**, Lasso tends to arbitrarily pick one of the correlated group and zero out the others — even if all of them were genuinely somewhat useful. This can make results unstable (small data changes can flip which correlated feature "wins"). Ridge, by contrast, spreads weight more evenly across correlated features rather than arbitrarily picking one — this is a key tradeoff to be ready to state.
- When the number of features (p) exceeds the number of observations (n), Lasso can select at most n features — a known theoretical limitation worth knowing exists, even if you won't need to derive it live.

**Same scaling requirement as Ridge:** since the penalty depends on coefficient magnitude, features must be standardized before applying Lasso, for the same reason as Ridge.

---

## 2. ElasticNet (L1 + L2 combined)

**Cost function:**

J(β) = Σ(yᵢ − ŷᵢ)² + λ₁ Σ|βⱼ| + λ₂ Σβⱼ²

Often reparameterized as:

J(β) = Σ(yᵢ − ŷᵢ)² + λ [ α Σ|βⱼ| + (1 − α) Σβⱼ² ]

where α (the "l1_ratio" in scikit-learn) controls the **mix** between L1 and L2:
- α = 1 → pure Lasso
- α = 0 → pure Ridge
- 0 < α < 1 → blend of both

**Why ElasticNet exists — the problem it specifically solves**

It's designed to get the best of both worlds and patch Lasso's weak spot with correlated features:
- From **Lasso**, it inherits the ability to zero out irrelevant coefficients (sparsity/feature selection)
- From **Ridge**, it inherits the tendency to handle correlated features more gracefully — rather than arbitrarily picking one correlated feature and zeroing the rest (Lasso's failure mode), ElasticNet's L2 component encourages correlated features to be **selected or shrunk together as a group**, giving more stable, less arbitrary results

**The concrete scenario to have ready for an interview:** "I have 200 features, many of which are correlated with each other (e.g., several highly correlated marketing spend channels), and I also suspect a good chunk of the 200 are irrelevant noise." Pure Lasso would arbitrarily zero out most of the correlated marketing channels and keep just one, somewhat unpredictably. Pure Ridge would keep all 200 with small shrunk coefficients but wouldn't tell you which ones are actually useless. **ElasticNet is the natural answer here** — it can zero out the genuinely irrelevant features while still keeping correlated-but-useful features together as a group rather than arbitrarily discarding most of them.

**Two hyperparameters to tune (not just one):** λ (overall regularization strength) and α (the L1/L2 mix ratio) — typically tuned together via cross-validation over a grid of both. This is more tuning overhead than Ridge or Lasso alone, worth mentioning as a practical cost of using ElasticNet.

---

## Full Comparison Table: OLS vs. Ridge vs. Lasso vs. ElasticNet

| | OLS | Ridge (L2) | Lasso (L1) | ElasticNet (L1+L2) |
|---|---|---|---|---|
| Penalty | None | Σβⱼ² | Σ\|βⱼ\| | α·Σ\|βⱼ\| + (1−α)·Σβⱼ² |
| Coefficients can hit exactly 0? | No | No | Yes | Yes |
| Handles correlated features | Poorly (unstable) | Well (shrinks together) | Poorly (picks one, arbitrarily) | Well (groups + selects) |
| Does feature selection? | No | No | Yes | Yes |
| Hyperparameters to tune | None | λ | λ | λ and α |
| Requires feature scaling | Not essential | Yes | Yes | Yes |
| Best use case | Baseline, few features, no multicollinearity | Many correlated features, want to keep all of them but stabilize | Want automatic feature selection, features are mostly independent | Many features, some correlated, some irrelevant — want both selection and stability |

---

## The Decision Framework (how to answer "which one would you use?")

A strong interview answer walks through this reasoning live, rather than just naming a choice:

1. **Start with OLS** if you have few features and no sign of multicollinearity or overfitting — no reason to add complexity you don't need.
2. **Multicollinearity present, but you believe most/all features are genuinely relevant?** → Ridge — stabilizes coefficients without discarding any feature.
3. **Suspect many features are irrelevant noise, and features are relatively independent?** → Lasso — get automatic feature selection.
4. **Both problems at once** — high-dimensional data, some correlated groups, some irrelevant features (a very common real-world situation, e.g., genomics data, marketing mix data with many overlapping channels) → **ElasticNet** — the safest general-purpose default when you're unsure, since it degrades gracefully toward Ridge or Lasso behavior depending on α.

**A line worth having ready:** "In practice, when I'm not sure which regularization is right, I'll just run ElasticNet with cross-validation over both λ and α — it subsumes Ridge and Lasso as special cases, so the CV process itself tells me which end of the spectrum the data actually wants."

---

## Quick-Fire Prep Checklist

- [ ] Can you state the one key difference between Ridge and Lasso (exact zero vs. never zero) instantly?
- [ ] Can you explain *why* L1 produces sparsity using the geometric (diamond vs. circle) intuition?
- [ ] Can you explain Lasso's weakness with correlated features, and how ElasticNet fixes it?
- [ ] Can you name ElasticNet's two hyperparameters and what each one controls?
- [ ] Can you walk through the OLS → Ridge → Lasso → ElasticNet decision tree out loud, unprompted?
- [ ] Can you explain why all three regularized methods require feature scaling?

---

*Tip: this cluster is often tested as a single unified question — "explain the difference between Ridge, Lasso, and ElasticNet" — rather than asked separately. Practice giving one continuous 60-90 second answer that covers the penalty differences, the sparsity intuition, and when you'd pick each, since that's almost always how it comes up live.*
