# Data Science Interview Study Guide: Logistic Regression

---

## 1. Why Not Just Use Linear Regression for Classification?

Say you're predicting whether a customer will churn (0 = no, 1 = yes) from their monthly spend. If you fit a straight line (linear regression) to 0/1 outcomes:

- The line can predict values like −0.3 or 1.8 — nonsensical for something that should be a probability between 0 and 1
- The relationship between a feature and the probability of an outcome is rarely a straight line — it tends to flatten out near 0 and 1 (someone with an extremely high or extremely low spend is very confidently churning or not; small changes in spend matter more in the "uncertain middle")

Logistic regression fixes this by modeling **probability**, and squashing the output into the [0, 1] range using the **sigmoid function**.

---

## 2. The Sigmoid Function

σ(z) = 1 / (1 + e^(−z))

where z = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ (the same linear combination as linear regression)

**What the sigmoid does:**
- z → +∞ → σ(z) → 1
- z → −∞ → σ(z) → 0
- z = 0 → σ(z) = 0.5
- Produces an S-shaped curve — steep in the middle, flat at the extremes, always bounded in [0,1]

So logistic regression is: **compute a linear combination of features (same as linear regression), then pass it through the sigmoid to convert that into a probability.**

**Decision rule:** if σ(z) ≥ 0.5, predict class 1; otherwise predict class 0. (0.5 is the default threshold — as covered before, this can be tuned based on the precision/recall tradeoff that matters for the business problem.)

---

## 3. Odds and Log-Odds (Logit) — Why It's Called "Logistic"

This is a favorite thing for interviewers to probe, since it explains *why* the model is built this way, not just *what* it does.

**Odds** = P(event) / P(not event) = p / (1−p)

If p = 0.8, odds = 0.8/0.2 = 4 — "4 to 1 in favor."

Rearranging the sigmoid equation algebraically, it turns out:

**log(p / (1−p)) = β₀ + β₁x₁ + ... + βₙxₙ**

In words: logistic regression assumes the **log-odds** (also called the **logit**) of the outcome is a *linear* function of the features — even though the *probability* itself is not linear in the features (that S-curve). This is the actual mathematical trick: you can't linearly model probability directly (it's bounded and S-shaped), but you *can* linearly model the log-odds (which is unbounded, from −∞ to +∞), and the sigmoid is just the function that converts log-odds back into a probability.

**Interpreting coefficients — the interview-standard explanation:**
- βⱼ is the change in **log-odds** of the outcome per one-unit increase in xⱼ, holding other features constant
- e^βⱼ is the **odds ratio** — how much the odds multiply by per one-unit increase in xⱼ
  - e^βⱼ = 1 → no effect
  - e^βⱼ > 1 → increases odds of the outcome
  - e^βⱼ < 1 → decreases odds of the outcome
- Example: if βⱼ = 0.7 for "number of support tickets," then e^0.7 ≈ 2.0 → each additional support ticket roughly **doubles the odds** of churn, holding everything else constant

---

## 4. Cost Function — Why Not Squared Error?

If you tried to use the same squared-error cost function from linear regression here, plugging the sigmoid into it creates a **non-convex** cost surface — full of local minima, so gradient descent could get stuck and never find the true best fit.

Instead, logistic regression uses **log loss** (also called **binary cross-entropy**):

J(β) = −(1/n) Σ [ yᵢ log(ŷᵢ) + (1−yᵢ) log(1−ŷᵢ) ]

where yᵢ is the true label (0 or 1) and ŷᵢ is the predicted probability.

**Why this specific form — the intuition:**
- If the true label yᵢ = 1: the cost reduces to just −log(ŷᵢ). If the model predicted ŷᵢ close to 1 (confident and correct), −log(ŷᵢ) ≈ 0 — almost no penalty. If the model predicted ŷᵢ close to 0 (confident and *wrong*), −log(ŷᵢ) → a very large number — heavily penalized.
- If the true label yᵢ = 0: symmetric logic applies to the −log(1−ŷᵢ) term.
- **The key behavior to state out loud:** log loss punishes **confident wrong predictions** far more harshly than uncertain wrong predictions. A model that says "99% churn" for someone who doesn't churn gets penalized much more than a model that hedges at "55% churn" and is also wrong. This pushes the model toward well-calibrated probabilities, not just correct hard labels.
- This cost function is convex when combined with the sigmoid, so gradient descent reliably converges to a global minimum — this is the actual mathematical reason log loss is used instead of squared error here.

---

## 5. Assumptions of Logistic Regression

- **Linearity in the logit:** the log-odds are a linear function of the features (not the probability itself — a common point of confusion)
- **Independence of observations**
- **Little to no multicollinearity** among features (same issue as linear regression — unstable, hard-to-interpret coefficients)
- **Large sample size** — logistic regression's coefficient estimates rely on maximum likelihood estimation, which needs enough data (especially enough examples of the minority class) to be reliable
- No assumption of normally distributed residuals or homoscedasticity (unlike linear regression) — a good contrast point to mention if asked "how do the assumptions differ from linear regression?"

---

## 6. Worked Example

**Scenario:** predicting whether a customer churns based on **monthly spend ($)** and **number of support tickets** filed.

Suppose the fitted model gives:

log(p/(1−p)) = −3 + 0.5×(support_tickets) − 0.02×(monthly_spend)

**Reading the coefficients:**
- β_tickets = 0.5 → e^0.5 ≈ 1.65 → each additional support ticket multiplies the odds of churn by ~1.65 (a 65% increase in odds), holding spend constant
- β_spend = −0.02 → e^(−0.02) ≈ 0.98 → each additional dollar of monthly spend multiplies the odds of churn by ~0.98 (a slight decrease), holding tickets constant — makes sense, higher-spending customers churn a bit less

**Predicting for a specific customer:** 3 support tickets, $50 monthly spend.

z = −3 + 0.5(3) − 0.02(50) = −3 + 1.5 − 1.0 = −2.5

p = σ(−2.5) = 1 / (1 + e^2.5) = 1 / (1 + 12.18) ≈ **0.076**

So this customer has roughly a **7.6% predicted probability of churning**. Since that's below the default 0.5 threshold, the model would classify them as "will not churn."

**Now a high-risk customer:** 8 support tickets, $20 monthly spend.

z = −3 + 0.5(8) − 0.02(20) = −3 + 4 − 0.4 = 0.6

p = σ(0.6) = 1 / (1 + e^(−0.6)) = 1 / (1 + 0.549) ≈ **0.65**

This customer is predicted at 65% churn probability → classified as "will churn" (above the 0.5 threshold).

**Why this example is good to have ready:** it shows you can (1) interpret coefficients as odds ratios in plain English, (2) actually compute z and pass it through the sigmoid by hand, and (3) connect the output back to a threshold-based decision — the full mechanical pipeline in one example.

---

## 7. Multiclass Logistic Regression (brief, in case asked)

- **One-vs-Rest (OvR):** train one binary classifier per class ("class A vs. everything else," "class B vs. everything else," etc.), then pick the class with the highest predicted probability
- **Softmax regression (multinomial logistic regression):** a direct generalization — instead of sigmoid, uses the softmax function to output a probability distribution across all classes simultaneously, trained with categorical cross-entropy loss

---

## 8. Logistic Regression vs. Linear Regression — Quick Contrast Table

| | Linear Regression | Logistic Regression |
|---|---|---|
| Predicts | Continuous value | Probability → class label |
| Output range | Unbounded | [0, 1] |
| Cost function | Sum of squared errors | Log loss (binary cross-entropy) |
| Link function | None (identity) | Sigmoid (logit link) |
| Coefficient interpretation | Change in y per unit x | Change in log-odds per unit x |
| Assumes normal residuals? | Yes | No |

---

## Quick-Fire Prep Checklist

- [ ] Can you write the sigmoid function and explain what it does at z=0, z→∞, z→−∞?
- [ ] Can you explain why log-odds (not probability directly) is modeled as linear in the features?
- [ ] Can you convert a coefficient into an odds ratio and explain it in plain English (e.g., "doubles the odds")?
- [ ] Can you explain why log loss is used instead of squared error, in terms of both convexity and penalizing confident wrong predictions?
- [ ] Can you compute a prediction by hand: linear combination → sigmoid → probability → thresholded class?
- [ ] Can you name how logistic regression's assumptions differ from linear regression's?

---

*Tip: "explain logistic regression from scratch" is an extremely common interview prompt — practice narrating the full chain out loud: linear combination of features → why we can't use that directly as a probability → sigmoid squashes it to [0,1] → log-odds is what's actually linear → log loss as the cost function → gradient descent to fit it. That's the complete story in about 60 seconds.*
