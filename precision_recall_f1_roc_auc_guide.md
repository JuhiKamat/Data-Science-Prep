# Data Science Interview Study Guide: Confusion Matrix, Precision, Recall, F1, ROC & AUC

---

## 1. Confusion Matrix — The Foundation

For binary classification, every prediction falls into exactly one of four buckets:

| | Predicted: Positive | Predicted: Negative |
|---|---|---|
| **Actual: Positive** | True Positive (TP) | False Negative (FN) |
| **Actual: Negative** | False Positive (FP) | True Negative (TN) |

- **TP:** correctly predicted positive
- **TN:** correctly predicted negative
- **FP (Type I error):** predicted positive, actually negative — a "false alarm"
- **FN (Type II error):** predicted negative, actually positive — a "miss"

**Why this matters more than any single metric:** every metric below (accuracy, precision, recall, F1) is just a different formula computed from these same four numbers. A single summary number can hide *which kind* of mistake the model is making — always be ready to say "I'd look at the full confusion matrix first" before quoting any one metric.

---

## 2. Accuracy (and why it's often not enough)

Accuracy = (TP + TN) / (TP + TN + FP + FN)

Fine for balanced classes, but misleading on imbalanced data — a model predicting "no fraud" for every transaction in a 99%-legitimate dataset scores 99% accuracy while catching zero fraud. This is the standard opening point for why precision/recall exist.

---

## 3. Precision

**Precision = TP / (TP + FP)**

**In words:** *of everything the model flagged as positive, how much was actually positive?*

**Intuition:** precision answers "when the model raises an alarm, how trustworthy is that alarm?" A model with low precision cries wolf a lot — lots of false positives mixed in with the real ones.

**When precision matters most:** when the **cost of a false positive is high**.
- Spam detection: a false positive means a real, important email gets buried in spam — costly to the user. You'd want high precision so you don't wrongly flag legitimate emails.
- Flagging content for manual review: if each flagged item costs a human reviewer's time, you want most flags to be genuinely worth reviewing.

---

## 4. Recall (Sensitivity / True Positive Rate)

**Recall = TP / (TP + FN)**

**In words:** *of everything that was actually positive, how much did the model catch?*

**Intuition:** recall answers "how much of the real problem did I actually find?" A model with low recall is missing a lot of real positives — it's too conservative, letting things slip through.

**When recall matters most:** when the **cost of a false negative is high**.
- Disease screening: missing a real cancer case (false negative) can be far more costly than a false alarm that leads to a follow-up test. You'd prioritize recall.
- Fraud detection: missing real fraud (false negative) costs actual money; a false positive just means one extra manual review.

**The fundamental tradeoff:** precision and recall generally move in opposite directions as you adjust the classification threshold. Lower the threshold (flag more things as positive) → recall goes up (you catch more true positives) but precision goes down (you also catch more false positives). This tradeoff is the reason neither metric alone tells the whole story, and it's the reason threshold tuning exists as a lever.

---

## 5. F1-Score

**F1 = 2 × (Precision × Recall) / (Precision + Recall)**

This is the **harmonic mean** of precision and recall — not the simple average.

**Why harmonic mean specifically, not just (Precision + Recall)/2:**
The harmonic mean punishes extreme imbalance between the two much more heavily than a simple average would. Example: Precision = 1.0, Recall = 0.01.
- Simple average = (1.0 + 0.01)/2 = 0.505 — looks like a mediocre-but-okay model
- Harmonic mean (F1) = 2×(1.0×0.01)/(1.0+0.01) ≈ 0.0198 — correctly reflects that this model is actually terrible (it essentially never flags anything positive, even though on the rare occasion it does, it's always right)

The harmonic mean is dragged down heavily by whichever of the two numbers is smaller — so F1 can only be high if **both** precision and recall are reasonably high. This is exactly why F1 is used as a single balanced metric: it prevents a model from gaming the score by maximizing one at the total expense of the other.

**When to use F1 vs. precision/recall individually:** use F1 when you want one number balancing both concerns and don't have a strong reason to favor one over the other. Use precision or recall individually (or report both, unblended) when the business cost is clearly asymmetric (as in the cancer screening / spam examples above) — F1 can actually hide which of the two is the real weak point, so many interviewers expect you to say "I'd report precision and recall separately, and use F1 only as a summary, not the primary decision metric."

**F-beta score (worth knowing exists):** a generalization, Fβ = (1+β²)×(Precision×Recall) / (β²×Precision + Recall), where β > 1 weights recall more heavily, and β < 1 weights precision more heavily. F1 is just the special case β=1. Good to mention if asked "what if I care about recall twice as much as precision?"

---

## 6. Worked Example Tying It All Together

Medical test for a disease, tested on 1,000 patients, 50 actually have the disease (5% prevalence):

| | Predicted: Disease | Predicted: No Disease |
|---|---|---|
| **Actual: Disease (50)** | 40 (TP) | 10 (FN) |
| **Actual: No Disease (950)** | 90 (FP) | 860 (TN) |

- Accuracy = (40+860)/1000 = 90%
- Precision = 40/(40+90) = 40/130 ≈ **30.8%** — of everyone flagged as having the disease, only ~31% actually do (lots of false alarms)
- Recall = 40/(40+10) = 40/50 = **80%** — the test catches 80% of actual disease cases
- F1 = 2×(0.308×0.80)/(0.308+0.80) ≈ **44.5%**

**Interpreting this out loud (the kind of answer interviewers want):** "This test has decent recall — it catches most real cases, which matters a lot for a disease screening, since missing a sick patient is dangerous. But precision is low — most people it flags don't actually have the disease. In a screening context, that's often an acceptable tradeoff, since a low-precision flag typically leads to a cheap follow-up confirmatory test, whereas a false negative could mean a missed diagnosis with no second chance. I'd lean toward keeping recall high here even at the cost of precision, and I'd say so explicitly rather than just reporting F1 alone."

---

## 7. ROC Curve

A classifier typically outputs a **probability**, not a hard label — you choose a **threshold** (default 0.5) to convert that into a positive/negative prediction. The ROC curve shows how performance changes **across every possible threshold**, rather than committing to just one.

**Two axes:**
- **Y-axis: True Positive Rate (TPR) = Recall** = TP/(TP+FN)
- **X-axis: False Positive Rate (FPR)** = FP/(FP+TN) — of all actual negatives, how many did you wrongly flag?

**How the curve is built:** sweep the threshold from 1.0 down to 0.0. At threshold=1.0, nothing gets flagged positive (TPR=0, FPR=0 — bottom-left corner). At threshold=0.0, everything gets flagged positive (TPR=1, FPR=1 — top-right corner). Each intermediate threshold gives one (FPR, TPR) point; connecting them all traces the ROC curve.

**Reading the curve:**
- A curve that hugs the **top-left corner** (high TPR, low FPR, across most thresholds) indicates a strong classifier
- The **diagonal line** from (0,0) to (1,1) represents random guessing — any real model should sit above this line
- A curve below the diagonal is worse than random (though this usually just means the predicted probabilities should be flipped/inverted)

---

## 8. AUC (Area Under the ROC Curve)

**AUC** condenses the entire ROC curve into one number: the area underneath it.

- **AUC = 1.0** → perfect separation between classes at some threshold
- **AUC = 0.5** → no better than random guessing
- **AUC = 0.0** → perfectly wrong (inverted predictions — flip them and you'd get 1.0)

**The precise interpretation (a favorite thing to be asked to state exactly):** AUC equals the probability that, if you randomly pick one actual positive example and one actual negative example, the model assigns a **higher predicted probability to the positive one**. It's a measure of **ranking quality** — how well the model separates the two classes across the board — not a measure of calibration (a model can have great AUC while its actual probability outputs are poorly calibrated, e.g., always predicting 0.9 for positives and 0.1 for negatives would still get perfect AUC even if the true probabilities should be 0.6 and 0.4).

**Why AUC is threshold-independent — and why that's both a strength and a limitation:**
It's useful because it evaluates the model's discriminative power without committing to one specific operating point. But in a real deployment, you eventually *do* have to pick one threshold — so AUC is great for comparing models or tuning during development, but the final deployment decision still needs precision/recall/F1 at your chosen threshold.

---

## 9. Why ROC-AUC Gets Optimistic on Imbalanced Data (Mechanism)

Revisit the medical example above but imagine much more severe imbalance: 950 actual negatives (as before), but now imagine the model produces 90 false positives out of those 950.

FPR = 90/950 ≈ 9.5% — even though 90 is a meaningfully large *number* of false alarms, it's a small *fraction* because the negative class denominator (950) is so large. As the negative class grows even larger relative to the positive class, this effect intensifies — a model can generate a large absolute number of false positives while FPR barely moves, making the ROC curve look deceptively strong.

**This is the mechanical reason interviewers want you to know**, not just "ROC-AUC is bad for imbalanced data" as a memorized fact.

---

## 10. Precision-Recall (PR) Curve and PR-AUC — The Imbalance-Aware Alternative

Instead of FPR, the PR curve plots **Precision** (y-axis) against **Recall** (x-axis) as the threshold sweeps.

**Why it's more honest on imbalanced data:** Precision's denominator is (TP + FP) — literally just "everything predicted positive," a small number on an imbalanced problem, not diluted by the huge true-negative count the way FPR is. So if a model is actually generating a lot of false positives relative to true positives, precision will visibly drop — a PR curve can't hide that the way an ROC curve can.

**PR-AUC** is the area under this curve — higher is better, same idea as ROC-AUC, but specifically focused on performance for the positive/minority class.

**Rule of thumb for which to report:**
- Roughly balanced classes, or you care about both classes symmetrically → **ROC-AUC**
- Positive class is rare, and what matters most is "when I flag something, is it right, and did I catch the ones that matter" → **PR-AUC**

---

## Quick Comparison Table

| Metric | Formula | Best used when |
|---|---|---|
| Accuracy | (TP+TN)/Total | Classes are balanced |
| Precision | TP/(TP+FP) | False positives are costly |
| Recall | TP/(TP+FN) | False negatives are costly |
| F1 | 2·(P·R)/(P+R) | Want one balanced number, no strong asymmetric cost |
| ROC-AUC | Area under TPR vs. FPR | Balanced classes, or comparing models broadly |
| PR-AUC | Area under Precision vs. Recall | Imbalanced classes, positive class is rare |

---

## Quick-Fire Prep Checklist

- [ ] Can you draw the confusion matrix from memory and label all four cells correctly (including which is Type I vs Type II)?
- [ ] Can you compute precision, recall, and F1 by hand from a given confusion matrix?
- [ ] Can you explain why F1 uses harmonic mean rather than a simple average, with a concrete number example?
- [ ] Can you give one real-world example each where precision matters most and where recall matters most?
- [ ] Can you explain exactly what AUC = 0.8 means in terms of the "randomly pick one positive and one negative" interpretation?
- [ ] Can you explain the mechanical reason (not just the fact) that ROC-AUC looks optimistic on imbalanced data?
- [ ] Can you say when you'd report PR-AUC instead of ROC-AUC?

---

*Tip: this exact cluster (confusion matrix → precision/recall → F1 → ROC/AUC) is one of the single most common full-topic questions in ML interviews, often opened with "walk me through how you'd evaluate a classification model." Practice giving the whole chain as one continuous answer, ending with "...and the specific metric I'd prioritize depends on the cost of false positives vs. false negatives in this business context" — that closing line signals judgment, not just formula recall.*
