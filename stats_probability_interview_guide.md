# Data Science Interview Study Guide: Probability & Statistics Fundamentals

---

## 1. Probability

**Core definitions to have cold:**
- **Sample space (S):** all possible outcomes
- **Event:** a subset of the sample space
- **P(A) = favorable outcomes / total outcomes** (for equally likely outcomes)
- **Independence:** P(A ∩ B) = P(A) · P(B)
- **Mutually exclusive:** P(A ∩ B) = 0, so P(A ∪ B) = P(A) + P(B)
- **General union rule:** P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
- **Conditional probability:** P(A | B) = P(A ∩ B) / P(B)

**Interview traps:**
- Independence ≠ mutually exclusive. Mutually exclusive events are actually *maximally dependent* — if A happens, P(B) drops to 0.
- Be ready to compute expected value: E[X] = Σ x·P(x). Know E[X+Y] = E[X]+E[Y] always holds (even if dependent), but Var(X+Y) = Var(X)+Var(Y) only if independent (or uncorrelated).
- Classic problem types to practice: birthday problem, Monty Hall, dice/card probability, "at least one" problems (use complement: 1 − P(none)).

---

## 2. Bayes' Theorem

**Formula:**

P(A | B) = [P(B | A) · P(A)] / P(B)

where P(B) = P(B|A)P(A) + P(B|¬A)P(¬A) (law of total probability)

**Vocabulary:**
- P(A) = **prior**
- P(B|A) = **likelihood**
- P(A|B) = **posterior**
- P(B) = **evidence / normalizing constant**

**Why interviewers love this:** the classic "disease testing" question — a test is 99% accurate, disease prevalence is 1%, you test positive, what's P(disease)? The answer is usually much lower than people's gut instinct (often ~9-15%), because the low base rate dominates. **Always know why**: false positives from the huge healthy population outnumber true positives from the tiny sick population.

**Practice this pattern:**
1. Write down prior, sensitivity (true positive rate), specificity (true negative rate)
2. Compute P(positive) = P(pos|sick)·P(sick) + P(pos|healthy)·P(healthy)
3. Plug into Bayes

**Applied ML angle:** Naive Bayes classifiers, A/B test interpretation, spam filters — be ready to connect Bayes to a real modeling scenario, not just the disease example.

---

## 3. Mean vs Median

| | Mean | Median |
|---|---|---|
| Definition | Sum / count | Middle value when sorted |
| Sensitive to outliers? | Yes | No (robust) |
| Best for | Symmetric distributions | Skewed distributions |

**Interview questions to expect:**
- "When would you use median over mean?" → skewed data (income, house prices, latency/response times) where a few extreme values would distort the mean.
- "How does skew affect mean vs median?"
  - Right-skewed (long tail right, e.g., income): mean > median
  - Left-skewed (long tail left): mean < median
  - Symmetric: mean = median
- Know the **mode** too — most frequent value, useful for categorical data, can have multiple modes (bimodal/multimodal).

---

## 4. Variance

**Formula (population):**

Var(X) = σ² = E[(X − μ)²] = E[X²] − (E[X])²

**Formula (sample, unbiased):**

s² = Σ(xᵢ − x̄)² / (n − 1)

**Key interview point — why n−1?**
Using n−1 (Bessel's correction) corrects for the bias introduced because you're using the *sample mean* (estimated from the same data) instead of the true population mean. Sample mean is always closer to the sample points than the true mean would be, so using n underestimates variance. This is a **very common interview question** — be ready to explain it in words, not just cite the formula.

**Other properties to know:**
- Var(aX + b) = a²Var(X) — adding a constant doesn't change spread, scaling does
- Var(X + Y) = Var(X) + Var(Y) + 2Cov(X,Y)
- Variance is in squared units of the original data (this motivates standard deviation)

---

## 5. Standard Deviation

**Formula:** σ = √Var(X)

**Why it exists:** brings the measure of spread back into the original units (variance is squared units — e.g., dollars² — which isn't interpretable).

**Interview points:**
- Empirical rule (normal distributions): ~68% of data within 1σ, ~95% within 2σ, ~99.7% within 3σ — memorize this cold, it comes up constantly.
- Standard deviation vs standard error: SD measures spread of the *data*; **standard error** measures spread of a *sample statistic* (like the sample mean) and equals σ/√n. This distinction trips people up — expect it to be probed.
- Coefficient of variation (σ/μ) — used to compare variability across datasets with different units/scales.

---

## 6. Normal Distribution

**Key facts:**
- Defined by two parameters: mean (μ) and standard deviation (σ)
- Symmetric, bell-shaped, mean = median = mode
- PDF: f(x) = (1/(σ√(2π))) · e^(−(x−μ)²/(2σ²)) — good to recognize, rarely need to derive from memory
- **Standard normal (Z-distribution):** μ=0, σ=1. Z = (X − μ)/σ — you should be able to standardize any normal variable instantly.
- Skewness = 0, kurtosis = 3 (or "excess kurtosis" = 0)

**Why it matters so much in DS:**
- Many statistical tests (t-tests, ANOVA, linear regression residual assumptions) assume normality
- Z-scores are used for outlier detection (commonly |Z| > 3)
- Confidence intervals and hypothesis testing lean on normal/t-distributions

**Common interview questions:**
- "How do you check if data is normally distributed?" → Q-Q plots, histograms, Shapiro-Wilk test, skewness/kurtosis checks
- "What's the difference between normal and t-distribution?" → t-distribution has fatter tails, used for small samples / unknown population variance; converges to normal as n grows
- Explain empirical rule (see above) in the context of a normal curve

---

## 7. Central Limit Theorem (CLT)

**Statement:** Given a population with mean μ and finite variance σ², the sampling distribution of the sample mean approaches a normal distribution as sample size n increases, **regardless of the population's original distribution shape**.

Formally: X̄ ~ N(μ, σ²/n) approximately, for large n.

**Why interviewers ask about this constantly:**
It's the theoretical justification for almost all classical inferential statistics — confidence intervals, hypothesis tests, A/B testing — because it lets you assume normality of a sample mean even when the underlying data (e.g., purchase amounts, wait times) is skewed or weird.

**Must-know details:**
- "How large does n need to be?" → rule of thumb is n ≥ 30, but more skewed populations need larger n to reach normality
- CLT applies to the **sampling distribution of the mean**, not to the individual data points themselves — a very common point of confusion. The original data can stay skewed forever; it's the *distribution of repeated sample means* that becomes normal.
- Standard error of the mean = σ/√n — as n increases, the sampling distribution narrows (more precise estimate of μ)
- Connects directly to why larger samples give tighter confidence intervals and more reliable A/B test results

**Good interview answer structure:**
1. State the definition (population → sample means → normal)
2. Emphasize it holds regardless of original distribution shape
3. Explain why it matters practically (enables inference/testing)
4. Mention the n≥30 rule of thumb and that skew requires larger n

---

## Quick-Fire Prep Checklist

- [ ] Can you explain Bayes' theorem and solve a disease-test-style problem end to end?
- [ ] Can you explain why sample variance uses n−1?
- [ ] Can you state the empirical rule (68-95-99.7) without hesitation?
- [ ] Can you distinguish standard deviation from standard error?
- [ ] Can you explain CLT in plain English to a non-technical person?
- [ ] Can you explain when mean is misleading and median is better, with a real example?
- [ ] Can you connect these concepts to A/B testing or a modeling scenario (this is what separates "textbook answer" from "hire")?

---

*Tip: interviewers often care less about formula recitation and more about whether you can explain intuition in plain English and connect it to a real business/data scenario. For each topic above, practice a 30-second verbal explanation as if to a non-technical stakeholder.*
