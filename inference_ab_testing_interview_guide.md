# Data Science Interview Study Guide: Inference & A/B Testing

---

## 1. Confidence Intervals (CI)

**Definition:** A range of values, computed from sample data, that's likely to contain the true population parameter.

**Formula (mean, large n or known σ):**

CI = x̄ ± z* · (σ/√n)

**Formula (mean, small n / unknown σ):** use t-distribution instead of z

CI = x̄ ± t* · (s/√n)

**The single most important thing to get right in interviews:**
A 95% CI does **NOT** mean "there's a 95% probability the true parameter is in this interval." The true parameter is fixed, not random. The correct interpretation: if you repeated the sampling process many times and built a CI each time, **95% of those intervals would contain the true parameter**. This distinction is asked constantly and most candidates get it wrong — memorize the correct phrasing.

**Other things to know:**
- Wider interval ↔ more confidence (99% CI is wider than 90% CI) — there's a direct tradeoff between confidence level and precision
- Larger sample size → narrower CI (this ties directly back to CLT: SE = σ/√n shrinks as n grows)
- z* for 95% ≈ 1.96, for 90% ≈ 1.645, for 99% ≈ 2.576 — good to have 1.96 memorized at minimum
- Use t-distribution when n < 30 or population σ is unknown (which is almost always in practice)

---

## 2. Hypothesis Testing

**The framework:**
1. State **null hypothesis (H₀)**: the default/no-effect assumption (e.g., "new design has no effect on conversion")
2. State **alternative hypothesis (H₁ or Hₐ)**: what you're trying to find evidence for
3. Choose a significance level (α), typically 0.05
4. Collect data, compute a test statistic
5. Compute a p-value (see below)
6. Compare p-value to α → reject or fail to reject H₀

**Critical framing point interviewers listen for:**
You never "accept" or "prove" H₀ — you only ever **fail to reject** it. Absence of evidence isn't evidence of absence. Saying "we accept the null" instead of "we fail to reject the null" is a common tell that someone doesn't fully understand the framework.

**One-tailed vs two-tailed tests:**
- Two-tailed: testing for any difference (≠) — most common default
- One-tailed: testing for a difference in a specific direction (> or <) — only used when you have strong prior reason to only care about one direction, and it must be decided *before* looking at the data (otherwise it's p-hacking)

**Common tests to know when to use:**
- **t-test:** comparing means (one-sample, two-sample independent, or paired) — use when comparing two groups' averages
- **Chi-square test:** categorical data / independence between categorical variables (e.g., "does device type affect conversion?")
- **ANOVA:** comparing means across 3+ groups
- **z-test:** comparing proportions, or means when population variance is known and n is large

---

## 3. P-values

**Definition:** The probability of observing data at least as extreme as what you got, **assuming the null hypothesis is true**.

**What it is NOT** (these are the classic interview traps — know all three cold):
- It's **not** the probability that H₀ is true
- It's **not** the probability that H₁ is true
- It's **not** the probability you'd get the same result if you repeated the experiment

**Correct way to say it out loud:**
"If there really were no effect, there's an X% chance of seeing a result this extreme (or more) just by random chance."

**Practical interview questions:**
- "What does p < 0.05 mean?" → if H₀ were true, there's less than a 5% chance of seeing data this extreme by random chance alone — so we reject H₀ at the 5% significance level
- "Is a smaller p-value 'more significant'?" → it indicates stronger evidence against H₀, but statistical significance ≠ practical/business significance. A tiny p-value with a trivially small effect size can still be practically meaningless, especially with huge sample sizes.
- "What's p-hacking?" → running many tests / peeking at data repeatedly / trying many metrics until something crosses p < 0.05 by chance. Be ready to discuss corrections like Bonferroni correction when running multiple comparisons.

---

## 4. Type I & Type II Errors

| | H₀ is actually True | H₀ is actually False |
|---|---|---|
| **Reject H₀** | Type I Error (False Positive) — probability = α | Correct decision (True Positive) |
| **Fail to reject H₀** | Correct decision (True Negative) | Type II Error (False Negative) — probability = β |

- **Type I error (α):** concluding there's an effect when there isn't one. Controlled directly by your significance level.
- **Type II error (β):** missing a real effect — failing to detect something that's actually there.
- **Power = 1 − β:** the probability of correctly detecting an effect when it's really there. Interviewers love asking "how do you increase power?" → increase sample size, increase effect size (or detect a larger true effect), increase α (tradeoff!), reduce variability in measurement.

**The core tradeoff to articulate clearly:**
Lowering α (being stricter, e.g., 0.01 instead of 0.05) reduces Type I errors but increases Type II errors, for a fixed sample size — you can't minimize both simultaneously without collecting more data. Be ready to give a real-world framing: e.g., in medical testing, a Type I error (false positive) might mean unnecessary treatment, while a Type II error (false negative) might mean missing a real disease — the "acceptable" tradeoff depends entirely on business/domain context.

---

## 5. A/B Testing

This is where interviewers check whether you can actually apply everything above to a real product scenario.

**Standard workflow to be able to walk through end-to-end:**
1. **Define the hypothesis and metric** — e.g., "changing button color increases click-through rate"
2. **Determine sample size beforehand** (power analysis) — based on baseline conversion rate, minimum detectable effect (MDE), desired power (commonly 80%), and α (commonly 0.05)
3. **Randomize users** into control (A) and treatment (B) groups
4. **Run the test for a predetermined duration** — don't stop early just because you see significance (this is p-hacking via "peeking")
5. **Analyze results** — typically a two-proportion z-test or t-test depending on the metric
6. **Check for statistical AND practical significance** before rolling out

**Interview questions to expect:**
- **"How do you decide on sample size?"** → power analysis using baseline rate, MDE, power, and α. Be ready to explain that smaller MDEs require much larger sample sizes.
- **"What if you peek at results early and stop the test?"** → inflates your Type I error rate — the more times you check, the more likely you are to see a "significant" result purely by chance. Solution: pre-register your sample size/duration, or use sequential testing methods designed for early stopping (e.g., alpha spending functions).
- **"What issues can arise in A/B tests?"**
  - **Novelty effect** — users react differently just because something is new, not because it's better; effect fades over time
  - **Sample ratio mismatch (SRM)** — if your randomization isn't actually 50/50, results are unreliable — always check this first
  - **Network effects / interference** — one user's treatment can affect another user's outcome (common in social platforms), violating independence assumptions
  - **Multiple testing problem** — testing many metrics increases false positive risk; correct with Bonferroni or similar
  - **Seasonality/day-of-week effects** — always run for full weekly cycles at minimum
- **"Test shows significance but the effect size is tiny — do you ship it?"** → good answer weighs practical significance, implementation/maintenance cost, and risk, not just the p-value.

---

## How These Topics Connect (the narrative interviewers want to hear)

CLT → lets us assume the sampling distribution of a mean/proportion is normal → this justifies constructing **confidence intervals** and running **hypothesis tests** → **p-values** quantify the evidence from that test → we weigh **Type I/II error tradeoffs** to choose a decision threshold → **A/B testing** is the applied, end-to-end version of this entire pipeline used to make real product decisions.

Being able to state this chain in one breath is often more impressive to interviewers than reciting any single formula.

---

## Quick-Fire Prep Checklist

- [ ] Can you correctly state what a 95% CI means (and what it does NOT mean)?
- [ ] Can you correctly define a p-value without saying "probability H₀ is true"?
- [ ] Can you explain Type I vs Type II error with a real-world example (not just the table)?
- [ ] Can you explain why peeking early at A/B test results is a problem?
- [ ] Can you walk through designing an A/B test end-to-end, including sample size reasoning?
- [ ] Can you distinguish statistical significance from practical/business significance?
- [ ] Can you name at least 3 things that can invalidate an A/B test (novelty effect, SRM, network effects, seasonality)?

---

*Tip: for this topic set especially, practice answering as if a PM just asked "can we trust this A/B test result?" — that's the real interview test, not the formulas.*
