# Probability & Statistics: Most Commonly Asked Data Science Interview Questions

**How to use this list**
- ⭐ = asked extremely often. Master these first.
- Each question has a short **hint** (key points, or the numeric answer for puzzles). Cover the hint, answer out loud in about 30-60 seconds, then check yourself.
- For puzzles, always **say your reasoning**, not just the number. Interviewers score the thinking.

---

## 1. Probability Fundamentals

1. ⭐ What's the difference between **independent** and **mutually exclusive** events?
   *Hint: Independent: P(A∩B) = P(A)P(B). Mutually exclusive: P(A∩B) = 0. Exclusive events with nonzero probabilities are actually dependent.*
2. ⭐ State **Bayes' theorem** and explain prior, likelihood, posterior.
   *Hint: P(A|B) = P(B|A)P(A)/P(B); P(B) comes from the law of total probability.*
3. What is the **law of total probability**? When do you use it?
4. What is **conditional independence**? Can two variables be dependent but conditionally independent?
5. ⭐ What is **expected value**? What is **linearity of expectation**, and does it require independence?
   *Hint: E[X+Y] = E[X]+E[Y] always, no independence needed.*
6. ⭐ When does **Var(X+Y) = Var(X) + Var(Y)**?
   *Hint: When X and Y are uncorrelated (e.g., independent). In general add 2Cov(X,Y).*
7. What is the difference between **covariance and correlation**?
8. Does **zero correlation imply independence**? Give a counterexample.
   *Hint: No. Y = X² with X symmetric around 0 has zero correlation but is fully dependent. The exception is jointly normal variables.*
9. What are **PDF, PMF, and CDF**? How are they related?
10. What is the **difference between probability and likelihood**?
11. What is the **Law of Large Numbers**, and how is it different from the CLT?
    *Hint: LLN: the sample mean converges to the true mean. CLT: the distribution of the sample mean becomes normal.*

---

## 2. Classic Probability Puzzles

12. ⭐ **Disease test:** prevalence 1%, sensitivity 99%, specificity 99%. A person tests positive. P(disease)?
    *Hint: 0.0099 / (0.0099 + 0.0099) = **50%**. The base rate dominates.*
13. ⭐ **Monty Hall:** should you switch?
    *Hint: Yes, switching wins with probability **2/3**. Your first pick was right with only 1/3, and the host's reveal doesn't change that.*
14. ⭐ **Two children:** (a) at least one is a boy, P(both boys)? (b) the older one is a boy, P(both boys)?
    *Hint: (a) **1/3**. (b) **1/2**. Bonus: "one is a boy born on a Tuesday" gives 13/27.*
15. ⭐ **Birthday problem:** how many people for a >50% chance two share a birthday?
    *Hint: **23** (≈50.7%). Compute 1 − P(all different).*
16. **Coin selection:** you pick one of two coins at random (one fair, one double-headed), flip it, and get heads. P(it's the double-headed coin)?
    *Hint: 0.5 / (0.5 + 0.25) = **2/3**.*
17. ⭐ **At least one:** P(at least one head in 3 flips)?
    *Hint: 1 − (1/2)³ = **7/8**. Use the complement for "at least one" problems.*
18. Probability of drawing **two aces** in a row from a deck without replacement?
    *Hint: (4/52)(3/51) = **1/221**.*
19. ⭐ **Expected number of rolls** of a fair die to get your first 6?
    *Hint: **6** (geometric, mean 1/p).*
20. **Expected number of coin flips** to get the first head? To get **HH**? To get **HT**?
    *Hint: **2, 6, 4**. HH is slower because a failure after the first H resets you completely.*
21. **Expected value of one die roll**? Of the max of two dice?
    *Hint: **3.5**; max of two dice = 161/36 ≈ **4.47**.*
22. You have a **biased coin** with unknown bias. How do you simulate a fair coin?
    *Hint: Von Neumann trick: flip twice; HT → heads, TH → tails, HH/TT → discard and repeat.*
23. **Sum of two dice** equals 7. What's the probability?
    *Hint: 6/36 = **1/6**, the most likely sum.*
24. A family has two children; one is a girl. Probability the other is a girl? Why do answers differ based on how the information was obtained?
25. **Expected number of tosses** until two consecutive heads, derive using states/recurrence.
26. **Stick-breaking / random points:** probability that three random points on a circle lie on the same semicircle?
    *Hint: **3/4**.*

---

## 3. Distributions

27. ⭐ State the **mean and variance** of Bernoulli, Binomial, Poisson, Geometric, Exponential, Uniform, Normal.
    *Hint: Binomial np, np(1−p); Poisson λ, λ; Geometric 1/p, (1−p)/p²; Exponential 1/λ, 1/λ²; Uniform(a,b) (a+b)/2, (b−a)²/12; Normal μ, σ².*
28. ⭐ When would you use **Binomial vs. Poisson**? When does Poisson approximate Binomial?
    *Hint: Binomial: fixed number of trials n. Poisson: events in a fixed interval at constant average rate. Approximation when n is large, p small, λ = np.*
29. ⭐ What is the **memoryless property**? Which distributions have it?
    *Hint: P(X > s+t | X > s) = P(X > t). Exponential (continuous) and geometric (discrete).*
30. How are the **Poisson and exponential** distributions related?
    *Hint: If events follow a Poisson process, the time between events is exponential.*
31. ⭐ Explain the **normal distribution**, the **empirical rule** (68-95-99.7), and **standardization (z-score)**.
32. Why is the normal distribution so common in practice?
    *Hint: CLT: sums/averages of many independent effects tend to be normal.*
33. What is a **log-normal** distribution? Give real examples (income, prices).
34. What is the **t-distribution**? How does it differ from the normal, and when do you use it?
35. What are the **chi-square** and **F** distributions used for?
36. What are **skewness and kurtosis**? What does a heavy tail mean in practice?
37. Which distribution would you use to model: number of customer arrivals per hour? time until next failure? number of conversions out of 1,000 visitors?
    *Hint: Poisson; exponential; binomial.*
38. What is the distribution of the **sum of two independent normals**?
    *Hint: Normal, with mean = sum of means, variance = sum of variances.*
39. What is the **Cauchy distribution**, and why is it a famous counterexample for the CLT/LLN?
    *Hint: It has no finite mean or variance, so the sample mean doesn't converge.*

---

## 4. Descriptive Statistics

40. ⭐ **Mean vs. median vs. mode:** when do you use each? How does skew affect them?
    *Hint: Right-skew: mean > median. Use median for skewed data/outliers.*
41. ⭐ Why does **sample variance divide by n − 1**?
    *Hint: Bessel's correction. The sample mean is fit to the same data, which underestimates the spread.*
42. ⭐ **Standard deviation vs. standard error**?
    *Hint: SD = spread of the data. SE = SD/√n = spread of the sample mean.*
43. How do you detect **outliers**? (z-score, IQR rule) What would you do with them?
44. What's the **IQR**, and why is it robust?
45. ⭐ **Correlation vs. causation**: give an example of a confounder.
46. **Pearson vs. Spearman** correlation: when to use which?
47. ⭐ What is **Simpson's paradox**? Give an example.
    *Hint: A trend in aggregate data reverses within subgroups, caused by unequal group sizes/confounding.*
48. What are **percentiles/quantiles**, and why use the median/percentiles for latency metrics?
49. How would you describe a dataset's distribution quickly (what plots and numbers)?
50. Your data's mean is 50 and median is 30. What does that tell you?

---

## 5. Sampling, CLT & Inference Foundations

51. ⭐ State the **Central Limit Theorem**. What are its conditions and why does it matter?
    *Hint: Sample means → normal as n grows, regardless of population shape (finite variance). It's the basis for CIs and tests.*
52. ⭐ Does the CLT say your **data** becomes normal as the sample grows?
    *Hint: No. It's about the distribution of the sample mean.*
53. Is **n ≥ 30** always enough? When is it not?
    *Hint: Heavily skewed or heavy-tailed data needs much larger n.*
54. ⭐ What is **sampling bias**? Name types (selection, survivorship, non-response).
55. Explain **stratified, cluster, and simple random sampling**. When would you use each?
56. ⭐ What is the **bootstrap**? When and why would you use it?
    *Hint: Resample with replacement to estimate the sampling distribution of a statistic when no closed-form formula is available.*
57. What is the **standard error of a proportion**?
    *Hint: √(p(1−p)/n).*
58. How does the standard error change if you **quadruple** the sample size?
    *Hint: Halves (SE ∝ 1/√n).*

---

## 6. Estimation & Confidence Intervals

59. ⭐ How do you **interpret a 95% confidence interval**?
    *Hint: If we repeated the procedure many times, 95% of intervals would contain the true parameter. NOT "95% probability the parameter is in this interval."*
60. ⭐ What affects the **width** of a CI?
    *Hint: Larger n → narrower; higher confidence → wider; higher variance → wider.*
61. ⭐ **How many samples** to estimate a proportion within ±3% at 95% confidence?
    *Hint: n = 1.96² × 0.25 / 0.03² ≈ **1,068** (using p = 0.5, the worst case).*
62. ⭐ What is **maximum likelihood estimation (MLE)**? Walk through it for a coin.
    *Hint: Choose the parameter that maximizes the probability of the observed data; for a coin, p̂ = heads/flips.*
63. What makes an estimator **unbiased**? **Consistent**? Give examples.
64. **MLE vs. MAP**: what's the difference?
    *Hint: MAP adds a prior (like regularization).*
65. ⭐ **Bayesian vs. frequentist** thinking: what's the practical difference?
66. **Confidence interval vs. credible interval**?
67. When do you use a **z-interval vs. a t-interval**?
68. What is the **bias-variance tradeoff** in estimation?

---

## 7. Hypothesis Testing

69. ⭐ Walk through the steps of a **hypothesis test**.
70. ⭐ What is a **p-value**? What is it *not*?
    *Hint: P(data this extreme | H₀ true). Not P(H₀ true), not the probability results are due to chance.*
71. ⭐ Explain **Type I and Type II errors** with a business example. What is **power**?
72. ⭐ How do you **increase power**?
    *Hint: More data, larger effect, lower noise, higher α (tradeoff).*
73. ⭐ Why do we say "**fail to reject** H₀" instead of "accept H₀"?
74. **One-tailed vs. two-tailed** tests: when is each appropriate?
75. ⭐ **Which test** would you use: (a) compare two group means, (b) before/after on the same users, (c) association between two categorical variables, (d) means across 3+ groups, (e) non-normal small samples?
    *Hint: (a) two-sample t-test, (b) paired t-test, (c) chi-square, (d) ANOVA, (e) Mann-Whitney/Wilcoxon.*
76. What are the **assumptions of a t-test**? What if they're violated?
77. ⭐ **Multiple testing problem**: why is it a problem, and how do you fix it?
    *Hint: Bonferroni (α/m), or Benjamini-Hochberg for false discovery rate. With 20 tests at α = 0.05, P(at least one false positive) ≈ 64%.*
78. What is **p-hacking**?
79. ⭐ **Statistical vs. practical significance**: can a tiny effect be significant?
80. You get **p = 0.049** in one test and **p = 0.051** in another. Are the conclusions really different?
81. What is the relationship between a **confidence interval and a hypothesis test**?
    *Hint: A 95% CI excluding the null value ↔ rejecting H₀ at α = 0.05 (two-sided).*
82. What's a **permutation test**? When is it useful?
83. How would you test if a **coin is fair** after 60 heads in 100 flips?
    *Hint: z = (0.6 − 0.5)/√(0.25/100) = 2, p ≈ 0.046 (two-sided). Borderline significant at 0.05.*
84. What is the **chi-square test** doing? What are its assumptions?
85. What is **ANOVA**, and what do you do after finding it significant? (post-hoc tests)

---

## 8. A/B Testing & Experimentation

86. ⭐ Walk me through how you would **design and analyze an A/B test**.
87. ⭐ How do you decide the **sample size**? What inputs are needed?
    *Hint: Baseline rate, minimum detectable effect, α, power. Rule of thumb for means: n per group ≈ 16σ²/Δ².*
88. ⭐ What is **peeking**, and why is it a problem? What are alternatives?
    *Hint: Repeated looks inflate Type I error. Fix: fixed horizon, or sequential tests/alpha spending.*
89. ⭐ What is **sample ratio mismatch (SRM)**, and how do you check for it?
    *Hint: Chi-square test of observed vs. expected group sizes.*
90. ⭐ What are **primary, secondary, and guardrail metrics**?
91. What is the **novelty effect**? How do you detect it?
92. What are **network effects/interference**, and how do you handle them? (cluster randomization, switchback tests)
93. **Randomization unit vs. analysis unit**: what goes wrong, and how does the **delta method** help for ratio metrics?
94. What is **CUPED/variance reduction**?
    *Hint: Use pre-experiment data as a covariate to reduce variance, so you need a smaller sample.*
95. The test shows **no significant result**. What do you conclude, and what do you do?
96. The overall result is positive, but one **segment got worse**. What do you do?
97. How would you run a test if you **can't randomize** users? (diff-in-differences, synthetic control, observational methods)
98. How long should you run a test? Why run at least full weekly cycles?
99. **Bayesian A/B testing**: what is it, and how does it differ from frequentist?

---

## 9. Regression & Modeling Statistics (Commonly Mixed In)

100. ⭐ **Assumptions of linear regression**, and how do you check each?
101. How do you interpret a **regression coefficient** and its **p-value**?
102. What does **R²** mean? Why use **adjusted R²**?
103. ⭐ What is **multicollinearity**, and how does it affect the model? (VIF)
104. What is **heteroscedasticity**, and why does it matter?
105. **Correlation vs. regression coefficient**: how are they related?
106. What's the difference between **inference and prediction** goals in modeling?

---

## 10. Applied / Scenario Questions

107. ⭐ A key metric **dropped 15% last week**. How do you figure out whether it's real and why?
108. How would you tell if two **averages differ meaningfully** when data is heavily skewed (e.g., revenue per user)?
109. A survey has **40% non-response**. How could this bias results, and what would you do?
110. You have **many metrics** in an experiment. How do you decide what counts as a win?
111. Your sample contains **duplicates/outliers**. How does that affect inference?
112. You flip a coin until you see a head, and your friend says the probability of tails next is "due." What's wrong?
    *Hint: Gambler's fallacy. Flips are independent.*
113. How would you estimate the **proportion of users affected by a bug** from a small sample, with uncertainty?
114. How do you estimate a quantity **without a formula** for its standard error? (bootstrap)
115. How would you explain a **p-value or confidence interval to a non-technical stakeholder**?

---

## Priority Study Order (If Time Is Short)

1. **Bayes + conditional probability** puzzles (Q2, 12-16) and expected value (Q5, 19-21)
2. **Distributions** cheat sheet and relationships (Q27-31)
3. **CLT, SD vs. SE, n−1** (Q41, 42, 51-53)
4. **CI and p-value interpretation, Type I/II, power** (Q59, 70-73)
5. **Choosing the right test, multiple testing** (Q75, 77)
6. **A/B testing design, sample size, peeking, SRM** (Q86-90)
7. **Simpson's paradox, correlation vs. causation, outliers** (Q45, 47)

---

*Tip: for each ⭐ question, write a **3-sentence answer** in your own words and practice saying it aloud. For puzzles, practice the structure: restate the problem → define the sample space/events → compute → sanity-check the number. If you can do this smoothly, you're ready for most probability and stats rounds.*
