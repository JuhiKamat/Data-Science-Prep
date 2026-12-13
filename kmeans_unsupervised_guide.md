# Data Science Interview Study Guide: Unsupervised Learning & K-Means

*(This is your first fully unsupervised topic — worth explicitly noting the mental shift: everything you've studied so far had a target/label to predict. Here, there is none — the goal is to discover structure in the data itself.)*

---

## 1. What Makes Unsupervised Learning Different

**Supervised learning (everything covered so far):** you have features X and a target y, and the goal is to learn a function that maps X → y, evaluated against ground-truth labels.

**Unsupervised learning:** you only have features X — no target/label at all. The goal is to find hidden structure, patterns, or groupings in the data itself.

**Key implication for evaluation — worth stating explicitly, since it trips people up:** since there's no ground-truth label, you **can't use accuracy, precision, recall, or any label-based metric** to evaluate an unsupervised model. Evaluation instead relies on internal measures of how well-structured the discovered groups are (e.g., silhouette score, inertia — both covered below), or on external business judgment (do these clusters make intuitive sense to a domain expert?).

**Common unsupervised tasks:**
- **Clustering:** grouping similar data points together (K-means, hierarchical, DBSCAN)
- **Dimensionality reduction:** compressing features while preserving as much information as possible (PCA)
- **Anomaly detection:** identifying points that don't fit the general pattern (can be framed as clustering with outliers, or standalone methods like isolation forest)
- **Association rule learning:** finding relationships between variables (e.g., market basket analysis — "customers who buy X also buy Y")

---

## 2. K-Means — The Core Idea

K-means partitions data into **k clusters**, where each point belongs to whichever cluster has the nearest **centroid** (the mean position of all points currently in that cluster). The goal: minimize the total distance between points and their assigned cluster's centroid.

**Formal objective (worth having ready if asked to state it precisely):**

Minimize: Σ (over all clusters) Σ (over all points in that cluster) ‖xᵢ − μⱼ‖²

where μⱼ is the centroid of cluster j. This total is often called **inertia** or **within-cluster sum of squares (WCSS)** — K-means is directly trying to minimize this quantity.

---

## 3. The K-Means Algorithm, Step by Step

1. **Choose k** (the number of clusters) — decided upfront, before running the algorithm
2. **Initialize:** randomly place k centroids (or use a smarter method — see k-means++ below)
3. **Assignment step:** assign every data point to its nearest centroid (using Euclidean distance)
4. **Update step:** recompute each centroid as the mean of all points now assigned to it
5. **Repeat steps 3-4** until centroids stop moving meaningfully (convergence), or a maximum number of iterations is reached

**Interview point on convergence:** K-means is **guaranteed to converge** (the total inertia never increases at any step — it either decreases or stays the same), but it's only guaranteed to converge to a **local optimum**, not necessarily the global best clustering. This is directly why initialization matters so much (see below).

---

## 4. The Initialization Problem, and k-means++

**Why random initialization is risky:** since K-means only guarantees a local optimum, a poor random starting placement of centroids can lead to a genuinely bad final clustering — e.g., two centroids might randomly start very close together and end up splitting what should be one natural cluster into two, while a different natural cluster gets no centroid nearby at all.

**Standard practice — run multiple times:** because of this sensitivity, K-means is typically run several times with different random initializations, and the run with the lowest final inertia is kept (this is scikit-learn's default behavior via the `n_init` parameter).

**k-means++ (the actual default initialization method in most implementations):** instead of placing all k centroids uniformly at random, it places them **smartly and sequentially** — the first centroid is chosen randomly, but each subsequent centroid is chosen with probability proportional to its squared distance from the nearest already-chosen centroid. This means points far from existing centroids are more likely to be picked as the next centroid, spreading initial centroids out across the data rather than risking several landing close together. This significantly reduces (though doesn't eliminate) the risk of a bad local optimum, and is why it's the standard default rather than pure random initialization.

---

## 5. Choosing K — The Most Commonly Asked K-Means Interview Question

Unlike KNN (where k means "how many neighbors"), here k means "how many groups to partition into" — and there's no target variable to cross-validate against, so choosing k requires different tools entirely.

**The Elbow Method:**
1. Run K-means for a range of k values (e.g., k=1 through k=10)
2. Plot k (x-axis) against inertia/WCSS (y-axis)
3. Inertia always decreases as k increases (more clusters can only fit the data more tightly — at the extreme, k=n gives zero inertia, one cluster per point), so you're not looking for a minimum — you're looking for the **"elbow"**: the point where the rate of inertia decrease sharply slows down, forming a bend in the curve
4. Pick k at that elbow point — beyond it, adding more clusters gives diminishing returns for the added complexity

**Weakness of the elbow method, worth naming:** the "elbow" isn't always visually obvious — real data often produces a smooth curve without a sharp bend, making the choice somewhat subjective. This is exactly why silhouette score is often used alongside it, or instead of it.

**Silhouette Score — a more rigorous alternative:**

For each point, silhouette score = (b − a) / max(a, b)

where:
- a = average distance from this point to other points **within its own cluster** (cohesion — how tightly it fits its assigned cluster)
- b = average distance from this point to points in the **nearest other cluster** (separation — how far it is from the next-closest alternative cluster)

- Score close to **+1**: point is well-matched to its own cluster, far from neighboring clusters — good clustering
- Score close to **0**: point sits right on the boundary between two clusters — ambiguous
- Score close to **−1**: point is likely in the wrong cluster (closer to a different cluster than its own)

Average the silhouette score across all points for a given k, and pick the k that **maximizes** this average — unlike inertia, silhouette score doesn't automatically favor larger k, since it directly measures both cohesion and separation together, making it a more principled metric to directly compare across different k values than the visually-subjective elbow method.

**Interview point:** be ready to say you'd use both — elbow method as a fast first pass, silhouette score as a more rigorous confirmation, especially when the elbow isn't visually clear-cut.

---

## 6. K-Means Assumptions and Limitations

**Assumes roughly spherical, similar-sized clusters:** K-means implicitly assumes clusters are roughly round (isotropic) and of similar size/density, because it assigns points based purely on distance to a single centroid. This causes real problems on data with:
- **Non-spherical/elongated clusters:** K-means will incorrectly split or merge clusters that aren't roughly circular in shape
- **Clusters of very different sizes or densities:** a small, dense cluster near a large, sparse cluster can get its points wrongly absorbed into the larger cluster's centroid pull

**Sensitive to outliers:** since centroids are computed as a **mean**, a single extreme outlier can meaningfully drag a centroid away from where the "true" cluster center should be — the same mean-sensitivity issue that comes up with the mean vs. median discussion from your very first study guide today. (K-medoids, a lesser-known variant, uses actual data points as cluster centers instead of computed means, making it more robust to outliers — worth mentioning as a known alternative if pushed.)

**Requires specifying k upfront:** unlike hierarchical clustering or DBSCAN, you must decide the number of clusters before running the algorithm — a real practical limitation when you genuinely don't know how many natural groups exist in the data.

**Requires feature scaling:** same reasoning as KNN and SVM — since cluster assignment is based on Euclidean distance, unscaled features with larger numeric ranges will dominate the distance calculation and distort clustering results, regardless of whether that feature is actually more meaningful.

---

## 7. Brief Contrast with Other Clustering Methods (in case asked to compare)

| | K-Means | Hierarchical | DBSCAN |
|---|---|---|---|
| Must specify k upfront? | Yes | No (choose by cutting the dendrogram) | No |
| Cluster shape assumption | Roughly spherical | Flexible (depends on linkage method) | Arbitrary shape |
| Handles outliers? | Poorly (mean-based, sensitive) | Somewhat | Well (naturally labels outliers as noise) |
| Scalability | Good on large datasets | Poor on large datasets (computationally expensive) | Moderate |
| Output | Flat partition into k clusters | A dendrogram (hierarchy of nested clusters) | Flat partition, plus a "noise" label for outliers |

**A quick line on hierarchical clustering, since it's likely to come up as a follow-up:** builds a tree (dendrogram) by either progressively merging the closest pairs of points/clusters (agglomerative, bottom-up — the more common approach) or progressively splitting one big cluster (divisive, top-down). The advantage: you don't have to decide k upfront — you can "cut" the dendrogram at any height afterward to get however many clusters you want, and the dendrogram itself visually shows how clusters relate to each other at different levels of granularity.

**A quick line on DBSCAN, since it directly addresses K-means' weaknesses:** groups points based on **density** (points with many nearby neighbors form a cluster; points in low-density regions are labeled as noise/outliers) rather than distance-to-centroid — this lets it find arbitrarily shaped clusters and naturally handle outliers, without needing k specified upfront. Its own weakness: it struggles when clusters have meaningfully different densities from each other, and it requires tuning two of its own hyperparameters (epsilon — the neighborhood radius, and min_samples — points needed to form a dense region).

---

## 8. Worked Example — Customer Segmentation

**Scenario:** segment 1,000 customers by two features: **annual spend** and **purchase frequency**.

1. **Scale the features first** — annual spend might range $0-$50,000, purchase frequency might range 0-100 — without scaling, spend would completely dominate the distance calculation
2. **Run the elbow method** across k=2 to k=8 — suppose inertia drops sharply from k=2 to k=4, then flattens out noticeably from k=4 onward → elbow suggests **k=4**
3. **Confirm with silhouette score** — compute average silhouette score for k=3, 4, 5 → suppose k=4 does in fact give the highest average score, confirming the elbow method's suggestion
4. **Run final K-means with k=4**, examine the resulting centroids: e.g., Cluster 1 = "high spend, high frequency" (VIP customers), Cluster 2 = "high spend, low frequency" (occasional big spenders), Cluster 3 = "low spend, high frequency" (frequent small purchasers), Cluster 4 = "low spend, low frequency" (at-risk/inactive customers)
5. **Business translation:** these four groups could drive different marketing strategies — retention offers for Cluster 4, loyalty rewards for Cluster 1, etc. — this final "translate clusters into business meaning" step is exactly what interviewers want to see you do, since choosing k and running the algorithm is only half the task; interpreting what the clusters actually represent is the other half.

---

## Quick-Fire Prep Checklist

- [ ] Can you explain why you can't use accuracy/precision/recall to evaluate an unsupervised model?
- [ ] Can you walk through the K-means algorithm step by step (assign → update → repeat)?
- [ ] Can you explain why K-means only guarantees a local optimum, and how k-means++ helps address this?
- [ ] Can you explain the elbow method, including why inertia always decreases with k (so you're looking for a bend, not a minimum)?
- [ ] Can you explain the silhouette score formula in plain English (cohesion vs. separation)?
- [ ] Can you name at least 2 limitations of K-means (cluster shape assumption, outlier sensitivity, need to specify k upfront)?
- [ ] Can you contrast K-means with hierarchical clustering and DBSCAN, and say when you'd pick each?
- [ ] Can you explain why K-means requires feature scaling, using the same distance-based reasoning as KNN/SVM?

---

*Tip: "how would you choose k" and "what are the limitations of K-means" are asked almost every single time this topic comes up — make sure you can name the elbow method AND silhouette score together (not just one), and can name at least the spherical-cluster-shape assumption as K-means' core weakness, since that's what naturally sets up the "so when would you use DBSCAN instead?" follow-up.*
