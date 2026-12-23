# K-Means Clustering from Scratch

Course assignment: cluster synthetic 2-D points with K-Means implemented from scratch, choose the right number of clusters, and show what the algorithm does.

Everything runs from one notebook, `kmeans_demo.ipynb`. It only needs **NumPy** and **Matplotlib**; scikit-learn is used at the end as an optional cross-check.

## Result

240 points generated from 4 Gaussian blobs, `k = 4`:

| Metric | Value |
| --- | --- |
| Inertia (within-cluster SSE) | **428.96** |
| Mean silhouette score | **0.706** |
| Adjusted Rand index vs ground truth | **1.000** |
| Lloyd iterations to converge | 3 |
| Points per cluster | 60 / 60 / 60 / 60 |

The clustering recovers the generating partition exactly: every point is assigned to the blob it came from, and the learned centroids sit at the centre of each blob. Running scikit-learn's `KMeans` on the same data gives the same inertia (428.96), the same silhouette (0.706) and an identical partition (ARI 1.000), so the from-scratch implementation is numerically equivalent.

## Files

| File | What it is |
| --- | --- |
| `kmeans_demo.ipynb` | The complete code, executed, with the plots and printed results inline |
| `01_points_before_after.png` | The 240 points before clustering (true blobs) and after clustering (learned clusters + centroids) |
| `02_centroid_path.png` | The path of every centroid through Lloyd's iterations, random seeding vs k-means++ |
| `03_k_selection.png` | Elbow curve and silhouette score for `k = 2 … 8` |

## How to run

```bash
pip install numpy matplotlib      # scikit-learn is optional, only for the cross-check

jupyter notebook kmeans_demo.ipynb          # open and run all cells
# or, without opening it:
jupyter nbconvert --to notebook --execute --inplace kmeans_demo.ipynb
```

The notebook is self-contained: data generation, the `KMeans` class, the silhouette score and the adjusted Rand index are all defined inside it. Running it regenerates the three images next to the notebook.

## The data

`make_blobs()` draws four blobs of 60 points each from isotropic Gaussians (`cluster_std = 0.9496`, centres drawn uniformly in a 20×20 box, seed 1370), then shuffles the rows. Because the data is generated, the true label of every point is known, which is what makes it possible to score the clustering instead of only looking at it.

![Points before and after clustering](01_points_before_after.png)

## The algorithm

K-Means minimises the within-cluster sum of squared distances:

```
J = Σ_i Σ_{x ∈ C_i} || x − μ_i ||² ,   μ_i = mean of the points in C_i
```

with Lloyd's algorithm:

1. **Assign** every point to its nearest centroid (squared Euclidean distance).
2. **Update** every centroid to the mean of the points assigned to it.
3. **Repeat** until the centroids stop moving (squared shift ≤ `tol`) or `max_iter` is reached.

Two details make it reliable:

* **k-means++ seeding.** The first centroid is a random point; each next one is sampled with probability proportional to its squared distance from the closest centroid chosen so far (greedy variant: `2 + ln k` candidates per step, keep the best). This puts the initial centroids in different blobs instead of stacking them in one.
* **Restarts.** Lloyd's algorithm only reaches a local optimum, so the class runs `n_init = 10` independent restarts and keeps the one with the lowest inertia.

Empty clusters are re-seeded on the point the current centroids fit worst, so no cluster is wasted and the loop always terminates.

![Centroid paths](02_centroid_path.png)

The two panels use the same data and the same algorithm, only the seeding differs. Random seeding starts the centroids far from where they belong and needs 8 iterations; k-means++ starts inside the blobs and needs 3. Both reach the same inertia, but random seeding is far less reliable: over 50 single runs with each method, random seeding ended in a worse local minimum 17 times (inertia between 1240 and 1666 instead of 428.96), while k-means++ found the optimum in all 50. That is why the final model keeps the best of 10 restarts.

## Choosing k

Inertia always decreases as `k` grows, so it cannot be used on its own. We look for the elbow and confirm it with the silhouette score, which peaks when clusters are compact and well separated.

| k | inertia | silhouette |
| --- | --- | --- |
| 2 | 2948.63 | 0.496 |
| 3 | 1278.29 | 0.612 |
| **4** | **428.96** | **0.706** |
| 5 | 385.97 | 0.609 |
| 6 | 344.78 | 0.529 |
| 7 | 310.82 | 0.442 |
| 8 | 269.59 | 0.340 |

Both criteria agree on **k = 4**. The elbow is sharp: going from 3 to 4 clusters removes about 850 units of inertia, while every further split saves less than 45. The silhouette falls as soon as a real cluster is split (k = 5 → 0.609), because points then sit closer to a foreign centroid than to their own.

![Choosing k](03_k_selection.png)

## Limitations

K-Means assumes clusters that are roughly spherical and similar in size, needs `k` in advance, is sensitive to feature scaling (standardise first when the features have different units) and can only find local optima — the restarts and k-means++ seeding mitigate the last point but do not remove it. On data with elongated or nested clusters it will cut them the wrong way.

## Requirements

Python 3.8+, `numpy`, `matplotlib`. Optional: `scikit-learn` (only for the comparison cell, which skips itself if the package is missing) and `jupyter` to open the notebook.

---

*The repository also holds the second assignment of the course in the `cnn-vs-efficientnet/` folder.*
