import numpy as np
from sklearn.datasets import load_iris

# Part 1
iris = load_iris()
X = iris.data[:, 2:4]  # petal length, petal width; all 150 rows
initial_centers = X[[119, 99, 3]].copy()

feature_means = X.mean(axis=0)
feature_stds = np.std(X, axis=0, ddof=0)

print("Part 1")
print("feature means (cm):", feature_means)
print("feature population std (cm):", feature_stds)
print("initial centers (cm):")
print(initial_centers)

# Part 2
def assign(X, centers):
    # d[i, k] = sum_j (X[i, j] - centers[k, j]) ** 2
    d = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    labels = d.argmin(axis=1)
    return labels, d


def kmeans_objective(d, labels):
    return d[np.arange(len(labels)), labels].sum()


centers = initial_centers.copy()
labels, d = assign(X, centers)
J_history = [kmeans_objective(d, labels)]

n_updates = 0
for _ in range(300):
    previous_labels = labels
    for k in range(3):
        members = X[labels == k]
        if len(members) > 0:
            centers[k] = members.mean(axis=0)
    labels, d = assign(X, centers)
    J_history.append(kmeans_objective(d, labels))
    n_updates += 1
    if np.array_equal(labels, previous_labels):
        break

kmeans_labels = labels
cluster_sizes = np.bincount(kmeans_labels, minlength=3)

print("Part 2")
print("final centers (cm):")
print(centers)
print("cluster sizes:", cluster_sizes)
print("n_updates:", n_updates)
print("J_history:", np.array(J_history))

# Part 3
from scipy.stats import multivariate_normal

means = initial_centers.copy()
variances = np.ones_like(means)
weights = np.full(3, 1 / 3)


def e_step(X, weights, means, variances):
    weighted_densities = np.empty((len(X), 3))
    for k in range(3):
        covariance = np.diag(variances[k])
        weighted_densities[:, k] = weights[k] * multivariate_normal.pdf(
            X, mean=means[k], cov=covariance
        )
    mixture_density = weighted_densities.sum(axis=1)
    responsibilities = weighted_densities / mixture_density[:, None]
    mean_log_likelihood = np.log(mixture_density).mean()
    return responsibilities, mean_log_likelihood


def m_step(X, responsibilities):
    counts = responsibilities.sum(axis=0)
    new_weights = counts / len(X)
    new_means = np.empty((3, X.shape[1]))
    new_variances = np.empty_like(new_means)
    for k in range(3):
        r = responsibilities[:, k]
        new_means[k] = (r[:, None] * X).sum(axis=0) / counts[k]
        new_variances[k] = np.maximum(
            1e-6,
            (r[:, None] * (X - new_means[k]) ** 2).sum(axis=0) / counts[k],
        )
    return new_weights, new_means, new_variances


responsibilities, score = e_step(X, weights, means, variances)
history = [score]
for _ in range(300):
    weights, means, variances = m_step(X, responsibilities)
    responsibilities, score = e_step(X, weights, means, variances)
    history.append(score)
    if abs(history[-1] - history[-2]) < 1e-6:
        break
m_steps = len(history) - 1

gmm_means = means
gmm_variances = variances

print("Part 3")
print("final weights:", weights)
print("final means (cm):")
print(gmm_means)
print("final variances (cm^2):")
print(gmm_variances)
print("m_steps:", m_steps)
print("history:", np.array(history))

# Part 4
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
colors = np.array(["tab:blue", "tab:orange", "tab:green"])
fig, (ax_kmeans, ax_gmm) = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
ax_kmeans.scatter(*X.T, c=colors[np.asarray(kmeans_labels)], s=30, edgecolors="white", linewidths=0.45)
ax_kmeans.set_title("K-means")
for mean, variance, color in zip(gmm_means, gmm_variances, colors):
    for mass, style in [(0.50, "-"), (0.90, "--")]:
        radius = np.sqrt(-2 * np.log1p(-mass))
        width, height = 2 * radius * np.sqrt(variance)
        ax_gmm.add_patch(Ellipse(mean, width, height, fill=False, edgecolor=color, linestyle=style, linewidth=1.25))
ax_gmm.scatter(*X.T, color="0.55", s=20, alpha=0.65)
ax_gmm.scatter(*gmm_means.T, marker="x", c=colors, s=47, linewidths=1.8)
ax_gmm.set_title("GMM with fitted Gaussian contours")
for ax in (ax_kmeans, ax_gmm):
    ax.set_xlabel("Petal length (cm)")
    ax.set_ylabel("Petal width (cm)")
fig.text(0.5, 0.034, "Gaussian overlays: × = mean; solid = 50% probability mass; dashed = 90% probability mass.", ha="center", fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig("clustering.png", dpi=150)
plt.close(fig)

i = np.argmin(responsibilities.max(axis=1))
print("Part 4")
print("least-certain petal length, petal width (cm):", X[i])
print("responsibilities:", responsibilities[i])
print("initial J:", J_history[0])
print("final J:", J_history[-1])
print("initial mean log-likelihood:", history[0])
print("final mean log-likelihood:", history[-1])
